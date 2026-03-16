import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from src.models.unet_with_galileo import UNetWithGalileo
from src.snow_dem import SnowDEM_Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the DEM + Galileo embedding U-Net for snow-depth prediction."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/snow_unet"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patch-size", type=int, default=224)
    parser.add_argument("--stride", type=int, default=224)
    parser.add_argument("--init-ch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask > 0
    if not torch.any(valid):
        return pred.new_zeros(())
    return torch.abs(pred - target)[valid].mean()


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    valid = mask > 0
    if not torch.any(valid):
        return {"mae": 0.0, "rmse": 0.0}
    errors = pred[valid] - target[valid]
    mae = torch.abs(errors).mean().item()
    rmse = torch.sqrt(torch.mean(errors.square())).item()
    return {"mae": mae, "rmse": rmse}


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    totals = {"loss": 0.0, "mae": 0.0, "rmse": 0.0}
    num_batches = 0

    for dem, emb, snow, mask in loader:
        dem = dem.to(device=device, dtype=torch.float32)
        emb = emb.to(device=device, dtype=torch.float32)
        snow = snow.to(device=device, dtype=torch.float32)
        mask = mask.to(device=device, dtype=torch.float32)

        with torch.set_grad_enabled(is_train):
            pred = model(dem, emb)
            loss = masked_l1_loss(pred, snow, mask)
            metrics = compute_metrics(pred.detach(), snow, mask)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        totals["loss"] += loss.item()
        totals["mae"] += metrics["mae"]
        totals["rmse"] += metrics["rmse"]
        num_batches += 1

    if num_batches == 0:
        return totals
    return {name: value / num_batches for name, value in totals.items()}


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    dataset = SnowDEM_Dataset(
        root=str(args.data_root),
        patch_size=args.patch_size,
        stride=args.stride,
    )
    if len(dataset) == 0:
        raise RuntimeError(
            "No training patches found. Expected files like "
            "`<name>_dem.tif`, `<name>_sf.tif`, and `<name>_emb.tif` or `<name>_emb.pt`."
        )

    val_len = int(len(dataset) * args.val_fraction)
    train_len = len(dataset) - val_len
    if train_len <= 0:
        raise RuntimeError("Validation split is too large for the available number of patches.")

    generator = torch.Generator().manual_seed(args.seed)
    if val_len > 0:
        train_dataset, val_dataset = random_split(dataset, [train_len, val_len], generator=generator)
    else:
        train_dataset, val_dataset = dataset, None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        if val_dataset is not None
        else None
    )

    sample_dem, sample_emb, _, _ = dataset[0]
    model = UNetWithGalileo(
        dem_in_ch=sample_dem.shape[0],
        emb_ch=sample_emb.shape[0],
        num_classes=1,
        init_ch=args.init_ch,
    ).to(torch.device(args.device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history = []
    device = torch.device(args.device)

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, optimizer, device)
        record = {"epoch": epoch, "train": train_metrics, "lr": optimizer.param_groups[0]["lr"]}

        if val_loader is not None:
            with torch.no_grad():
                val_metrics = run_epoch(model, val_loader, optimizer=None, device=device)
            record["val"] = val_metrics
            scheduler.step(val_metrics["loss"])

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                torch.save(model.state_dict(), args.output_dir / "best_model.pt")
        else:
            scheduler.step(train_metrics["loss"])
            if train_metrics["loss"] < best_val_loss:
                best_val_loss = train_metrics["loss"]
                torch.save(model.state_dict(), args.output_dir / "best_model.pt")

        history.append(record)
        print(json.dumps(record))

    torch.save(model.state_dict(), args.output_dir / "last_model.pt")
    with (args.output_dir / "history.json").open("w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
