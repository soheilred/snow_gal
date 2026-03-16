import torch
from src.models.unet_with_galileo import UNetWithGalileo
from src.snow_dem import SnowDEM_Dataset, ResizeTransform

# Create a dummy dataset folder with synthetic tensors.
# For demonstration only.

if __name__ == "__main__":
    # Suppose data exists at ./data
    dataset = SnowDEM_Dataset("./data", transform=ResizeTransform())
    if len(dataset) > 0:
        dem, emb, sf, mask = dataset[0]
        model = UNetWithGalileo(dem_in_ch=dem.shape[0], emb_ch=emb.shape[0], num_classes=1)
        out = model(dem.unsqueeze(0), emb.unsqueeze(0))
        print("Input shapes:", dem.shape, emb.shape, sf.shape, mask.shape)
        print("Model output shape:", out.shape)
    else:
        print("No data found in ./data")
