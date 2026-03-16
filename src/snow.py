import torch 
import os
import pickle
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from einops import rearrange
from galileo import Encoder
from data.dataset import DatasetOutput, Normalizer, Dataset
from config import DATA_DIR, OUTPUT_DIR, ROOT_DIR
from data.config import NORMALIZATION_DICT_FILENAME, DATA_FOLDER
from masking import MaskedOutput
import ee
from datetime import date
from pathlib import Path
from data.earthengine.eo import EarthEngineExporter
from data.earthengine import EEBoundingBox


def make_embeddings(
    model: Encoder,
    datasetoutput: DatasetOutput,
    window_size: int,
    patch_size: int,
    batch_size: int = 128,
    device: torch.device=torch.device("cpu"),
) -> np.ndarray:
    model.eval()
    output_embeddings_list = []
    for i in tqdm(datasetoutput.in_pixel_batches(batch_size=batch_size, window_size=window_size)):
        masked_output = MaskedOutput.from_datasetoutput(i, device=device)
        with torch.no_grad():
            output_embeddings_list.append(model.average_tokens(*model(
                            masked_output.space_time_x.float(),
                            masked_output.space_x.float(),
                            masked_output.time_x.float(),
                            masked_output.static_x.float(),
                            masked_output.space_time_mask,
                            masked_output.space_mask,
                            # lets mask inputs which will be the same for
                            # all pixels in the DatasetOutput
                            torch.ones_like(masked_output.time_mask),
                            torch.ones_like(masked_output.static_mask),
                            masked_output.months.long(),
                            patch_size=patch_size)[:-1]).cpu().numpy())
    output_embeddings = np.concatenate(output_embeddings_list, axis=0)
    # reshape the embeddings to H, W, D
    # first - how many "height batches" and "width batches" did we get?
    h_b = datasetoutput.space_time_x.shape[0] // window_size
    w_b = datasetoutput.space_time_x.shape[1] // window_size
    print(f"Height batches: {h_b}, Width batches: {w_b}")
    return rearrange(output_embeddings, "(h_b w_b) d -> h_b w_b d", h_b=h_b, w_b=w_b)


def main():
    ee.Authenticate()   # follow OAuth flow
    # ee.Authenticate(force=True)   # follow OAuth flow
    ee.Initialize(project="galileo-478213")     # uses your authenticated user

    # Bounding box centered around Kingman Farm area (Durham/Newmarket)
    # approximately 1.5km x 1.5km area
    bbox = EEBoundingBox(min_lat=43.95150, min_lon=-71.72872,
                        max_lat=43.96477, max_lon=-71.71145)

    # Let's try a summer period which typically has less cloud cover
    start = date(2024, 11, 1)
    end = date(2025, 6, 1)
    print(f"Exporting period: {start} to {end}")

    exporter = EarthEngineExporter(
        mode="batch",
        export_to="cloud",
        drive_folder="gal-snow",  # bucket in your Google Cloud
        check_gcp=True,                     # no GCS checks/sync
    )
    exporter.export_for_bbox(bbox, start_date=start, end_date=end)

    # First load the normalization values used during training
    normalizing_dict = Dataset.load_normalization_values(
        path= NORMALIZATION_DICT_FILENAME
    )
    normalizer = Normalizer(std=True, normalizing_dicts=normalizing_dict)

    # Construct the filename based on the bbox and dates
    tif_filename = f"min_lat={bbox.min_lat:.5f}_min_lon={bbox.min_lon:.5f}_max_lat={bbox.max_lat:.5f}_max_lon={bbox.max_lon:.5f}_dates={start.strftime('%Y-%m-%d')}_{end.strftime('%Y-%m-%d')}.tif"
    tif_path = ROOT_DIR / "data" / "tifs" / tif_filename

    print(f"Looking for file: {tif_path}")

    # Load and normalize your exported TIF
    # Load the original tif to get geospatial metadata
    with rasterio.open(tif_path) as src_meta:
        src_crs = src_meta.crs
        src_transform = src_meta.transform
    dataset_output = Dataset._tif_to_array(tif_path).normalize(normalizer)
    

    # Get total number of timesteps
    num_timesteps = dataset_output.space_time_x.shape[2]
    print(f"Available timesteps: {num_timesteps}")

    # Show multiple timesteps in a 3x3 grid
    num_samples = min(9, num_timesteps)  # Show up to 9 random timesteps
    sample_timesteps = np.random.choice(num_timesteps, num_samples, replace=False)
    sample_timesteps.sort()  # Sort timesteps chronologically

    plt.figure(figsize=(15, 15))
    for i, ts in enumerate(sample_timesteps):
        plt.subplot(3, 3, i+1)
        rgb_img = dataset_output.space_time_x[:, :, ts, [4, 3, 2]].astype(np.float32)
        # rgb_img = (rgb_img - np.min(rgb_img, keepdims=True)) / np.max(rgb_img, keepdims=True)

        # Simple clip to [0, 1] range
        rgb_img = np.clip(rgb_img, 0, 1)
        plt.imshow(rgb_img)
        plt.title(f'Timestep {ts}')
        plt.axis('off')
    # plt.suptitle('Random Timesteps Preview', fontsize=16, y=0.92)
    plt.tight_layout()
    # Ensure output images subdirectory exists
    (OUTPUT_DIR / 'imgs').mkdir(parents=True, exist_ok=True)

    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the pre-trained nano model and move it to the correct device
    model = Encoder.load_from_folder(DATA_FOLDER / "models/nano")
    model = model.to(device)

    # Generate embeddings using the make_embeddings function
    embeddings = make_embeddings(
        model=model,
        datasetoutput=dataset_output,
        window_size=1,  # 1 for per-pixel embeddings
        patch_size=1,   # 1 for per-pixel embeddings
        batch_size=128,
        device=device
    )

    with rasterio.open(OUTPUT_DIR / 'imgs/embeddings.tif', 'w', driver='GTiff', height=embeddings.shape[0], width=embeddings.shape[1], count=embeddings.shape[2], crs=src_crs, transform=src_transform, dtype='float32', compress='lzw') as dst:
        dst.write(embeddings.transpose((2,0,1)).astype(np.float32))

    # Reshape embeddings to 2D for visualization (H×W)
    embeddings_flat = rearrange(embeddings, "h w d -> (h w) d")

    # Apply K-means clustering to find similar regions
    labels = KMeans(n_clusters=3).fit_predict(embeddings_flat)
    labels = rearrange(labels, "(h w) -> h w", h=embeddings.shape[0], w=embeddings.shape[1])

    # Reduce dimensionality with PCA for visualization
    embeddings_pca = PCA(n_components=3).fit_transform(embeddings_flat)
    embeddings_reduced = rearrange(embeddings_pca, "(h w) d -> h w d", h=embeddings.shape[0], w=embeddings.shape[1])

    # Plot clustering results
    plt.figure(figsize=(15, 5))

    plt.subplot(121)
    plt.imshow(labels, cmap='tab10')
    plt.title('K-means Clustering (k=3)')
    plt.colorbar()

    plt.subplot(122)
    plt.imshow(embeddings_reduced[:,:,0], cmap="bwr", vmin=-1, vmax=1)
    plt.title('First PCA Component')
    plt.colorbar()

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'imgs/k-means-embedding.png')


if __name__ == '__main__':
    main()
