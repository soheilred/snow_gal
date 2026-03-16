from pathlib import Path

DAYS_PER_TIMESTEP = 30
NUM_TIMESTEPS = 12
ROOT_DIR = Path(__file__).resolve().parents[2]

# this is the maximum patch_size * num_patches.
# we will need to change this if that assumption changes
DATASET_OUTPUT_HW = 96

# TODO: Update when ERA5 gets updated
START_YEAR = 2022
END_YEAR = 2023
EXPORTED_HEIGHT_WIDTH_METRES = 1000

# Leave EE_PROJECT empty to use the authenticated user's default project.
# If you want to force a specific GCP project, set this to that project id.
EE_PROJECT = ""
EE_BUCKET_TIFS = "gal_snow"
EE_FOLDER_TIFS = "tifs4"
EE_FOLDER_H5PYS = "h5pys"

DATA_FOLDER = Path(__file__).parents[2] / "data"
TIFS_FOLDER = DATA_FOLDER / "tifs"
NORMALIZATION_DICT_FILENAME = Path(__file__).parents[2] / "config" / "normalization.json"
OUTPUT_FOLDER = DATA_FOLDER / "outputs"
ENCODER_FILENAME = "encoder.pt"
OPTIMIZER_FILENAME = "optimizer.pt"
TARGET_ENCODER_FILENAME = "target_encoder.pt"
DECODER_FILENAME = "decoder.pt"
CONFIG_FILENAME = "config.json"
