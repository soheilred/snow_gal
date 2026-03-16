from pathlib import Path

BASE_GSD = 10
DEFAULT_SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path.home() / "data" / "snow"
MODELS_DIR = DATA_DIR / "models"
OUTPUT_DIR = Path.home() / "out"

# For normalizations etc. we import from data.dataset and data.config
# from data.dataset import NORMALIZATION_DICT_FILENAME
# from data.config import DATA_FOLDER
