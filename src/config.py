from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SAMPLE_DIR = DATA_DIR / "sample"
DATASET_DIR = DATA_DIR / "dataset"

MODELS_DIR = PROJECT_ROOT / "models" / "yolov8"
RUNS_DIR = PROJECT_ROOT / "runs"

# Defaults
DEFAULT_MODEL_NAME = "yolov8n.pt"  # nano: fastest
DEFAULT_CONF = 0.25
DEFAULT_DEVICE = "cpu"  # set to "cuda" if you have NVIDIA + CUDA

# Logging
LOG_LEVEL = "INFO"