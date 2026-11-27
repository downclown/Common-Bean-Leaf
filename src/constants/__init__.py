"""Static constants shared across the project (paths, file names, layer names)."""
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"

# Name of the layer whose output Grad-CAM explains. It is the last *feature map*
# of the network (before the final pooling) - NOT the 1-channel spatial-attention conv.
GRADCAM_LAYER_NAME = "gradcam_target"

# Output file names
SPLITS_FILENAME = "splits.csv"
CLASS_NAMES_FILENAME = "class_names.json"
BEST_MODEL_FILENAME = "best_model.keras"
HISTORY_FILENAME = "history.csv"
METRICS_FILENAME = "metrics.json"
REPORT_FILENAME = "classification_report.txt"
PREDICTIONS_FILENAME = "test_predictions.csv"
FIGURES_DIRNAME = "figures"

ALLOWED_UPLOAD_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
