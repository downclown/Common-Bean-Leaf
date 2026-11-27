"""Project-wide logger: console + timestamped file under logs/."""
import logging
import os
from datetime import datetime

from src.constants import PROJECT_ROOT

_LOG_DIR = os.environ.get("BEAN_LOG_DIR", str(PROJECT_ROOT / "logs"))
os.makedirs(_LOG_DIR, exist_ok=True)
_LOG_FILE = os.path.join(_LOG_DIR, f"{datetime.now():%Y_%m_%d_%H_%M_%S}.log")

_FORMAT = "[%(asctime)s] %(levelname)s %(name)s:%(lineno)d - %(message)s"

logger = logging.getLogger("bean_leaf")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:  # avoid duplicate handlers on re-import / notebook reloads
    _file = logging.FileHandler(_LOG_FILE)
    _file.setFormatter(logging.Formatter(_FORMAT))
    _console = logging.StreamHandler()
    _console.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(_file)
    logger.addHandler(_console)
