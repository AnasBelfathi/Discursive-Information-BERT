"""Shared helpers: logging, config loading, seeding, device selection."""
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
def setup_logging(logfile: Optional[str] = None, level: int = logging.INFO) -> None:
    handlers = [logging.StreamHandler()]
    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile, mode="a"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
        force=True,
    )


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML config and expand ``$WORK`` / ``$SCRATCH`` / ``~`` in strings."""
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f)
    return _expand(cfg)


def _expand(obj: Any) -> Any:
    if isinstance(obj, str):
        return os.path.expanduser(os.path.expandvars(obj))
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- #
# reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# device
# --------------------------------------------------------------------------- #
def get_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def supports_fp16() -> bool:
    return get_device() == "cuda"


# --------------------------------------------------------------------------- #
# jean zay
# --------------------------------------------------------------------------- #
def resolve_jeanzay_model(model_checkpoint: str) -> str:
    """On Jean Zay, HF models are pre-downloaded under $DSDIR/HuggingFace_Models."""
    dsdir = os.environ.get("DSDIR")
    if dsdir:
        cached = os.path.join(dsdir, "HuggingFace_Models", model_checkpoint)
        if os.path.exists(cached):
            logging.info("Using local Jean-Zay copy of %s at %s", model_checkpoint, cached)
            return cached
    return model_checkpoint
