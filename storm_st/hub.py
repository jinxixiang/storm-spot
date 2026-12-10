"""Resolve a weights location (local folder or Hugging Face repo id) to files."""
import os
from pathlib import Path

DEFAULT_WEIGHTS = "xiangjx/storm_spot"


def resolve(weights):
    """The weights location in force: the argument, else $STORM_ST_WEIGHTS, else
    the published Hugging Face repo."""
    return weights or os.environ.get("STORM_ST_WEIGHTS") or DEFAULT_WEIGHTS


def fetch(weights, relpath: str) -> Path:
    """Local path of `relpath` inside `weights`.

    `weights` is a folder in the release layout or a Hugging Face model repo id;
    None falls back as in `resolve`. A private repo reads $HF_TOKEN or the
    stored Hugging Face login.
    """
    weights = resolve(weights)
    root = Path(weights).expanduser()
    if root.is_dir():
        path = root / relpath
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing from the release folder")
        return path
    text = str(weights)
    if text.startswith((".", "/", "~")) or text.count("/") > 1:
        raise FileNotFoundError(f"weights folder {text!r} does not exist "
                                f"(it looks like a path, not a Hugging Face repo id)")
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(str(weights), relpath, token=os.environ.get("HF_TOKEN")))
