"""Push a release folder to a Hugging Face model repo.

    HF_TOKEN=... python tools/upload_to_hf.py --release release --repo <user>/<name> --private

Run by the person releasing the model, never automatically. Check H0-mini's
redistribution terms before making the repo public.
"""
import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--release", required=True)
ap.add_argument("--repo", required=True, help="<user>/<name>")
ap.add_argument("--private", action="store_true")
a = ap.parse_args()

readme = Path(a.release) / "README.md"
if not readme.exists():
    sys.exit(f"refusing to upload: {readme} is missing (run tools/write_model_card.py first)")
if "RELEASE-BLOCKER:" in readme.read_text():
    sys.exit(f"refusing to upload: {readme} contains RELEASE-BLOCKER: lines "
             f"(set --license and --code-url in write_model_card.py, then regenerate)")

api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(a.repo, repo_type="model", private=a.private, exist_ok=True)
api.upload_folder(folder_path=a.release, repo_id=a.repo, repo_type="model")
print(f"uploaded {a.release} -> https://huggingface.co/{a.repo}")
