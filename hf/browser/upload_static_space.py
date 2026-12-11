"""Upload the browser demo as a static Space (free). Run after logging in.
Usage: python hf/browser/upload_static_space.py path/to/unzipped/space"""
import sys
from pathlib import Path
from huggingface_hub import HfApi

REPO = "MHkhan50/roman-urdu-spelling-normaliser"
folder = Path(sys.argv[1])
need = ["index.html", "app.js", "beam.js", "README.md", "encoder_int8.onnx", "decoder_int8.onnx"]
missing = [f for f in need if not (folder / f).exists()]
if missing:
    sys.exit(f"{folder} is missing {missing}; point to the 'space' folder from byt5_onnx.zip")
api = HfApi()
api.create_repo(REPO, repo_type="space", space_sdk="static", exist_ok=True)
api.upload_folder(folder_path=str(folder), repo_id=REPO, repo_type="space", commit_message="Browser demo (ONNX int8)")
print("done: https://huggingface.co/spaces/" + REPO)
