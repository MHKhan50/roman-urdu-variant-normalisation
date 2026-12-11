"""Upload the seed-0 ByT5 checkpoint with its model card. Run `hf auth login` first.
Usage: python hf/upload_model.py path/to/unzipped/model"""
import sys
from pathlib import Path
from huggingface_hub import HfApi

REPO = "MHkhan50/roman-urdu-byt5-small-spelling-normaliser"
folder = Path(sys.argv[1])
need = ["config.json", "model.safetensors"]
missing = [f for f in need if not (folder / f).exists()]
if missing:
    sys.exit(f"{folder} is missing {missing}; point to the folder that holds config.json")
api = HfApi()
api.create_repo(REPO, repo_type="model", exist_ok=True)
api.upload_folder(folder_path=str(folder), repo_id=REPO, commit_message="ByT5-small Roman Urdu normaliser (split seed 0)")
api.upload_file(path_or_fileobj=str(Path(__file__).with_name("MODEL_CARD.md")), path_in_repo="README.md",
                repo_id=REPO, commit_message="Model card")
print("done: https://huggingface.co/" + REPO)
