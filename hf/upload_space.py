"""Upload the demo Space (after the model is on the Hub). Run after logging in."""
from pathlib import Path
from huggingface_hub import HfApi

REPO = "MHkhan50/roman-urdu-spelling-normaliser"
api = HfApi()
api.create_repo(REPO, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path=str(Path(__file__).with_name("space")), repo_id=REPO, repo_type="space",
                  commit_message="Demo app")
print("done: https://huggingface.co/spaces/" + REPO)
