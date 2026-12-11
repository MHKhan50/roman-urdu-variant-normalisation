"""Re-upload only the model card."""
from pathlib import Path
from huggingface_hub import HfApi
HfApi().upload_file(path_or_fileobj=str(Path(__file__).with_name("MODEL_CARD.md")), path_in_repo="README.md",
                    repo_id="MHkhan50/roman-urdu-byt5-small-spelling-normaliser", commit_message="Fix pipeline tag; link demo")
print("card updated")
