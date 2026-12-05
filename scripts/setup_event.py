from pathlib import Path
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Downloads pre-processed Prophesee Gen4 event histograms + labels without an account
local_dir = snapshot_download(
    repo_id="prophesee-ai/gen4-automotive-histos",
    repo_type="dataset",
    local_dir=PROJECT_ROOT / "datasets" / "prophesee_hf_event",
    allow_patterns=["*val*", "*.yaml", "*.json"]  # Pulls validation split only first
)
print("Downloaded to:", Path(local_dir).resolve())