from pathlib import Path
from huggingface_hub import snapshot_download
from dataset_test_list import set_yaml_test, write_test_list

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Downloads pre-processed Prophesee Gen4 event histograms + labels without an account
local_dir = snapshot_download(
    repo_id="prophesee-ai/gen4-automotive-histos",
    repo_type="dataset",
    local_dir=PROJECT_ROOT / "datasets" / "prophesee_hf_event",
    allow_patterns=["*val*", "*.yaml", "*.json"]  # Pulls validation split only first
)
dataset_root = Path(local_dir).resolve()
test_list, test_count = write_test_list(dataset_root)

# Add the all-image test list to any dataset YAML shipped with the download.
for yaml_path in (*dataset_root.rglob("*.yaml"), *dataset_root.rglob("*.yml")):
    set_yaml_test(yaml_path, test_list)

# Also update the repository's event config when present.
project_event_yaml = PROJECT_ROOT / "configs" / "event.yaml"
if project_event_yaml.is_file():
    set_yaml_test(project_event_yaml, test_list)

print("Downloaded to:", dataset_root)
print(f"Test list: {test_list} ({test_count} images)")
