"""Central paths and constants for all experiments."""
from pathlib import Path

PROJECT_ROOT = Path("/data/sdb2/kdl/Z-Chose-method")
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CODE_DIR = PROJECT_ROOT / "code"

MMLU_TEST_PARQUET = Path(
    "/data/sdb2/kdl/.cache/huggingface/hub/datasets--cais--mmlu/"
    "snapshots/c30699e8356da336a370243923dbaf21066bb9fe/all/"
    "test-00000-of-00001.parquet"
)

MODEL_ROOT = Path("/data/sdb2/kdl/model")
MODELS = {
    "qwen2.5-7b": MODEL_ROOT / "Qwen2.5-7B-Instruct",
    "llama3.1-8b": MODEL_ROOT / "Meta-Llama-3.1-8B-Instruct",
    "gemma2-9b": MODEL_ROOT / "gemma-2-9b-it",
}

LETTERS = ["A", "B", "C", "D"]
NUM_OPTIONS = 4

PATTERNS = ["P1_random", "P2_periodic", "P3_blocked", "P4_all_A"]
SERVING_MODES = ["S1_independent", "S2_sequential"]
