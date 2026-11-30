"""Project-wide settings: seed, thresholds, sizes, and file paths (NFR-5)."""

from __future__ import annotations

from pathlib import Path

# Reproducibility: every split, model, bootstrap, SHAP sample, and injection uses this.
SEED = 42

# Fairness thresholds (FR-8). Disparate impact is "fair" at or above its threshold;
# the two differences are "fair" at or below theirs.
DI_THRESHOLD = 0.8
DP_THRESHOLD = 0.1
EO_THRESHOLD = 0.1

# Uncertainty (FR-10, FR-10b).
N_BOOT = 1000
CI_LEVEL = 0.95
MIN_GROUP_N = 50

# Data and explanation settings.
TEST_SIZE = 0.3
SHAP_SAMPLE = 1000
PROXY_MIN_ASSOC = 0.3
TOP_K = 5
MAX_UPLOAD_ROWS = 50_000

# Paths.
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
GUIDANCE_DIR = ROOT / "guidance"
VALIDATION_DIR = ROOT / "validation"
