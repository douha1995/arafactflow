"""Paper-locked constants for AraFactFlow experiments (Sec 3–5, Tables 1–4)."""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Environment (.env) loading — shell variables always win over .env values
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: str | os.PathLike | None = None) -> list[Path]:
    """Load KEY=VALUE pairs from .env files without overriding existing env vars.

    Looks at ``path`` (if given), ``$ARAFACTFLOW_ENV_FILE``, ``./.env`` and
    ``<repo root>/.env``. Returns the files that were loaded.
    """
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path))
    if os.environ.get("ARAFACTFLOW_ENV_FILE"):
        candidates.append(Path(os.environ["ARAFACTFLOW_ENV_FILE"]))
    candidates.append(Path.cwd() / ".env")
    candidates.append(REPO_ROOT / ".env")

    loaded: list[Path] = []
    seen: set[Path] = set()
    for cand in candidates:
        cand = cand.expanduser().resolve()
        if cand in seen or not cand.is_file():
            continue
        seen.add(cand)
        try:
            from dotenv import load_dotenv

            load_dotenv(cand, override=False)
        except ImportError:  # minimal fallback parser
            for line in cand.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip().removeprefix("export ").strip()
                v = v.strip().strip("'\"")
                os.environ.setdefault(k, v)
        loaded.append(cand)
    return loaded


LOADED_ENV_FILES = load_env_file()

# ---------------------------------------------------------------------------
# Paths (configurable via env vars / .env / CLI flags)
# ---------------------------------------------------------------------------
DATA_ROOT = Path(os.environ.get("ARAFACTFLOW_DATA_ROOT", "data")).expanduser().resolve()
WORKING_DIR = Path(os.environ.get("ARAFACTFLOW_WORKING_DIR", "working")).expanduser().resolve()
CACHE_DIR = WORKING_DIR / "cache" / "search"
RESULTS_DIR = WORKING_DIR / "results"
LORA_DIR = WORKING_DIR / "lora_adapters"
MANUAL_DIR = WORKING_DIR / "manual_exports"
LOGS_DIR = WORKING_DIR / "logs"

# ---------------------------------------------------------------------------
# Retrieval / workflow (Sec 3.3–3.4, 4.5)
# ---------------------------------------------------------------------------
SERPER_API_URL = "https://google.serper.dev/search"
SERPER_GL = "eg"
SERPER_HL = "ar"
N_RESULTS = 10
K_SNIPPETS = 3
TAU = 0.75
K_GRID = (1, 3, 5)
TAU_GRID = (0.60, 0.70, 0.75, 0.80)

# ---------------------------------------------------------------------------
# Dataset expected counts (Table 2)
# ---------------------------------------------------------------------------
EXPECTED_COUNTS = {
    "infodemic": {"real": 3439, "fake": 1527, "total": 4966},
    "rumors": {"real": 1831, "fake": 1753, "total": 3584},
    "ans": {"real": 3072, "fake": 1475, "total": 4547},
}

LABEL_REAL = "Real"
LABEL_FAKE = "Fake"
POSITIVE_LABEL = LABEL_FAKE

# Splits (Sec 4.1): stratified 70/10/20, seed 42, for all three datasets;
# ArCOV19-Rumors is split at the tweet level (one row = one tweet).
SPLIT_RATIOS = (0.70, 0.10, 0.20)
INFODEMIC_TRAIN_RATIO, INFODEMIC_VAL_RATIO, INFODEMIC_TEST_RATIO = SPLIT_RATIOS
SPLIT_SEED = 42
DATASET_NAMES = ("infodemic", "rumors", "ans")

# ---------------------------------------------------------------------------
# Models (Table 3)
# ---------------------------------------------------------------------------
MODEL_IDS = {
    "allam": "humain-ai/ALLaM-7B-Instruct-preview",
    "silma": "silma-ai/SILMA-9B-Instruct-v1.0",
    "fanar": "QCRI/Fanar-1-9B-Instruct",
}
MODEL_CONTEXT = 4096
ARABERT_ID = "aubmindlab/bert-base-arabertv02"
MARBERT_ID = "UBC-NLP/MARBERT"

# Quantization (Sec 4.5)
LOAD_IN_4BIT = True
BNB_4BIT_QUANT_TYPE = "nf4"
BNB_4BIT_COMPUTE_DTYPE = "float16"
BNB_DOUBLE_QUANT = True

# Generation
MAX_NEW_TOKENS_RESTRUCTURE = 128
MAX_NEW_TOKENS_LABEL = 16
MAIN_DO_SAMPLE = False
STABILITY_DO_SAMPLE = True
STABILITY_TEMPERATURE = 0.7
STABILITY_SEEDS = (0, 1, 2, 3)

# ---------------------------------------------------------------------------
# LoRA (Table 4)
# ---------------------------------------------------------------------------
LORA_R = 32
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj")
LORA_BIAS = "none"
LORA_TASK_TYPE = "CAUSAL_LM"
LORA_LR = 2e-4
LORA_BATCH_SIZE = 4
LORA_GRAD_ACCUM = 8
LORA_EPOCHS = 5
LORA_MAX_SEQ_LEN = 512
LORA_WARMUP_RATIO = 0.03

# ---------------------------------------------------------------------------
# Manual eval / cost samples (Sec 4.4, 4.6, 5.4.4)
# ---------------------------------------------------------------------------
CLAIM_SAMPLE_SIZES = (50, 100)
EVIDENCE_SAMPLE_SIZE = 50
EVIDENCE_SAMPLE_SEED = 42
COST_SAMPLE_SIZE = 100
COST_BACKBONE = "silma"
EMBEDDING_COMPARE_BACKBONE = "silma"

# Stability CI (Table 8): t critical df=3, 95%
T_CRIT_DF3_95 = 3.182

# Significance testing (Sec 5.4.1)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
SIGNIFICANCE_ALPHA = 0.05

# Secrets / tokens
SERPER_API_KEY_ENV = "SERPER_API_KEY"
HF_TOKEN_ENV = "HF_TOKEN"


def ensure_dirs() -> None:
    for d in (CACHE_DIR, RESULTS_DIR, LORA_DIR, MANUAL_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_serper_api_key() -> str:
    key = os.environ.get(SERPER_API_KEY_ENV, "").strip()
    if not key:
        raise RuntimeError(
            f"Missing {SERPER_API_KEY_ENV}. Set it in your shell "
            f"(export {SERPER_API_KEY_ENV}=...) or in a .env file."
        )
    return key


def get_hf_token() -> str | None:
    return os.environ.get(HF_TOKEN_ENV, "").strip() or None


def describe_environment() -> dict:
    """Summarize paths, GPU and key availability (key values are never shown)."""
    info: dict = {
        "data_root": str(DATA_ROOT),
        "data_root_exists": DATA_ROOT.exists(),
        "working_dir": str(WORKING_DIR),
        "env_files_loaded": [str(p) for p in LOADED_ENV_FILES],
        "serper_api_key_set": bool(os.environ.get(SERPER_API_KEY_ENV, "").strip()),
        "hf_token_set": bool(os.environ.get(HF_TOKEN_ENV, "").strip()),
        "hf_home": os.environ.get("HF_HOME"),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_memory_gb"] = round(props.total_memory / 1024**3, 1)
            info["gpu_count"] = torch.cuda.device_count()
    except ImportError:
        info["torch"] = None
        info["cuda_available"] = False
    return info
