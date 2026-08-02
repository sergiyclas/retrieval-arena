"""Central configuration for the retrieval arena.

Every path and model name lives here so that a run can be reproduced from a single file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Load only this project's .env. The default search walks up the directory tree, which
# would silently pick up keys belonging to an unrelated parent project.
load_dotenv(BASE_DIR / ".env")

CACHE_DIR = Path(os.getenv("ARENA_CACHE_DIR", BASE_DIR / ".cache"))
RESULTS_DIR = BASE_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"
CHARTS_DIR = RESULTS_DIR / "charts"

# Reproducibility: every stochastic step derives from this seed.
SEED = int(os.getenv("ARENA_SEED", "42"))

# Retrieval depth. Recall@50 needs at least 50 candidates in the run file.
TOP_K = int(os.getenv("ARENA_TOP_K", "50"))

# Rerankers and fusion read this many candidates from the first stage.
CANDIDATE_K = int(os.getenv("ARENA_CANDIDATE_K", "50"))

# How deep the cross-encoder reranks. It is far too slow to reorder all 50 candidates,
# and the metrics it can move only look at the top of the ranking.
RERANK_DEPTH = int(os.getenv("ARENA_RERANK_DEPTH", "20"))

# Reciprocal rank fusion constant, as published by Cormack et al. (2009).
RRF_K = int(os.getenv("ARENA_RRF_K", "60"))

# Bootstrap resamples for the confidence intervals around every metric.
BOOTSTRAP_SAMPLES = int(os.getenv("ARENA_BOOTSTRAP_SAMPLES", "1000"))

EMBEDDING_MODEL = os.getenv("ARENA_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL = os.getenv(
    # A 22M cross-encoder. bge-reranker-base scores a little higher but runs at about a
    # fifth of the speed on CPU, which would put a full run out of reach for CI.
    "ARENA_RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
)

# Optional layer: only HyDE and the generation metrics need a key.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

DATASETS = {
    "scifact": {
        "hf_name": "BeIR/scifact",
        "description": "Scientific claim verification, 5k abstracts",
    },
    "nfcorpus": {
        "hf_name": "BeIR/nfcorpus",
        "description": "Medical information retrieval, 3.6k documents",
    },
}

# A smoke profile keeps the CI run under a minute.
SMOKE_QUERIES = int(os.getenv("ARENA_SMOKE_QUERIES", "20"))


def ensure_dirs() -> None:
    for path in (CACHE_DIR, RESULTS_DIR, RUNS_DIR, CHARTS_DIR):
        path.mkdir(parents=True, exist_ok=True)
