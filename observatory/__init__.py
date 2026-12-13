"""Market Observatory, experimental version 1.1."""

import os

# Use the deterministic cuBLAS workspace before any CUDA context is created.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
