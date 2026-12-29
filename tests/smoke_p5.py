"""Phase 5 loop smoke test on CPU: tiny random Qwen2 model (hf backend), 2 rounds, both
exams, every arm. The container is replaced by the runner run directly, which is fine
only because a random model's outputs are harmless here; real runs use Docker.

    RAMAN_HF_ENGINE=hf python tests/smoke_p5.py TINY_MODEL_DIR RUN_DIR
"""
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from referee import sandbox  # noqa: E402
from test_hard_tier import local_run  # noqa: E402

sandbox.run = local_run
sandbox.ensure_available = lambda: None
from rounds import loop  # noqa: E402

tiny, run, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.argv = ["loop", "--run", run, "--raman0", tiny, "--backend", "hf", "--rounds", "2", "--tasks", "8", "--k", "2",
            "--probe-tasks", "2", "--probe-k", "1", "--max-steps", "4", "--bsz", "4", "--eval-limit", "5",
            "--max-new", "48", "--lr", "1e-3", "--heldout", "--hard", "--no-gate", "--judge-workers", "2"] + extra
loop.main()
print("smoke p5 ok")
