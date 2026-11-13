"""Train matched new estimator seeds with the original frozen training loop."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

SEEDS = (42, 2026, 1234)
FRONTEND_SHA = "3e272d3a7302ef46ffb02366b6178db3edd94ca71bed0dd1d92db3dafd1f7521"
REPAIR = "runs/generic_condition_followup_20261107/repair/revision_source_r1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--variant", choices=("sym", "asym"), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.steps = 30 if args.smoke else 20_000
    if args.smoke != ("smoke" in args.out.name):
        parser.error("Output names must distinguish smoke from formal training")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path[:0] = [str(args.root / REPAIR),
                    str(args.root / "scripts/generic_supplement_20261101")]
    import torch
    import generic_evaluate as ev
    from generic_condition_estimator_v3 import train

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no fallback")
    data = args.root / "runs/generic_supplement_20261101/data"
    reference = data.parent / "training/seed3407_stage3_harmonic_fc/checkpoint_step3000.pt"
    if ev.sha_file(reference) != FRONTEND_SHA:
        raise ValueError("Fixed seed-3407 frontend SHA256 mismatch")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    base = ev.runtime(args.root / "scripts/generic_frozen_20261027")
    out = ev.claim_output(args.out)
    ev.json_new(out / "continuation.json", {
        "wrapper_sha256": ev.sha_file(Path(__file__)),
        "frontend_seed": 3407,
        "estimator_seed": args.seed,
        "selection": "final fixed budget, no checkpoint selection",
    })
    train(ev, base, data, args.cache, out, args)


if __name__ == "__main__":
    main()
