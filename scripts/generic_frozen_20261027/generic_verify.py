"""Compare independent strict CPU runs, including full optimizer state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from generic_train import atomic_json, object_hash, state_hash


def provenance_identity(a, b, expected_device=None):
    ignored = {"out_dir"}
    args_a = {k: v for k, v in a["args"].items() if k not in ignored}
    args_b = {k: v for k, v in b["args"].items() if k not in ignored}
    fields = ("hostname", "torch", "cuda", "cudnn", "python", "numpy", "torchaudio",
              "cuda_visible_devices", "gpu", "source_bundle_sha256", "manifest_sha256",
              "init_checkpoint_sha256", "cublas_workspace_config")
    return (args_a == args_b and all(a.get(k) == b.get(k) for k in fields)
            and a.get("strict_determinism") is True and b.get("strict_determinism") is True
            and not args_a.get("allow_nondeterministic", True)
            and (expected_device is None or args_a.get("device") == expected_device))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if (Path(args.a) / "model.pt").samefile(Path(args.b) / "model.pt"):
        p.error("Repeatability requires two distinct checkpoint files, not self-comparison")
    a, b = [torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=True) for path in (args.a, args.b)]
    keys = ("loss", "spec_loss", "si_snr_loss", "mrstft_loss", "grad_norm", "update_applied", "input_sha256")
    equal = len(a["history"]) == len(b["history"]) and all(all(x.get(k) == y.get(k) for k in keys) for x, y in zip(a["history"], b["history"]))
    report = {"initial_equal": a["provenance"]["initial_state_sha256"] == b["provenance"]["initial_state_sha256"],
              "provenance_equal": provenance_identity(a["provenance"], b["provenance"], "cpu"),
              "final_equal": state_hash(a["model"]) == state_hash(b["model"]), "history_equal": equal,
              "optimizer_equal": object_hash(a["optimizer"]) == object_hash(b["optimizer"]),
              "rng_equal": object_hash(a["rng"]) == object_hash(b["rng"]),
              "parameters_changed": state_hash(a["model"]) != a["provenance"]["initial_state_sha256"],
              "steps": len(a["history"]), "arch": a["args"]["arch"],
              "hostname": a["provenance"]["hostname"],
              "source_bundle_sha256": a["provenance"]["source_bundle_sha256"],
              "provenance": a["provenance"],
              "scope": "CPU current source/environment only; no historical unique-cause or CUDA inference"}
    report["passed"] = all(report[key] for key in ("initial_equal", "final_equal", "history_equal", "optimizer_equal", "rng_equal", "parameters_changed", "provenance_equal"))
    atomic_json(args.out, report)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
