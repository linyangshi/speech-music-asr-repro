"""Short real-audio CPU checks; outputs are not paper experiment results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

import generic_train as runner
from generic_queue import VARIANTS


def legacy_cpu_train(args):
    # The frozen legacy loop auto-selects CUDA; compare both loops on CPU.
    with patch.object(torch.cuda, "is_available", return_value=False):
        runner.legacy.train(args)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    common = dict(mode="train", manifest=args.manifest, device="cpu", seed=3407, allow_nondeterministic=False,
                  steps=2, batch_size=1, grad_accum_steps=1, channels=32, blocks=6, seconds=.125,
                  lr=1e-4, weight_decay=1e-4, spectral_weight=1., si_snr_weight=.001, mrstft_weight=0.,
                  max_grad_norm=1., sample_rate=16000, n_fft=1024, hop_length=256, save_every=2, log_every=1,
                  checkpoint="", init_checkpoint="", keep_snrs="-5,0,5,10", limit=0)
    base_args = argparse.Namespace(**common, arch="phase_lite", out_dir=str(root / "initial"))
    runner.train(base_args)
    # A numerical regression protects the copied training math from wrapper drift.
    legacy_args = argparse.Namespace(**{**vars(base_args), "out_dir": str(root / "legacy")})
    runner.configure(3407, True)
    legacy_cpu_train(legacy_args)
    a = torch.load(root / "initial/model.pt", map_location="cpu", weights_only=True)
    b = torch.load(root / "legacy/model.pt", map_location="cpu", weights_only=True)
    equivalent = runner.state_hash(a["model"]) == runner.state_hash(b["model"])
    result = {"scope": "CPU smoke only: batch1,0.125s,2steps; not formal experiment", "legacy_math_exact": equivalent, "branches": {}}
    for variant, arch in VARIANTS.items():
        namespace = argparse.Namespace(**{**common, "arch": arch, "out_dir": str(root / variant),
                                          "init_checkpoint": str(root / "initial/model.pt"), "lr": 3e-5})
        runner.train(namespace)
        complete = json.loads((root / variant / "completed.json").read_text())
        prov = json.loads((root / variant / "provenance.json").read_text())
        result["branches"][variant] = {"parameters_changed": complete["parameters_changed"],
            "shared_backbone_sha256": prov["shared_backbone_sha256"], "parameters": prov["trainable_parameters"]}
    result["shared_backbone_equal"] = len({r["shared_backbone_sha256"] for r in result["branches"].values()}) == 1
    result["passed"] = equivalent and result["shared_backbone_equal"] and all(r["parameters_changed"] for r in result["branches"].values())
    runner.atomic_json(root.parent / "evidence/cpu_pipeline_smoke.json", result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
