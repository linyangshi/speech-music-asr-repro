"""Read-only historical evidence audit; never infer missing historical hashes."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
from pathlib import Path

import torch


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ast_units(path):
    tree = ast.parse(Path(path).read_text())
    return {node.name: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
            for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/home/linyangshi/speech_music_asr_repro")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    root = Path(args.root)
    tags = ("generic_full_base_lr100_20260526", "generic_full_ablation_base_20260531")
    checkpoints = [torch.load(root / "runs" / tag / "model.pt", map_location="cpu", weights_only=True) for tag in tags]
    configs = [c["args"] for c in checkpoints]
    differences = {key: [c.get(key) for c in configs] for key in set(configs[0]) | set(configs[1]) if configs[0].get(key) != configs[1].get(key)}
    histories = [c["history"] for c in checkpoints]
    first_diff = {}
    for key in ("loss", "spec_loss", "si_snr_loss", "mrstft_loss", "grad_norm"):
        idx = next((i for i, (a, b) in enumerate(zip(*histories)) if a.get(key) != b.get(key)), None)
        first_diff[key] = {"step": idx, "values": [h[idx].get(key) for h in histories] if idx is not None else None}
    result = {"config_differences": differences, "history_lengths": [len(h) for h in histories],
              "first_numeric_divergence": first_diff, "historical_runs": [], "current_data": {},
              "current_environment": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                  "cudnn": torch.backends.cudnn.version(), "python": platform.python_version()},
              "conclusion": {"confirmed": ["Same saved seed/hyperparameters except output path",
                 "First forward losses equal, first gradient norms differ", "Historical code only seeds torch; strict deterministic flags absent"],
                 "not_established": ["No historical source/environment/audio content hashes; unique causal attribution impossible",
                 "Historical discrepancy is not a measured between-seed variance", "CPU repeatability does not establish CUDA repeatability"]}}
    for tag, checkpoint in zip(tags, checkpoints):
        run = root / "runs" / tag
        record = {"tag": tag, "checkpoint_sha256": digest(run / "model.pt"), "args": checkpoint["args"],
                  "first_history": checkpoint["history"][0], "last_history": checkpoint["history"][-1],
                  "checkpoint_top_level_keys": list(checkpoint)}
        for suffix in ("_dev_words", "_test_words"):
            csv_path = root / "runs" / (tag + suffix) / "per_utterance.csv"
            if csv_path.exists():
                import csv
                rows = list(csv.DictReader(csv_path.open()))
                fields = [k for k in ("id", "manifest_index", "snr_db", "ref", "clean_hyp", "mixed_hyp", "clean_words", "mixed_words") if k in rows[0]]
                record[suffix + "_evaluation_identity_sha256"] = hashlib.sha256(json.dumps(
                    [{k: r[k] for k in fields} for r in rows], sort_keys=True).encode()).hexdigest()
                record[suffix + "_num_items"] = len(rows)
        result["historical_runs"].append(record)
    scripts = [root / "scripts/generic_recent_units.py.bak_20260531_1255", root / "scripts/generic_recent_units.py"]
    old, new = [ast_units(path) for path in scripts]
    result["source_comparison"] = {"files": {str(path): digest(path) for path in scripts},
        "changed_units": sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k)),
        "warning": "May31 backup is not a verified May26 execution snapshot; current code is not historical proof"}
    for split in ("train", "dev", "test"):
        folder = f"manifests_{'train_clean_100' if split == 'train' else split + '_clean'}_full_musan_all"
        path = root / "data" / folder / "librispeech_musan_music_mixed_pairs.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        snrs = {}
        for row in rows:
            key = str(row["snr_db"])
            snrs[key] = snrs.get(key, 0) + 1
        samples = rows[:8] + rows[-8:]
        sampled_paths = sorted({r[key] for r in samples for key in ("speech_audio", "music_audio")})
        result["current_data"][split] = {"manifest": str(path), "sha256": digest(path), "num_items": len(rows),
            "snr_counts": snrs, "sampled_audio_content_sha256": {path: digest(path) for path in sampled_paths},
            "audio_hash_scope": "first/last 8 manifest entries only; not all corpus audio"}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("config_differences", "first_numeric_divergence", "source_comparison", "conclusion")}, indent=2))


if __name__ == "__main__":
    main()
