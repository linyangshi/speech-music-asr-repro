"""Two-pass and source-condition diagnostics on fixed development checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import generic_condition_study as study
import generic_diagnostics as diag


def archived(ev, run, manifest, entries, seed, arm):
    folder = run / "evaluation" / f"new_seed{seed}_{arm}_dev"
    prov = json.loads((folder / "provenance.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    items = folder / "per_utterance.csv"
    if (prov["manifest_sha256"] != ev.sha_file(manifest) or prov["backend"] != "base"
            or summary["smoke"] or summary["per_utterance_sha256"] != ev.sha_file(items)):
        raise ValueError(f"Invalid archived development reference: {seed}/{arm}")
    with items.open(newline="") as stream:
        rows = {row["id"]: row for row in csv.DictReader(stream)}
    return [rows[item["id"]] for _, item, _ in entries], prov


def template_similarity(torch, a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-12))


def two_pass(torch, frontend, mixed, stft, features, smoke):
    model = frontend.model
    hidden = []

    def capture(_module, _inputs, value):
        hidden.append(value)

    handle = model.blocks[model.injection_block - 1].register_forward_hook(capture)
    try:
        first = frontend(mixed)
    finally:
        handle.remove()
    spec = stft(mixed)
    context = model.aligned_context(*features(stft(first)))
    second = study.finish(torch, frontend, hidden[0], spec, context, mixed.numel())
    if smoke:
        with patch.object(model, "aligned_context", return_value=context):
            torch.testing.assert_close(second, frontend(mixed), atol=0, rtol=0)
    return first, second


def decode(torch, ev, base, recognizer, labels, wave, speech, si_base, ref, snr):
    if wave.shape != speech.shape or not bool(torch.isfinite(wave).all()):
        raise ValueError("Invalid enhanced waveform")
    emission, _ = recognizer(wave[None])
    hyp = ev.normalize_text(base.legacy.greedy_decode(emission[0].cpu(), labels))
    return dict(snr_db=snr, hyp=hyp, **ev.alignment(ref, hyp),
                si_snr_improvement=float(base.legacy.si_snr(wave[None], speech[None])[0])-si_base)


def run_arm(torch, ev, base, args, frontend, data, meta, ref, previous, recognizer, labels, out, arm, targets):
    model = frontend.model
    stft = lambda x: base.legacy.complex_stft(x, frontend.n_fft, frontend.hop)

    def features(spec):
        mag = (spec[..., 0].square() + spec[..., 1].square()).sqrt().clamp_min(1e-8)
        return model.harmonic_features(mag[None])

    modes = ("normal", "self_condition") if args.kind == "self" else (
        "normal", "swap_1", "swap_2", "speech_only", "music_only")
    if args.kind == "replication" and args.replicate_self:
        modes += ("self_condition",)
    if args.kind == "self" and arm == "ordinary_fc":
        modes += ("film_off",)
    by_id = {r["id"]: i for i, r in enumerate(meta)}
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    with torch.inference_mode(), (out / "items.jsonl").open("x") as stream:
        cache = []
        if args.kind == "replication":
            cache = [tuple(t.cpu() for t in features(stft(mixed.cuda()))) for _, _, mixed in data]
        for i, (pair, m, old) in enumerate(zip(data, meta, ref, strict=True)):
            if m["id"] not in targets:
                continue
            speech, music, mixed = (x.cuda() for x in pair)
            spec = stft(mixed)
            si_base = float(base.legacy.si_snr(mixed[None], speech[None])[0])
            row = dict(id=m["id"], music=m["music"], snr_db=m["snr_db"])
            if args.kind == "self":
                first, second = two_pass(torch, frontend, mixed, stft, features, args.limit)
                waves = {"normal": first, "self_condition": second}
                if "film_off" in modes:
                    waves["film_off"], _ = diag.enhance(torch, frontend, spec, None, "film_off", mixed.numel())
                clean = features(stft(speech))[0]
                row["mix_clean_template_r"] = template_similarity(torch, features(spec)[0], clean)
                row["first_clean_template_r"] = template_similarity(torch, features(stft(first))[0], clean)
                oracle = previous[m["id"]]["speech_only"]
                row["oracle_speech"] = {k: oracle[k] for k in ("words", "errors", "si_snr_improvement")}
            else:
                if args.replicate_self:
                    first, second = two_pass(torch, frontend, mixed, stft, features, args.limit)
                    waves = {"normal": first, "self_condition": second}
                else:
                    waves = {"normal": frontend(mixed)}
                inputs = {"speech_only": features(stft(speech)), "music_only": features(stft(music))}
                for j, donor in enumerate(m["donors"], start=1):
                    inputs[f"swap_{j}"] = tuple(study.fit_time(t, spec.shape[-2]).cuda()
                                                for t in cache[by_id[donor]])
                for mode, feat in inputs.items():
                    with patch.object(model, "harmonic_features", return_value=feat):
                        waves[mode] = frontend(mixed)
            for mode, wave in waves.items():
                row[mode] = decode(torch, ev, base, recognizer, labels, wave, speech, si_base, old["ref"], m["snr_db"])
            if row["normal"]["hyp"] != old["hyp"]:
                raise ValueError(f"Normal transcript mismatch: {arm}/{m['id']}")
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            if len(rows) % 100 == 0 or len(rows) == len(targets):
                stream.flush()
                print(f"{arm}: {len(rows)}/{len(targets)} ({time.monotonic()-start:.1f}s)", flush=True)
    groups = {"all": rows, **{k: [r for r in rows if r["snr_db"] == k]
                              for k in ("-5", "0", "5", "10")}}
    metrics = {}
    for key, subset in groups.items():
        metrics[key] = dict(metrics={mode: ev.aggregate([r[mode] for r in subset])["overall"] for mode in modes},
                            effects={mode: study.gain(subset, mode, "normal") for mode in (
                                *modes[1:], *(("swap_mean",) if args.kind == "replication" else ()))})
    if args.kind == "self":
        x = np.array([1-r["mix_clean_template_r"] for r in rows])
        y = np.array([r["oracle_speech"]["si_snr_improvement"] - r["normal"]["si_snr_improvement"] for r in rows])
        err = np.array([(r["normal"]["errors"]-r["oracle_speech"]["errors"])/r["normal"]["words"] for r in rows])
        snrs = np.array([r["snr_db"] for r in rows])
        metrics["template"] = dict(contamination_vs_oracle_si=study.corr(x, y, snrs),
                                   contamination_vs_oracle_error_rate=study.corr(x, err, snrs),
                                   median_first_minus_mix_r=float(np.median([
                                       r["first_clean_template_r"]-r["mix_clean_template_r"] for r in rows])))
    return dict(groups=metrics, rows=len(rows), seconds=time.monotonic()-start,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                items_sha256=ev.sha_file(out/"items.jsonl")), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=("self", "replication"), default="self")
    parser.add_argument("--seed", type=int, choices=(3407, 42, 1234, 2026, 5678), default=3407)
    parser.add_argument("--limit", type=int, default=0, help="Rows per SNR, for smoke only")
    parser.add_argument("--replicate-self", action="store_true", help="Add two-pass to replication")
    args = parser.parse_args()
    if (args.limit and "smoke" not in args.out.name) or not 0 <= args.limit <= 16:
        parser.error("Limits must be in [0,16] and only used for smoke")
    if args.kind == "self" and args.seed != 3407:
        parser.error("Self-conditioning and oracle contamination use the frozen seed 3407 diagnostic")
    if args.replicate_self and args.kind != "replication":
        parser.error("--replicate-self is for replication only")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(args.root / "scripts/generic_supplement_20261101"))
    import generic_evaluate as ev
    import torch
    import torchaudio

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    start = time.monotonic()
    out = ev.claim_output(args.out)
    run = args.root / "runs/generic_supplement_20261101"
    old = args.root / "runs/generic_condition_study_20261106/full_dev"
    manifest = run / "data/manifests/dev.jsonl"
    frozen = args.root / "scripts/generic_frozen_20261027"
    original = json.loads((old / "summary.json").read_text())
    metadata_path = old / "pairs_and_acoustics.json"
    if original["smoke"] or ev.sha_file(metadata_path) != original["metadata_sha256"]:
        raise ValueError("Frozen donor map does not match its archived summary")
    meta = json.loads(metadata_path.read_text())
    entries = ev.read_manifest(manifest)
    if len(entries) != 2703 or [m["id"] for m in meta] != [e[1]["id"] for e in entries]:
        raise ValueError("Development ID order differs from the original diagnostic")
    full_ref = {arm: archived(ev, run, manifest, entries, args.seed, arm) for arm in diag.ARMS}
    first = full_ref[diag.ARMS[0]][0]
    for arm in diag.ARMS[1:]:
        ev.pair_rows(full_ref[arm][0], first)
    keep = list(range(len(entries)))
    targets = {m["id"] for m in meta}
    if args.limit:
        by_snr = {k: [i for i, m in enumerate(meta) if m["snr_db"] == k][:args.limit]
                  for k in ("-5", "0", "5", "10")}
        keep = sorted(i for group in by_snr.values() for i in group)
        targets = {meta[i]["id"] for i in keep}
        if args.kind == "replication":
            # Include fixed donors in the smoke input, but evaluate only selected rows.
            by_id = {m["id"]: i for i, m in enumerate(meta)}
            keep = sorted(set(keep) | {by_id[d] for i in keep for d in meta[i]["donors"]})
    entries, meta, first = ([seq[i] for i in keep] for seq in (entries, meta, first))
    raw = args.root / "data/raw"
    files = diag.verify_files(ev, entries, first, raw, raw)
    base = ev.runtime(frozen)
    prov = ev.source_provenance(SimpleNamespace(frozen=frozen))
    recognizer, bundle, pin = ev.load_official("base", args.assets / "pins", torch, torchaudio)
    recognizer.cuda()
    data = []
    for e, row in zip(entries, first, strict=True):
        pair = study.source_pair(base, e, files)
        if (ev.tensor_hash(pair.speech), ev.tensor_hash(pair.mixture)) != (row["speech_sha256"], row["mixture_sha256"]):
            raise ValueError(f"Waveform mismatch: {row['id']}")
        data.append((pair.speech, pair.scaled_noise, pair.mixture))
    ev.json_new(out/"provenance.json", dict(**prov, manifest_sha256=ev.sha_file(manifest),
                seed=args.seed, kind=args.kind, replicate_self=args.replicate_self,
                smoke=bool(args.limit), recognizer=pin,
                donor_map_sha256=ev.sha_file(metadata_path), script_sha256=ev.sha_file(__file__),
                gpu=torch.cuda.get_device_name(0)))
    results, all_rows = {}, {}
    for arm in diag.ARMS:
        ref, old_prov = full_ref[arm]
        if any(old_prov[k] != prov[k] for k in ("source_bundle_sha256", "evaluator_sha256")) or (
                old_prov["recognizer"]["loaded_state_sha256"] != pin["loaded_state_sha256"]):
            raise ValueError(f"Archived runtime mismatch: {arm}")
        path = run / "training" / f"seed{args.seed}_stage3_{arm}" / "checkpoint_step3000.pt"
        frontend = ev.Frontend(SimpleNamespace(front_end="checkpoint", checkpoint=path), base, torch, None, None)
        if any(frontend.details[k] != old_prov["frontend"][k] for k in ("checkpoint_sha256", "loaded_state_sha256")):
            raise ValueError(f"Checkpoint mismatch: {arm}")
        previous = {}
        if args.kind == "self":
            old_rows = old/arm/"items.jsonl"
            old_summary = json.loads((old/arm/"summary.json").read_text())
            if ev.sha_file(old_rows) != old_summary["items_sha256"]:
                raise ValueError("Archived oracle rows hash mismatch")
            with old_rows.open() as stream:
                previous = {r["id"]: r for r in map(json.loads, stream)}
        arm_out = out/arm
        arm_out.mkdir()
        results[arm], all_rows[arm] = run_arm(torch, ev, base, args, frontend, data, meta, [ref[i] for i in keep],
                                              previous, recognizer, bundle.get_labels(), arm_out, arm, targets)
        ev.json_new(arm_out/"summary.json", results[arm])
    interactions = {}
    if args.kind == "self":
        for arm in diag.ARMS[1:]:
            paired = []
            for h, c in zip(all_rows[diag.ARMS[0]], all_rows[arm], strict=True):
                delta = (h["self_condition"]["errors"]-h["normal"]["errors"]
                         -c["self_condition"]["errors"]+c["normal"]["errors"])
                paired.append(dict(music=h["music"], a=dict(words=h["normal"]["words"], errors=0),
                                   b=dict(errors=delta)))
            interactions[arm] = dict(delta_pp=100*sum(r["b"]["errors"] for r in paired)
                                     /sum(r["a"]["words"] for r in paired),
                                     ci95=diag.track_interval(paired, "a", "b"))
    ev.json_new(out/"summary.json", dict(seed=args.seed, kind=args.kind, smoke=bool(args.limit),
                rows=len(targets), arms=results, interactions=interactions, elapsed_seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
