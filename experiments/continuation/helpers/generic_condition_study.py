"""Frozen-model, full-development condition interventions and association analysis."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import generic_diagnostics as diag

MODES = ("normal", "bucket_mean", "swap_1", "swap_2", "time_shuffle",
         "time_mean", "speech_only", "music_only", "higher_snr")
FEATURES = ("music_hp_db", "music_pitch_salience", "speech_f0_iqr_st",
            "speech_voiced_fraction", "music_energy_fraction")


def match_donors(rows):
    from scipy.optimize import linear_sum_assignment

    donors = [{}, {}]
    for snr in sorted({row["snr_db"] for row in rows}, key=float):
        group = [r for r in rows if r["snr_db"] == snr]
        positions = np.array([r["position"] for r in group])
        seconds = np.array([r["samples"] / 16000 for r in group])
        db = np.array([r["speech_db"] for r in group])
        music = np.array([r["music"] for r in group])
        duration_gap = np.abs(np.log(seconds[:, None] / seconds[None, :]))
        energy_gap = np.abs(db[:, None] - db[None, :])
        unavailable = music[:, None] == music[None, :]
        for trial in range(2):
            rng = np.random.default_rng(3407 + 7919 * trial)
            cost = duration_gap / np.log(1.1) + energy_gap / 3
            cost += rng.uniform(0, .5, cost.shape)
            cost[unavailable] = np.inf
            left, right = linear_sum_assignment(cost)
            for i, j in zip(left, right):
                donors[trial][int(positions[i])] = int(positions[j])
            unavailable[left, right] = True
    return donors


def periodicity(wave, lo, hi):
    """Normalized lag correlation proxy, not a polyphonic F0 estimator."""
    samples = np.asarray(wave, dtype=np.float64)
    size, hop = 1024, 512
    if samples.size < size:
        samples = np.pad(samples, (0, size - samples.size))
    frames = np.lib.stride_tricks.sliding_window_view(samples, size)[::hop].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    powers = np.cumsum(np.pad(frames ** 2, ((0, 0), (1, 0))), axis=1)
    rms = np.sqrt(powers[:, -1] / size)
    valid = rms > max(1e-7, np.quantile(rms, .95) * 10 ** (-35 / 20))
    lags = np.arange(16000 // hi - 1, int(np.ceil(16000 / lo)) + 2)
    ac = np.fft.irfft(np.abs(np.fft.rfft(frames, n=2048)) ** 2, n=2048)[:, lags]
    denom = np.sqrt(powers[:, size-lags] * (powers[:, -1, None] - powers[:, lags]))
    corr = np.clip(ac / np.maximum(denom, 1e-12), -1, 1)
    middle = corr[:, 1:-1]
    peaks = (middle >= corr[:, :-2]) & (middle > corr[:, 2:])
    best = np.where(peaks, middle, 0).max(axis=1)
    close = peaks & (middle >= .95 * best[:, None]) & (middle >= .65)
    voiced = valid & close.any(axis=1)
    freq = 16000 / lags[1:-1][close.argmax(axis=1)][voiced]
    spread = None
    if len(freq) >= 3:
        spread = float(np.diff(np.quantile(12 * np.log2(freq), [.25, .75]))[0])
    return dict(salience=float(np.median(best[valid])) if valid.any() else 0.,
                voiced_fraction=float(voiced.mean()), f0_iqr_st=spread,
                voiced_f0_median=float(np.median(freq)) if len(freq) else None)


def fit_time(value, frames):
    import torch

    # Center crop, or replicate edge frames without inventing zero conditions.
    start = (value.shape[-1] - frames) // 2
    index = torch.arange(start, start + frames, device=value.device)
    return value.index_select(-1, index.clamp(0, value.shape[-1] - 1))


def finish(torch, frontend, hidden, spec, context, length):
    # Reuse the unchanged pre-FiLM state across conditions.
    model = frontend.model
    hidden = hidden * (1 + model.harmonic_gain(context).tanh()) + model.harmonic_bias(context)
    for block in model.blocks[model.injection_block:]:
        hidden = block(hidden)
    real, imag = spec[None, ..., 0], spec[None, ..., 1]
    mag = (real.square() + imag.square()).sqrt().clamp_min(1e-8)
    amp = mag * (2 * torch.sigmoid(model.mag_head(hidden)).squeeze(1))
    phase = torch.atan2(imag, real) + .5 * math.pi * model.phase_head(hidden).tanh().squeeze(1)
    enhanced = torch.stack([amp * phase.cos(), amp * phase.sin()], dim=-1)[0]
    return frontend.base.legacy.complex_istft(enhanced, length=length, n_fft=frontend.n_fft,
                                            hop_length=frontend.hop)


def source_pair(base, entry, files):
    index, item, _ = entry
    speech = base.legacy.load_audio_mono(str(files[item["speech_audio"]][0]), sample_rate=16000)
    track = base.legacy.load_audio_mono(str(files[item["music_audio"]][0]), sample_rate=16000)
    return base.legacy.mix_at_snr(speech, track, snr_db=float(item["snr_db"]),
                                 start=(index * 16000) % max(1, track.numel()))


def prepare(evaluate, base, entries, files, archived, hpss):
    data, rows = [], []
    for pos, entry in enumerate(entries):
        index, item, snr = entry
        pair = source_pair(base, entry, files)
        if (evaluate.tensor_hash(pair.speech) != archived[pos]["speech_sha256"]
                or evaluate.tensor_hash(pair.mixture) != archived[pos]["mixture_sha256"]):
            raise ValueError("Input waveform does not match archived evidence: " + item["id"])
        pitch_s = periodicity(pair.speech.numpy(), 65, 450)
        pitch_m = periodicity(pair.scaled_noise.numpy(), 55, 1000)
        speech_energy = float(pair.speech.double().square().sum())
        music_energy = float(pair.scaled_noise.double().square().sum())
        hp = np.clip(hpss[item["music_audio"]], 1e-6, 1-1e-6)
        if min(speech_energy, music_energy) <= 0:
            raise ValueError("Zero-energy source prevents pairing")
        rows.append(dict(position=pos, manifest_index=index, id=item["id"], snr_db=snr,
            music=item["music_audio"], samples=pair.speech.numel(),
            speech_db=10 * np.log10(speech_energy / pair.speech.numel()),
            music_hp_db=10 * np.log10(hp / (1-hp)),
            music_pitch_salience=pitch_m["salience"], speech_f0_iqr_st=pitch_s["f0_iqr_st"],
            speech_voiced_fraction=pitch_s["voiced_fraction"],
            music_energy_fraction=music_energy / (music_energy + speech_energy)))
        data.append((pair.speech, pair.scaled_noise, pair.mixture))
        if (pos + 1) % 100 == 0 or pos + 1 == len(entries):
            print(f"Waveforms and acoustic features: {pos+1}/{len(entries)}", flush=True)
    return data, rows


def gain(rows, mode, control):
    if mode == "swap_mean":
        # WER/bootstrap use the arithmetic mean of the two matched assignments.
        rows = [{**r, mode: {k: (r["swap_1"][k] + r["swap_2"][k]) / 2
                             for k in ("errors", "words", "si_snr_improvement")}} for r in rows]
    base_errors = sum(r[control]["errors"] for r in rows)
    errors = sum(r[mode]["errors"] for r in rows)
    words = sum(r[control]["words"] for r in rows)
    si_delta = sum(r[mode]["si_snr_improvement"] - r[control]["si_snr_improvement"] for r in rows)
    return dict(wer_pct=100*errors/words, wer_delta_pp=100*(errors-base_errors)/words,
                wer_delta_ci95_track=diag.track_interval(rows, control, mode),
                si_snri_delta_db=si_delta/len(rows))


def corr(values, outcomes, snrs):
    from scipy.stats import rankdata

    def coef(a, b):
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.clip(np.dot(a, b) / norm, -1, 1)) if norm > 1e-12 else None

    groups, a, b = {}, [], []
    for key in sorted(set(snrs), key=float):
        idx = snrs == key
        x, y = rankdata(values[idx]), rankdata(outcomes[idx])
        x, y = x - x.mean(), y - y.mean()
        groups[key] = dict(n=int(idx.sum()), rho=coef(x, y))
        if np.linalg.norm(x) > 0 and np.linalg.norm(y) > 0:
            a.extend(x / np.linalg.norm(x) * np.sqrt(len(x)))
            b.extend(y / np.linalg.norm(y) * np.sqrt(len(y)))
    x, y = rankdata(values), rankdata(outcomes)
    return dict(n=len(values), pooled_rho=coef(x-x.mean(), y-y.mean()),
                within_snr_rank_rho=coef(np.asarray(a), np.asarray(b)), by_snr=groups)


def associations(rows, meta, contrasts):
    result = {}
    for key, difference in contrasts.items():
        result[key] = {}
        for name in FEATURES:
            selected = [(m[name], difference(row), m["snr_db"]) for row, m in zip(rows, meta, strict=True)
                        if m[name] is not None]
            if not selected:
                continue
            x, y, s = map(np.asarray, zip(*selected))
            value = corr(x, y, s)
            if name == "music_energy_fraction":
                value.pop("within_snr_rank_rho")
                value.pop("by_snr")
                value["note"] = "The design fixes this fraction by SNR; pooled result is descriptive."
            result[key][name] = value
    return result


def study_arm(torch, evaluate, base, arm, checkpoint, prior, reference, recognizer, labels,
              data, meta, donors, out, smoke):
    frontend = evaluate.Frontend(SimpleNamespace(front_end="checkpoint", checkpoint=checkpoint),
                                 base, torch, None, None)
    for field in ("checkpoint_sha256", "loaded_state_sha256"):
        if frontend.details[field] != prior["frontend"][field]:
            raise ValueError(f"Archived checkpoint mismatch for {arm}: {field}")
    model = frontend.model
    if model.injection_block != len(model.blocks)//2:
        raise ValueError("Unexpected injection architecture")
    out.mkdir()
    evaluate.json_new(out / "checkpoint.json", frontend.details)
    totals, cache = {}, []
    start = time.monotonic()
    stft = lambda wave: base.legacy.complex_stft(wave, frontend.n_fft, frontend.hop)
    features = model.harmonic_features

    def spec_features(spec):
        mag = (spec[..., 0].square() + spec[..., 1].square()).sqrt().clamp_min(1e-8)
        return features(mag[None])

    with torch.inference_mode():
        for pos, ((_, _, mixed), m) in enumerate(zip(data, meta, strict=True)):
            feat = spec_features(stft(mixed.cuda()))
            context = model.aligned_context(*feat)
            reduction = context.sum(dim=-1, keepdim=True, dtype=torch.float64)
            key = m["snr_db"]
            if key not in totals:
                totals[key] = [torch.zeros_like(reduction), 0]
            totals[key][0].add_(reduction)
            totals[key][1] += context.shape[-1]
            cache.append(tuple(t.cpu() for t in feat))
            if (pos + 1) % 250 == 0 or pos + 1 == len(data):
                print(f"{arm} bucket calibration: {pos+1}/{len(data)}", flush=True)
        means = {k: (total / count).float() for k, (total, count) in totals.items()}
        torch.cuda.reset_peak_memory_stats()
        results = []
        with (out / "items.jsonl").open("x", encoding="utf-8") as stream:
            for pos, ((speech, noise, mixed), m, old) in enumerate(zip(data, meta, reference, strict=True)):
                speech, noise, mixed = (wave.cuda() for wave in (speech, noise, mixed))
                spec = stft(mixed)
                feats = tuple(t.cuda() for t in cache[pos])
                frames = spec.shape[-2]
                permutation = np.random.default_rng(49157 + m["manifest_index"]).permutation(frames)
                index = torch.as_tensor(permutation, device="cuda", dtype=torch.long)
                prev = {}

                def capture(_module, _inputs, value):
                    prev["hidden"] = value

                handle = model.blocks[model.injection_block-1].register_forward_hook(capture)
                try:
                    normal = frontend(mixed)
                finally:
                    handle.remove()
                pair_a, pair_b = (donor[pos] for donor in donors)
                inputs = {
                    "bucket_mean": means[m["snr_db"]].expand(-1, -1, -1, frames),
                    "swap_1": tuple(fit_time(t, frames).cuda() for t in cache[pair_a]),
                    "swap_2": tuple(fit_time(t, frames).cuda() for t in cache[pair_b]),
                    "time_shuffle": tuple(t.index_select(-1, index) for t in feats),
                    "time_mean": tuple(t.mean(dim=-1, keepdim=True).expand_as(t) for t in feats),
                    "speech_only": spec_features(stft(speech)),
                    "music_only": spec_features(stft(noise)),
                    "higher_snr": spec_features(stft(speech + noise * (10**(-5/20)))),
                }
                si_base = float(base.legacy.si_snr(mixed[None], speech[None])[0])
                row = dict(id=m["id"], music=m["music"], snr_db=m["snr_db"], archive_hyp=old["hyp"])
                for mode in MODES:
                    if mode == "normal":
                        enhanced = normal
                        if smoke:
                            reconstructed = finish(torch, frontend, prev["hidden"], spec,
                                                   model.aligned_context(*feats), speech.numel())
                            torch.testing.assert_close(enhanced, reconstructed, atol=0, rtol=0)
                    else:
                        pair = inputs[mode]
                        context = pair if mode == "bucket_mean" else model.aligned_context(*pair)
                        enhanced = finish(torch, frontend, prev["hidden"], spec, context, speech.numel())
                        if smoke:
                            with patch.object(model, "aligned_context", return_value=context):
                                torch.testing.assert_close(enhanced, frontend(mixed), atol=0, rtol=0)
                    if not bool(torch.isfinite(enhanced).all()):
                        raise ValueError(f"Nonfinite waveform: {arm}/{mode}/{m['id']}")
                    emission, _ = recognizer(enhanced[None])
                    hyp = evaluate.normalize_text(base.legacy.greedy_decode(emission[0].cpu(), labels))
                    row[mode] = dict(snr_db=m["snr_db"], hyp=hyp, **evaluate.alignment(old["ref"], hyp),
                                     si_snr_improvement=float(base.legacy.si_snr(enhanced[None], speech[None])[0])-si_base)
                if row["normal"]["hyp"] != old["hyp"]:
                    raise ValueError(f"Normal transcript not reproduced: {arm}/{m['id']}")
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                results.append(row)
                if (pos + 1) % 25 == 0 or pos in (0, len(data)-1):
                    print(f"{arm} eval: {pos+1}/{len(data)} ({time.monotonic()-start:.1f}s)", flush=True)
    scopes = {"all": results}
    for key in means:
        scopes["snr_" + key] = [row for row in results if row["snr_db"] == key]
    report = {}
    for name, subset in scopes.items():
        metrics = {mode: evaluate.aggregate([r[mode] for r in subset])["overall"] for mode in MODES}
        effects = {mode: gain(subset, mode, "normal") for mode in (*MODES[1:], "swap_mean")}
        report[name] = dict(metrics=metrics, effects=effects)
    evaluate.json_new(out / "summary.json", dict(groups=report, elapsed=time.monotonic()-start,
        bucket_frames={key: vals[1] for key, vals in totals.items()}, normal_exact=len(results),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        items_sha256=evaluate.sha_file(out / "items.jsonl")))
    return results, report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="Smoke only: take this many rows per SNR")
    args = ap.parse_args()
    if args.limit < 0 or (args.limit and "smoke" not in args.out_dir.name):
        ap.error("Limits require a smoke output")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    root = args.root.resolve()
    sys.path.insert(0, str(root / "scripts/generic_supplement_20261101"))
    import generic_evaluate as evaluate
    import torch
    import torchaudio

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    out = evaluate.claim_output(args.out_dir)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    run = root / "runs/generic_supplement_20261101"
    frozen = root / "scripts/generic_frozen_20261027"
    manifest = run / "data/manifests/dev.jsonl"
    entries = evaluate.read_manifest(manifest)
    if args.limit:
        by_snr = {}
        for entry in entries:
            by_snr.setdefault(entry[2], []).append(entry)
        entries = sorted(entry for group in by_snr.values() for entry in group[:args.limit])
    reference, prior = diag.historical(evaluate, run, manifest, entries)
    files = diag.verify_files(evaluate, entries, reference[diag.ARMS[0]], root/"data/raw", root/"data/raw")
    base = evaluate.runtime(frozen)
    source = evaluate.source_provenance(SimpleNamespace(frozen=frozen))
    for arch in prior.values():
        if any(arch[key] != source[key] for key in ("source_bundle_sha256", "evaluator_sha256")):
            raise ValueError("Archived evaluator or frozen sources differ")
    hpss_path = root / "runs/generic_diagnostics_20261106/full_dev_v2/track_hpss.json"
    hpss = json.loads(hpss_path.read_text())
    recognizer, bundle, pin = evaluate.load_official("base", args.assets/"pins", torch, torchaudio)
    if any(arch["recognizer"]["loaded_state_sha256"] != pin["loaded_state_sha256"] for arch in prior.values()):
        raise ValueError("Archived recognizer differs")
    recognizer.cuda()
    evaluate.json_new(out/"provenance.json", dict(**source, script_sha256=evaluate.sha_file(__file__),
        diagnostics_sha256=evaluate.sha_file(diag.__file__), manifest_sha256=evaluate.sha_file(manifest),
        hpss_sha256=evaluate.sha_file(hpss_path), recognizer=pin, archive_rows=len(entries), smoke=bool(args.limit),
        gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), torchaudio=str(torchaudio.__version__),
        bucket_average="SNR bucket, actual pre-FiLM context, frame-weighted over the same dev set; diagnostic only",
        swap="SNR-matched two bijections, different donor tracks, matched duration and speech dBFS",
        higher_snr_db_delta=5, units=MODES))
    started = time.monotonic()
    data, meta = prepare(evaluate, base, entries, files, reference[diag.ARMS[0]], hpss)
    donors = match_donors(meta)
    expected = set(range(len(meta)))
    if any(set(trial) != expected or set(trial.values()) != expected for trial in donors):
        raise ValueError("Donor assignments are not complete bijections")
    for pos, row in enumerate(meta):
        candidates = [meta[assignment[pos]] for assignment in donors]
        if candidates[0]["id"] == candidates[1]["id"] or any(
            cand["music"] == row["music"] or cand["snr_db"] != row["snr_db"] for cand in candidates
        ):
            raise ValueError("Donor constraints violated: " + row["id"])
        row["donors"] = [meta[assignment[pos]]["id"] for assignment in donors]
        row["donor_duration_ratio"] = [meta[assignment[pos]]["samples"]/row["samples"] for assignment in donors]
        row["donor_speech_db_diff"] = [meta[assignment[pos]]["speech_db"]-row["speech_db"] for assignment in donors]
    evaluate.json_new(out/"pairs_and_acoustics.json", meta)
    results, reports, links = {}, {}, {}
    for arm in diag.ARMS:
        checkpoint = run / "training" / f"seed3407_stage3_{arm}" / "checkpoint_step3000.pt"
        results[arm], reports[arm] = study_arm(torch, evaluate, base, arm, checkpoint, prior[arm],
            reference[arm], recognizer, bundle.get_labels(), data, meta, donors, out/arm, bool(args.limit))
        contrasts = {mode: lambda row, mode=mode: row["normal"]["si_snr_improvement"]-row[mode]["si_snr_improvement"]
                     for mode in MODES[1:]}
        contrasts["swap_mean"] = lambda row: row["normal"]["si_snr_improvement"] - (
            row["swap_1"]["si_snr_improvement"] + row["swap_2"]["si_snr_improvement"]) / 2
        links[arm] = associations(results[arm], meta, contrasts)
        evaluate.json_new(out/arm/"associations.json", links[arm])
    interactions = {}
    for arm in diag.ARMS[1:]:
        pairs = list(zip(results[diag.ARMS[0]], results[arm], strict=True))
        interactions[arm] = {}
        for mode in (*MODES[1:], "swap_mean"):
            diffs = []
            for h, c in pairs:
                def error_delta(row):
                    errors = row[mode]["errors"] if mode != "swap_mean" else (row["swap_1"]["errors"]+row["swap_2"]["errors"])/2
                    return errors-row["normal"]["errors"]
                delta = error_delta(h)-error_delta(c)
                diffs.append(dict(music=h["music"], a={"words": h["normal"]["words"], "errors": 0},
                                  b={"errors": delta}))
            interactions[arm][mode] = dict(wer_interaction_pp=100*sum(d["b"]["errors"] for d in diffs)
                /sum(d["a"]["words"] for d in diffs), ci95_track=diag.track_interval(diffs, "a", "b"))
        links["harmonic_vs_"+arm] = associations(pairs, meta, {"normal": lambda pair:
            pair[0]["normal"]["si_snr_improvement"]-pair[1]["normal"]["si_snr_improvement"]})
    evaluate.json_new(out/"summary.json", dict(arms=reports, topology_interactions=interactions,
        associations=links, rows=len(entries), elapsed_seconds=time.monotonic()-started,
        smoke=bool(args.limit), metadata_sha256=evaluate.sha_file(out/"pairs_and_acoustics.json")))


if __name__ == "__main__":
    main()
