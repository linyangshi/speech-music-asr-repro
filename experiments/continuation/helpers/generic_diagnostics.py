"""Dev-only interventions on the frozen seed-3407 harmonic checkpoint."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


MODES = ("normal", "film_off", "music_only", "music_rms_matched")
ARMS = ("harmonic_fc", "ordinary_fc", "shuffled_fc")


def hpss_share(magnitude):
    from scipy.ndimage import median_filter

    h = median_filter(magnitude, size=(1, 17), mode="reflect")
    p = median_filter(magnitude, size=(17, 1), mode="reflect")
    energy = magnitude ** 2
    return float(np.sum(energy * (h ** 2 / (h ** 2 + p ** 2 + 1e-12))) /
                 max(np.sum(energy), 1e-12))


def historical(evaluate, run, manifest, entries):
    rows = {}
    evidence = {}
    for arm in ARMS:
        folder = run / "evaluation" / f"new_seed3407_{arm}_dev"
        provenance = json.loads((folder / "provenance.json").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        path = folder / "per_utterance.csv"
        if (provenance["manifest_sha256"] != evaluate.sha_file(manifest)
                or provenance["backend"] != "base" or summary["smoke"]
                or summary["per_utterance_sha256"] != evaluate.sha_file(path)):
            raise ValueError(f"Archived evidence mismatched: {arm}")
        with path.open(newline="") as stream:
            by_id = {r["id"]: r for r in csv.DictReader(stream)}
        rows[arm] = [by_id[item["id"]] for _, item, _ in entries]
        evidence[arm] = provenance
    for arm in ARMS[1:]:
        evaluate.pair_rows(rows[arm], rows[ARMS[0]])
        if evidence[arm]["recognizer"]["loaded_state_sha256"] != evidence[ARMS[0]]["recognizer"]["loaded_state_sha256"]:
            raise ValueError("Historical recognizer mismatch")
    return rows, evidence


def verify_files(evaluate, entries, reference, old_raw, new_raw):
    files = {}
    for (index, item, snr), archived in zip(entries, reference, strict=True):
        if (str(index), snr, evaluate.normalize_text(item["text"])) != (
                archived["manifest_index"], archived["snr_db"], archived["ref"]):
            raise ValueError("Archived reference mismatch")
        for field in ("speech_audio", "music_audio"):
            path = item[field]
            if path not in files:
                source = new_raw / Path(path).relative_to(old_raw)
                files[path] = (source, evaluate.sha_file(source))
            if files[path][1] != archived[field + "_file_sha256"]:
                raise ValueError("Archived input file SHA256 mismatch: " + path)
    return files


def modulation(torch, hidden, gain, bias, next_hidden):
    gain = gain.tanh()
    # Match the forward's FP32 operation order before measuring the residual.
    expected = hidden * (1 + gain) + bias
    torch.testing.assert_close(next_hidden, expected, atol=0, rtol=0)
    actual = next_hidden - hidden
    norm = hidden.norm().clamp_min(1e-8)
    return dict(gain_abs=float(gain.abs().mean()), bias_abs=float(bias.abs().mean()),
                gain_saturated=float((gain.abs() > 0.95).float().mean()),
                gain_relative=float((hidden * gain).norm() / norm),
                bias_relative=float(bias.norm() / norm),
                modulation_relative=float(actual.norm() / norm))


def enhance(torch, frontend, mixture_spec, music_mag, mode, length):
    model = frontend.model
    captured = {}

    def record(name, zero=False):
        def hook(_module, _inputs, value):
            captured[name] = value
            return torch.zeros_like(value) if zero else None
        return hook

    def pre(_module, args):
        captured["next_hidden"] = args[0]

    with ExitStack() as stack:
        if mode in ("music_only", "music_rms_matched"):
            original = model.harmonic_features

            def oracle(mixture_mag):
                mag = music_mag
                if mode == "music_rms_matched":
                    mag = mag * (mixture_mag.norm() / mag.norm().clamp_min(1e-8))
                return original(mag)

            stack.enter_context(patch.object(model, "harmonic_features", oracle))
        for name in ("gain", "bias"):
            module = getattr(model, "harmonic_" + name)
            stack.callback(module.register_forward_hook(record(name, zero=mode == "film_off")).remove)
        stack.callback(model.blocks[model.injection_block - 1].register_forward_hook(record("hidden")).remove)
        stack.callback(model.blocks[model.injection_block].register_forward_pre_hook(pre).remove)
        enhanced = model(mixture_spec[None]).separated_spec[0]
    if mode == "film_off":
        torch.testing.assert_close(captured["hidden"], captured["next_hidden"], atol=0, rtol=0)
        activity = {}
    else:
        activity = modulation(torch, **captured)
    legacy = frontend.base.legacy
    wave = legacy.complex_istft(enhanced, length=length, n_fft=frontend.n_fft, hop_length=frontend.hop)
    if wave.numel() != length or not bool(torch.isfinite(wave).all()):
        raise ValueError("Invalid enhanced waveform")
    return wave, activity


def track_interval(rows, a, b):
    """Paired track-cluster bootstrap; output is WER(b) - WER(a) in pp."""
    tracks = {}
    for row in rows:
        values = tracks.setdefault(row["music"], [0, 0])
        values[0] += row[b]["errors"] - row[a]["errors"]
        values[1] += row[a]["words"]
    if len(tracks) < 2:
        return None
    values = np.asarray([tracks[key] for key in sorted(tracks)])
    draws = np.random.default_rng(3407).integers(len(values), size=(4000, len(values)))
    totals = values[draws].sum(axis=1)
    return (100 * np.quantile(totals[:, 0] / totals[:, 1], [.025, .975])).tolist()


def summarize(evaluate, rows, scores):
    threshold = float(np.median(list(scores.values())))
    scopes = {"all": rows}
    for key in sorted({r["normal"]["snr_db"] for r in rows}, key=float):
        scopes["snr_" + key] = [r for r in rows if r["normal"]["snr_db"] == key]
    for label, selected in list(scopes.items()):
        for group, high in (("low", False), ("high", True)):
            scopes[f"{label}_{group}"] = [r for r in selected if (scores[r["music"]] >= threshold) == high]
    comparisons = (("normal", "film_off"), ("music_only", "normal"),
                   ("music_rms_matched", "normal"), ("normal", "ordinary_fc"),
                   ("normal", "shuffled_fc"))
    report = {}
    for label, selection in scopes.items():
        if not selection:
            continue
        values = {mode: evaluate.aggregate([r[mode] for r in selection])["overall"]
                  for mode in (*MODES, *ARMS[1:])}
        gains = {}
        for a, b in comparisons:
            diff = values[b]["wer_pct"] - values[a]["wer_pct"]
            gains[a + "_over_" + b] = dict(pp=diff, ci95_track=track_interval(selection, a, b))
        film = {}
        for mode in ("normal", "music_only", "music_rms_matched"):
            activity = [row[mode]["film"] for row in selection]
            film[mode] = {key: float(np.median([item[key] for item in activity]))
                          for key in activity[0]}
        report[label] = dict(tracks=len({r["music"] for r in selection}),
                             metrics=values, gains=gains, film_medians=film)
    return dict(track_hpss_threshold=threshold, groups=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0 or (args.limit and "smoke" not in args.out_dir.name):
        parser.error("Limited runs must use a smoke output")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    root = args.root.resolve()
    run = root / "runs/generic_supplement_20261101"
    sys.path.insert(0, str(root / "scripts/generic_supplement_20261101"))
    import generic_evaluate as evaluate
    import torch
    import torchaudio
    import soundfile as sf

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    out = evaluate.claim_output(args.out_dir)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    manifest = run / "data/manifests/dev.jsonl"
    frozen = root / "scripts/generic_frozen_20261027"
    entries = evaluate.read_manifest(manifest, limit=args.limit)
    reference, evidence = historical(evaluate, run, manifest, entries)
    files = verify_files(evaluate, entries, reference[ARMS[0]], root / "data/raw", args.assets / "dev_audio")
    print(f"Verified archived file hashes: {len(files)}; utterances: {len(entries)}", flush=True)
    base = evaluate.runtime(frozen)
    source = evaluate.source_provenance(SimpleNamespace(frozen=frozen))
    prior = evidence[ARMS[0]]
    if (source["source_bundle_sha256"] != prior["source_bundle_sha256"]
            or source["evaluator_sha256"] != prior["evaluator_sha256"]):
        raise RuntimeError("Frozen evaluator/source differs from archived run")
    weight_dir = args.assets / "pins"
    checkpoint = run / "training/seed3407_stage3_harmonic_fc/checkpoint_step3000.pt"
    frontend = evaluate.Frontend(SimpleNamespace(front_end="checkpoint", checkpoint=checkpoint),
                                 base, torch, torchaudio, weight_dir)
    if (frontend.details["loaded_state_sha256"] != prior["frontend"]["loaded_state_sha256"]
            or frontend.details["checkpoint_sha256"] != prior["frontend"]["checkpoint_sha256"]):
        raise RuntimeError("Checkpoint is not the archived dev model")
    recognizer, bundle, decoder_pin = evaluate.load_official("base", weight_dir, torch, torchaudio, prepare=True)
    if decoder_pin["loaded_state_sha256"] != prior["recognizer"]["loaded_state_sha256"]:
        raise RuntimeError("Recognizer differs from archived run")
    recognizer.to("cuda")
    evaluate.json_new(out / "provenance.json", dict(**source, script_sha256=evaluate.sha_file(__file__),
        manifest_sha256=evaluate.sha_file(manifest), frontend=frontend.details, recognizer=decoder_pin,
        torch=str(torch.__version__), torchaudio=str(torchaudio.__version__),
        gpu=torch.cuda.get_device_name(0), n_entries=len(entries), smoke=bool(args.limit)))
    stft = base.legacy.complex_stft
    rows, scores = [], {}
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), (out / "items.jsonl").open("x", encoding="utf-8") as stream:
        for position, (index, item, snr) in enumerate(entries):
            archived = reference[ARMS[0]][position]
            speech = base.legacy.load_audio_mono(str(files[item["speech_audio"]][0]), sample_rate=16000)
            path = files[item["music_audio"]][0]
            music = base.legacy.load_audio_mono(str(path), sample_rate=16000)
            mix = base.legacy.mix_at_snr(speech, music, snr_db=float(item["snr_db"]),
                                         start=(index * 16000) % max(1, music.numel()))
            if (evaluate.tensor_hash(speech) != archived["speech_sha256"]
                    or evaluate.tensor_hash(mix.mixture) != archived["mixture_sha256"]):
                raise ValueError("Archived waveform hash mismatch at " + item["id"])
            del music
            if item["music_audio"] not in scores:
                info = sf.info(path)
                if info.samplerate != 16000 or info.channels != 1:
                    raise ValueError("HPSS track proxy expects 16 kHz mono")
                count = min(24 * 16000, info.frames)
                samples, _ = sf.read(path, start=(info.frames - count) // 2, frames=count, dtype="float32")
                scores[item["music_audio"]] = hpss_share(stft(torch.from_numpy(samples)).norm(dim=-1).numpy())
            speech, mixed, noise = (v.to("cuda") for v in (speech, mix.mixture, mix.scaled_noise))
            spec = stft(mixed, frontend.n_fft, frontend.hop)
            music_mag = stft(noise, frontend.n_fft, frontend.hop).norm(dim=-1)[None].clamp_min(1e-8)
            baseline_si = float(base.legacy.si_snr(mixed[None], speech[None])[0])
            row = dict(id=item["id"], music=item["music_audio"], manifest_index=index,
                       archive_hyp=archived["hyp"], speech_sha256=archived["speech_sha256"],
                       mixture_sha256=archived["mixture_sha256"])
            for arm in ARMS[1:]:
                old = reference[arm][position]
                row[arm] = dict(snr_db=snr, **{k: int(old[k]) for k in evaluate.COUNTS},
                                si_snr_improvement=float(old["si_snr_improvement"]))
            for mode in MODES:
                wave, activity = enhance(torch, frontend, spec, music_mag, mode, speech.numel())
                logits, _ = recognizer(wave[None])
                hyp = evaluate.normalize_text(base.legacy.greedy_decode(logits[0].cpu(), bundle.get_labels()))
                row[mode] = dict(snr_db=snr, hyp=hyp, **evaluate.alignment(archived["ref"], hyp),
                                 si_snr_improvement=float(base.legacy.si_snr(wave[None], speech[None])[0]) - baseline_si,
                                 film=activity)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            if len(rows) == 1 or len(rows) % 25 == 0 or len(rows) == len(entries):
                print(f"{len(rows)}/{len(entries)} utterances: {time.monotonic() - started:.1f}s", flush=True)
    report = summarize(evaluate, rows, scores)
    evaluate.json_new(out / "track_hpss.json", scores)
    evaluate.json_new(out / "summary.json", dict(**report, mode="dev_diagnostic", smoke=bool(args.limit),
        n_items=len(rows), elapsed_seconds=time.monotonic() - started,
        transcript_agreement=sum(r["archive_hyp"] == r["normal"]["hyp"] for r in rows) / len(rows),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        items_sha256=evaluate.sha_file(out / "items.jsonl")))


if __name__ == "__main__":
    main()
