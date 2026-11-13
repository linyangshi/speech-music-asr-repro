"""Frozen development-only max/min and SI-SNR-matched condition diagnostics."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import sys
import time
from unittest.mock import patch

import numpy as np

import generic_condition_followup as follow
import generic_condition_study as study


def feature_pair(torch, energy, mask):
    spatial = torch.einsum("bpt,pf->bft", energy, mask)
    spatial = spatial / mask.sum(0).clamp_min(1.0)[None, :, None]
    spatial = spatial / (spatial.mean((1, 2), keepdim=True) + 1e-8)
    return energy, torch.log1p(spatial).unsqueeze(1)


def matched_mix(torch, speech, music, target_db, si_snr):
    s = speech.double() - speech.double().mean()
    m = music.double() - music.double().mean()
    norm = s.square().sum()
    parallel = torch.dot(s, m) / norm
    perp = (m - parallel * s).square().sum()
    # Solve the SI-SNR of s + a*m while retaining the original music waveform.
    inverse_scale = torch.sqrt(10.0 ** (target_db / 10.0) * perp / norm) - parallel
    if not bool(torch.isfinite(inverse_scale) & (inverse_scale > 0)):
        raise ValueError(f"No positive music scale matches {target_db:.3f} dB")
    wave = speech + music / inverse_scale.to(music)
    achieved = float(si_snr(wave[None], speech[None])[0])
    if abs(achieved - target_db) > .015:
        raise ValueError(f"SI-SNR match failed: {achieved:.4f} vs {target_db:.4f}")
    return wave, achieved


def word_spans(indices, labels):
    words, word, start, end, previous = [], "", 0, 0, -1
    for i, idx in enumerate(indices):
        token = labels[idx] if idx != previous and idx != 0 else ""
        if token and not ("A" <= token <= "Z"):
            if word:
                words.append((word, start, end))
            word = ""
        elif token:
            if not word:
                start = i
            word += token
            end = i + 1
        elif idx and idx == previous and word:
            end = i + 1
        previous = idx
    if word:
        words.append((word, start, end))
    return words


def edit_positions(reference, hypothesis):
    ref, hyp = reference.split(), hypothesis.split()
    rows = [[(j, 0, 0, j, 2) for j in range(len(hyp) + 1)]]
    for i, word in enumerate(ref, 1):
        line = [(i, 0, i, 0, 1)]
        for j, predicted in enumerate(hyp, 1):
            cost, s, d, ins, _ = rows[-1][j - 1]
            diff = int(word != predicted)
            a = (cost + diff, s + diff, d, ins, 0)
            cost, s, d, ins, _ = rows[-1][j]
            b = (cost + 1, s, d + 1, ins, 1)
            cost, s, d, ins, _ = line[-1]
            line.append(min(a, b, (cost + 1, s, d, ins + 1, 2)))
        rows.append(line)
    i, j = len(ref), len(hyp)
    correct, deleted = {}, set()
    while i or j:
        move = rows[i][j][-1]
        if move == 0:
            i, j = i - 1, j - 1
            if ref[i] == hyp[j]:
                correct[i] = j
        elif move == 1:
            i -= 1
            deleted.add(i)
        else:
            j -= 1
    if len(deleted) != rows[-1][-1][2]:
        raise ValueError("Invalid deletion backtrace")
    return correct, deleted


def voiced_frames(wave, hop):
    # First-pass autocorrelation, with no clean waveform used for localization.
    size = 640
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(wave, size // 2), size)[::hop].copy()
    frames -= frames.mean(1, keepdims=True)
    power = np.cumsum(np.pad(frames**2, ((0, 0), (1, 0))), axis=1)
    lags = np.arange(35, 248)
    ac = np.fft.irfft(np.abs(np.fft.rfft(frames, n=2048))**2)[:, lags]
    denom = np.sqrt(np.maximum(0, power[:, size-lags] * (power[:, -1, None] - power[:, lags])))
    corr = ac / np.maximum(denom, 1e-10)
    peaks = (corr[:, 1:-1] >= corr[:, :-2]) & (corr[:, 1:-1] > corr[:, 2:])
    rms = np.sqrt(power[:, -1] / size)
    return ((peaks & (corr[:, 1:-1] >= .65)).any(1)
            & (rms > max(1e-7, np.quantile(rms, .95) * 10**(-35/20))))


def deletion_evidence(torch, first, energies, first_path, second_hyp, ref, labels, hop, expected):
    spans = word_spans(first_path, labels)
    first_hyp = " ".join(x[0] for x in spans)
    if first_hyp != expected:
        raise ValueError("Greedy CTC timing does not reproduce the baseline transcript")
    correct, _ = edit_positions(ref, first_hyp)
    still_correct, deleted = edit_positions(ref, second_hyp)
    mix_e, first_e = energies
    powers = [x.double().expm1().sum(1)[0].cpu().numpy() for x in (mix_e, first_e)]
    db = 10 * np.log10((powers[1]+1e-8)/(powers[0]+1e-8))
    voiced = voiced_frames(first.cpu().numpy(), hop)[:len(db)]
    if len(voiced) != len(db):
        raise ValueError("Frame grid mismatch")
    # wav2vec2-base feature strides yield 320 samples; RF is 400 samples.
    frame_grid = np.arange(len(db)) * hop
    records = []
    for k in sorted(correct.keys() & (deleted | still_correct.keys())):
        _, start, end = spans[correct[k]]
        take = (frame_grid >= start*320 + 40) & (frame_grid < end*320 + 40)
        if not (take & voiced).any():
            records.append([int(k in deleted), None, None, None])
            continue
        selected = db[take & voiced]
        records.append([int(k in deleted), float((selected < 0).mean()),
                        float((selected < -3).mean()), float(selected.mean())])
    return records


def associations(rows):
    # Compare the deleted and retained word spans within the same utterance.
    def summarize(group):
        lost = [v for r in group for v in r["spans"] if v[0]]
        kept = [v for r in group for v in r["spans"] if not v[0]]
        differences = []
        for row in group:
            buckets = [[x[1:] for x in row["spans"] if x[0] == k and x[1] is not None] for k in (0, 1)]
            if all(buckets):
                differences.append(np.mean(buckets[1], 0) - np.mean(buckets[0], 0))
        def vals(data):
            usable = [v[1:] for v in data if v[1] is not None]
            return dict(total=len(data), voiced=len(usable),
                        mean=np.mean(usable, axis=0).tolist() if usable else None)
        cutoff = float(np.quantile([r["normal"]["si_snr_improvement"] for r in group], .2))
        low = [r for r in group if r["normal"]["si_snr_improvement"] <= cutoff]
        def fraction(data):
            vals = [v[0] for r in data for v in r["spans"]]
            return dict(deleted=sum(vals), eligible=len(vals), rate=sum(vals)/len(vals) if vals else None)
        return dict(deleted=vals(lost), retained=vals(kept), paired_utterances=len(differences),
                    paired_delta=np.mean(differences, axis=0).tolist() if differences else None,
                    low_first_si_cutoff=cutoff, low_first_si=fraction(low), all_first_si=fraction(group))
    return {key:summarize([r for r in rows if key in ("all", r["snr_db"])])
            for key in ("all", "-5", "0", "5", "10")}


def slope(rows):
    x = np.array([1-r["mix_clean_template_r"] for r in rows])
    y = np.array([r["oracle_speech"]["si_snr_improvement"]-r["normal"]["si_snr_improvement"] for r in rows])
    snr = np.array([r["snr_db"] for r in rows])
    by_music = defaultdict(lambda: np.zeros(2))
    for key in np.unique(snr):
        i = snr == key
        x[i] -= x[i].mean()
        y[i] -= y[i].mean()
    for row, a, b in zip(rows, x, y, strict=True):
        by_music[row["music"]] += [a*b, a*a]
    return {k:v.tolist() for k,v in by_music.items()}


def compare_slopes(left, right):
    groups = sorted(left)
    if set(groups) != set(right):
        raise ValueError("Unpaired track clusters")
    data = np.stack([[m[k] for k in groups] for m in (left, right)])
    rng = np.random.default_rng(3407)
    totals = data[:, rng.integers(len(groups), size=(4000, len(groups))), :].sum(axis=2)
    values = totals[..., 0] / totals[..., 1]
    point = data.sum(1)
    return dict(slopes=(point[:, 0]/point[:, 1]).tolist(),
                paired_ci95=np.quantile(values[0]-values[1],[.025,.975]).tolist())


def arm_run(torch, ev, base, args, frontend, data, meta, refs, previous, asr, labels, out, arm, targets):
    mode_names = ("normal", "self_condition", "fill_speech", "remove_residual", "matched_music")
    model = frontend.model
    stft = lambda w: base.legacy.complex_stft(w, frontend.n_fft, frontend.hop)
    def features(spec):
        return model.harmonic_features(spec.square().sum(-1).sqrt().clamp_min(1e-8)[None])
    cached = ARCHIVE / arm / "items.jsonl"
    evidence = json.loads((cached.parent/"summary.json").read_text())
    if ev.sha_file(cached) != evidence["items_sha256"]:
        raise ValueError("Invalid prior self-condition archive")
    old_rows = {r["id"]:r for r in map(json.loads, cached.read_text().splitlines())}
    rows = []
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), (out/"items.jsonl").open("x") as stream:
        for (s, m, x), meta_row, ref in zip(data, meta, refs, strict=True):
            key, snr = meta_row["id"], meta_row["snr_db"]
            if key not in targets:
                continue
            speech, music, mixed = s.cuda(), m.cuda(), x.cuda()
            old = old_rows[key]
            hidden = []
            handle = model.blocks[model.injection_block-1].register_forward_hook(
                lambda _mod, _in, result: hidden.append(result))
            try:
                first = frontend(mixed)
            finally:
                handle.remove()
            spec = stft(mixed)
            mix_energy = features(spec)[0]
            first_features = features(stft(first))
            first_energy = first_features[0]
            clean_energy = features(stft(speech))[0]
            if args.limit:
                torch.testing.assert_close(feature_pair(torch, first_energy, model.pitch_mask)[1],
                                           first_features[1], atol=0, rtol=0)
            metric = base.legacy.si_snr
            si_first = float(metric(first[None], speech[None])[0])
            si_mix = float(metric(mixed[None], speech[None])[0])
            other, achieved = matched_mix(torch, speech, music, si_first, metric)
            energy = {mode:op(first_energy, clean_energy) for mode,op in
                      (("fill_speech", torch.maximum), ("remove_residual", torch.minimum))}
            inputs = {"self_condition":first_features, "matched_music":features(stft(other))}
            inputs.update({k:feature_pair(torch,v,model.pitch_mask) for k,v in energy.items()})
            row = dict(id=key, music=meta_row["music"], snr_db=snr,
                       mix_clean_template_r=old["mix_clean_template_r"], oracle_speech=old["oracle_speech"],
                       target_si_snr_db=si_first, matched_si_snr_db=achieved)
            for mode in mode_names:
                if mode == "normal":
                    wave = first
                else:
                    context = model.aligned_context(*inputs[mode])
                    wave = study.finish(torch, frontend, hidden[0], spec, context, mixed.numel())
                    if args.limit:
                        with patch.object(model, "aligned_context", return_value=context):
                            torch.testing.assert_close(wave, frontend(mixed), atol=0, rtol=0)
                if not bool(torch.isfinite(wave).all()):
                    raise ValueError("Non-finite enhanced signal")
                emission, _ = asr(wave[None])
                emission = emission[0].cpu()
                hyp = ev.normalize_text(base.legacy.greedy_decode(emission, labels))
                row[mode] = dict(hyp=hyp, snr_db=snr, **ev.alignment(ref["ref"], hyp),
                                 si_snr_improvement=float(metric(wave[None], speech[None])[0])-si_mix)
                if mode == "normal":
                    first_path = emission.argmax(-1).tolist()
                if mode in ("normal", "self_condition") and (hyp != old[mode]["hyp"] or
                        abs(row[mode]["si_snr_improvement"]-old[mode]["si_snr_improvement"]) > 1e-5):
                    raise ValueError(f"Baseline mismatch: {arm}/{key}/{mode}")
            row["spans"] = deletion_evidence(torch, first, (mix_energy,first_energy), first_path,
                        row["self_condition"]["hyp"], ref["ref"], labels, frontend.hop, row["normal"]["hyp"])
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            if len(rows)%100 == 0 or len(rows)==len(targets):
                stream.flush()
                print(f"{arm}: {len(rows)}/{len(targets)} ({time.monotonic()-start:.1f}s)", flush=True)
    groups = {}
    for k in ("all", "-5", "0", "5", "10"):
        selected = [r for r in rows if k in ("all",r["snr_db"])]
        groups[k] = dict(metrics={mode:ev.aggregate([r[mode] for r in selected])["overall"] for mode in mode_names},
            effects={mode:study.gain(selected,mode,"normal") for mode in mode_names[1:]},
            against_self={mode:study.gain(selected,mode,"self_condition") for mode in mode_names[2:]},
            si_match_max_abs_db=max(abs(r["target_si_snr_db"]-r["matched_si_snr_db"]) for r in selected))
    return dict(groups=groups, deletion=associations(rows), slope_tracks=slope(rows), rows=len(rows),
                seconds=time.monotonic()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                items_sha256=ev.sha_file(out/"items.jsonl")),rows


if __name__ == "__main__":
    ARCHIVE = Path(sys.argv.pop(1))
    follow.run_arm = arm_run
    follow.diag.ARMS = ("harmonic_fc", "shuffled_fc")
    follow.main()
    output = Path(sys.argv[sys.argv.index("--out")+1])
    summary = json.loads((output/"summary.json").read_text())
    regression = compare_slopes(*(summary["arms"][a]["slope_tracks"] for a in follow.diag.ARMS))
    with (output/"regression.json").open("x") as file:
        json.dump(regression,file,indent=2,allow_nan=False)
