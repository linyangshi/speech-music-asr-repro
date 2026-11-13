"""Dev-only, single-utterance forensics; never relax the archived equality gate."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import difflib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np


SEED = 1234
ARM = "harmonic_fc"
TARGET = "5694-64038-0021__music-fma-0037__snr-5"
REPEATS = 5


def sequence_changes(before, after):
    return [dict(operation=op, before_slice=[i, j], after_slice=[k, l],
                 before=before[i:j], after=after[k:l])
            for op, i, j, k, l in difflib.SequenceMatcher(
                a=before, b=after, autojunk=False).get_opcodes() if op != "equal"]


def ctc_evidence(logits, labels):
    values = np.asarray(logits)
    if (values.ndim != 2 or not values.shape[0] or values.shape[1] != len(labels)
            or values.shape[1] < 2 or not np.isfinite(values).all()):
        raise ValueError("Expected finite frame-by-label emissions")
    # Stable sorting preserves the first-index tie rule used by greedy argmax.
    order = np.argsort(-values, axis=1, kind="stable")[:, :2]
    top = np.take_along_axis(values, order, axis=1).astype(np.float64)
    margin = top[:, 0] - top[:, 1]
    probability = np.exp(values.astype(np.float64) - values.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    top_probability = np.take_along_axis(probability, order, axis=1)
    greedy = values.argmax(axis=1).tolist()
    blank = labels.index("-") if "-" in labels else 0
    collapsed = [token for i, token in enumerate(greedy)
                 if (i == 0 or token != greedy[i-1]) and token != blank]
    frames = [dict(frame=i, first=int(a), first_label=labels[a], second=int(b),
                   second_label=labels[b], first_logit=float(top[i, 0]),
                   second_logit=float(top[i, 1]), logit_margin=float(margin[i]),
                   probability_margin=float(top_probability[i, 0]-top_probability[i, 1]))
              for i, (a, b) in enumerate(order)]
    return dict(greedy_token_ids=greedy, collapsed_token_ids=collapsed,
                collapsed_labels=[labels[i] for i in collapsed], blank_id=blank,
                frames=frames, margin_summary=dict(
                    minimum=float(margin.min()), median=float(np.median(margin)),
                    quantiles={str(q): float(np.quantile(margin, q)) for q in (.01, .05, .95)},
                    frames_below_1e_4=int((margin < 1e-4).sum()),
                    frames_below_1e_3=int((margin < 1e-3).sum()),
                    frames_below_1e_2=int((margin < 1e-2).sum())),
                lowest_margin_frames=[frames[i] for i in np.argsort(margin, kind="stable")[:32]])


def compare_logits(reference, current, labels):
    if reference.shape != current.shape:
        return dict(same_shape=False, reference_shape=list(reference.shape),
                    current_shape=list(current.shape), changed_greedy_frames=None)
    a, b = ctc_evidence(reference, labels), ctc_evidence(current, labels)
    changed = [dict(frame=i, reference=a["frames"][i], current=b["frames"][i],
                    max_abs_logit_delta=float(np.max(np.abs(
                        current[i].astype(np.float64)-reference[i].astype(np.float64)))))
               for i, (x, y) in enumerate(zip(a["greedy_token_ids"], b["greedy_token_ids"]))
               if x != y]
    delta = current.astype(np.float64)-reference.astype(np.float64)
    return dict(same_shape=True, exact_values_equal=bool(np.array_equal(reference, current)),
                max_abs_logit_delta=float(np.abs(delta).max()),
                rms_logit_delta=float(np.sqrt(np.square(delta).mean())),
                changed_greedy_frame_count=len(changed), changed_greedy_frames=changed,
                collapsed_token_changes=sequence_changes(a["collapsed_token_ids"], b["collapsed_token_ids"]))


def environment(torch, torchaudio):
    return dict(python=sys.version, platform=platform.platform(), torch=str(torch.__version__),
                torchaudio=str(torchaudio.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0),
                device_capability=list(torch.cuda.get_device_capability(0)),
                cpu_threads=torch.get_num_threads(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,
                matmul_precision=torch.get_float32_matmul_precision(),
                process_environment={k: os.environ.get(k) for k in (
                    "CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "TORCH_HOME",
                    "OMP_NUM_THREADS", "MKL_NUM_THREADS")})


def diagnose(args, ev, out):
    import torch
    import torchaudio
    import generic_condition_followup as follow
    import generic_condition_study as study
    import generic_diagnostics as diag

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no CPU fallback for archived GPU forensics")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    run = args.root / "runs/generic_supplement_20261101"
    frozen = args.root / "scripts/generic_frozen_20261027"
    manifest = run / "data/manifests/dev.jsonl"
    archive_dir = run / "evaluation" / f"new_seed{SEED}_{ARM}_dev"
    checkpoint = run / "training" / f"seed{SEED}_stage3_{ARM}" / "checkpoint_step3000.pt"
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(), seed=SEED, arm=ARM,
                    target_id=TARGET, repeats=REPEATS, split="dev", backend="base",
                    training=False, publication_metrics=False, gate_relaxation=False,
                    criterion="Exact archive transcript and enhanced-wave SHA plus all repeat hashes; no tolerance",
                    archive_logits="Not stored by the archived CSV evaluator; no archive frame-path comparison is possible",
                    state_reset_between_repeats=False, amp=False, input_dtype="float32",
                    note="A one-utterance pass cannot complete or certify the full-seed replication")
    ev.json_new(out / "protocol.json", protocol)
    entries = ev.read_manifest(manifest)
    matches = [i for i, (_, item, _) in enumerate(entries) if item["id"] == TARGET]
    if len(matches) != 1:
        raise ValueError("Expected exactly one target in the development manifest")
    # Use the unchanged archival helper: it verifies manifest, backend, smoke, and CSV hash.
    archived, prior = follow.archived(ev, run, manifest, entries, SEED, ARM)
    entry, reference = entries[matches[0]], archived[matches[0]]
    ev.json_new(out / "archive_reference.json", reference)
    baseline_files = [manifest, checkpoint, archive_dir / "per_utterance.csv",
                      archive_dir / "provenance.json", archive_dir / "summary.json"]
    protected = {str(path): ev.sha_file(path) for path in baseline_files}
    script_path = Path(__file__).resolve()
    script_sha256 = ev.sha_file(script_path)
    protected[str(script_path)] = script_sha256
    source = ev.source_provenance(SimpleNamespace(frozen=frozen))
    for field in ("source_bundle_sha256", "evaluator_sha256"):
        if source[field] != prior[field]:
            raise ValueError("Archived runtime identity mismatch: " + field)
    raw = args.root / "data/raw"
    files = diag.verify_files(ev, [entry], [reference], raw, raw)
    base = ev.runtime(frozen)
    pair = study.source_pair(base, entry, files)
    for name, wave in (("speech", pair.speech), ("mixture", pair.mixture)):
        if ev.tensor_hash(wave) != reference[name + "_sha256"]:
            raise ValueError("Archived input waveform mismatch: " + name)
        if wave.dtype != torch.float32 or wave.ndim != 1 or not bool(torch.isfinite(wave).all()):
            raise ValueError("Invalid fixed FP32 input waveform: " + name)
    if reference.get("num_samples") and pair.mixture.numel() != int(reference["num_samples"]):
        raise ValueError("Archived sample count mismatch")
    # Retain the official artifact validation, strict state load, and frozen frontend.
    frontend = ev.Frontend(SimpleNamespace(front_end="checkpoint", checkpoint=checkpoint),
                           base, torch, None, None)
    for field in ("checkpoint_sha256", "loaded_state_sha256"):
        if frontend.details[field] != prior["frontend"][field]:
            raise ValueError("Archived frontend mismatch: " + field)
    recognizer, bundle, pin = ev.load_official("base", args.assets / "pins", torch, torchaudio)
    if (pin["loaded_state_sha256"] != prior["recognizer"]["loaded_state_sha256"]
            or pin["sha256"] != prior["recognizer"]["sha256"]):
        raise ValueError("Archived recognizer state/artifact mismatch")
    labels = list(bundle.get_labels())
    if bundle.sample_rate != 16000 or ("labels" in prior and labels != prior["labels"]):
        raise ValueError("Archived recognizer sample rate or labels mismatch")
    if not reference.get("enhanced_sha256"):
        raise ValueError("Archive lacks enhanced waveform SHA; retain failure rather than weaken the gate")
    recognizer.cuda()
    before = dict(frontend=ev.state_hash(frontend.model.state_dict()),
                  recognizer=ev.state_hash(recognizer.state_dict()))
    mixed = pair.mixture.cuda()
    if ev.tensor_hash(mixed) != reference["mixture_sha256"]:
        raise ValueError("CUDA transfer changed fixed mixture")
    helper_files = [Path(module.__file__).resolve() for module in (ev, follow, study, diag)]
    helper_hashes = {str(path): ev.sha_file(path) for path in helper_files}
    current_env = environment(torch, torchaudio)
    ev.json_new(out / "provenance.json", dict(**source, **protocol, environment=current_env,
        archive_provenance=prior, frontend=frontend.details, recognizer=pin, labels=labels,
        inputs={k: dict(path=str(path), sha256=sha) for k, (path, sha) in files.items()},
        protected_artifacts=protected, helper_hashes=helper_hashes,
        script_sha256=script_sha256, input_speech_sha256=ev.tensor_hash(pair.speech),
        input_mixture_sha256=ev.tensor_hash(pair.mixture), verified_inputs=True,
        archive_environment_differences={key: dict(archive=prior[key], current=current_env[key])
            for key in ("torch", "torchaudio", "gpu", "cuda")
            if key in prior and prior[key] != current_env[key]}))
    with (out / "input.pt").open("xb") as stream:
        torch.save(dict(speech=pair.speech, mixture=pair.mixture, scaled_noise=pair.scaled_noise), stream)
    rows, reference_logits, reference_wave = [], None, None
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), (out / "repeats.jsonl").open("x", encoding="utf-8") as stream:
        for number in range(1, REPEATS+1):
            torch.cuda.synchronize()
            then = time.monotonic()
            enhanced = frontend(mixed)
            if enhanced.shape != mixed.shape or not bool(torch.isfinite(enhanced).all()):
                raise ValueError("Invalid frontend output")
            emissions, lengths = recognizer(enhanced[None])
            if (emissions.dtype != torch.float32 or emissions.ndim != 3 or emissions.shape[0] != 1
                    or not bool(torch.isfinite(emissions).all())):
                raise ValueError("Invalid FP32 recognizer output")
            torch.cuda.synchronize()
            logits = emissions[0].cpu().contiguous()
            wave = enhanced.cpu().contiguous()
            hypothesis = ev.normalize_text(base.legacy.greedy_decode(logits, labels))
            tokens = ctc_evidence(logits.numpy(), labels)
            reconstructed = "".join(tokens["collapsed_labels"]).replace("|", " ")
            if hypothesis != ev.normalize_text(reconstructed):
                raise ValueError("Forensic token collapse differs from frozen greedy decoder")
            counts = ev.alignment(reference["ref"], hypothesis)
            artifact = out / f"repeat_{number}.pt"
            with artifact.open("xb") as tensor_stream:
                torch.save(dict(enhanced=wave, emissions=logits,
                    lengths=lengths.cpu() if lengths is not None else None), tensor_stream)
            row = dict(repeat=number, hyp=hypothesis, counts=counts,
                enhanced_sha256=ev.tensor_hash(wave),
                logits_sha256=ev.state_hash({"emissions": logits}),
                waveform_shape=list(wave.shape), logits_shape=list(logits.shape),
                archive_hyp_equal=hypothesis == reference["hyp"],
                archive_enhanced_equal=ev.tensor_hash(wave) == reference["enhanced_sha256"],
                archive_counts_equal=all(counts[k] == int(reference[k]) for k in ev.COUNTS),
                archive_hyp_word_changes=sequence_changes(reference["hyp"].split(), hypothesis.split()),
                archive_frame_token_changes=None, ctc=tokens,
                seconds=time.monotonic()-then, artifact=str(artifact), artifact_sha256=ev.sha_file(artifact))
            if number == 1:
                reference_logits, reference_wave = logits.numpy().copy(), wave.numpy().copy()
            row["versus_repeat_1"] = dict(
                **compare_logits(reference_logits, logits.numpy(), labels),
                enhanced_exact_values_equal=bool(np.array_equal(reference_wave, wave.numpy())),
                max_abs_waveform_delta=float(np.max(np.abs(wave.numpy().astype(np.float64)-reference_wave))),
                hyp_word_changes=sequence_changes(rows[0]["hyp"].split(), hypothesis.split()) if rows else [])
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
            print(json.dumps({k: row[k] for k in ("repeat", "hyp", "archive_hyp_equal",
                                                  "archive_enhanced_equal", "seconds")}), flush=True)
    after = dict(frontend=ev.state_hash(frontend.model.state_dict()),
                 recognizer=ev.state_hash(recognizer.state_dict()))
    if before != after or ev.source_provenance(SimpleNamespace(frozen=frozen)) != source:
        raise ValueError("Model state or frozen source changed during diagnosis")
    for path, checksum in {**protected, **helper_hashes}.items():
        if ev.sha_file(path) != checksum:
            raise ValueError("Protected artifact changed during diagnosis: " + path)
    for path, checksum in files.values():
        if ev.sha_file(path) != checksum:
            raise ValueError("Input file changed during diagnosis: " + str(path))
    repeat_equal = dict(enhanced_sha256=len({r["enhanced_sha256"] for r in rows}) == 1,
                        logits_sha256=len({r["logits_sha256"] for r in rows}) == 1,
                        hypotheses=len({r["hyp"] for r in rows}) == 1,
                        frame_tokens=len({tuple(r["ctc"]["greedy_token_ids"]) for r in rows}) == 1)
    archive_equal = dict(hypotheses=all(r["archive_hyp_equal"] for r in rows),
                         enhanced_sha256=all(r["archive_enhanced_equal"] for r in rows),
                         error_counts=all(r["archive_counts_equal"] for r in rows))
    passed = all(repeat_equal.values()) and all(archive_equal.values())
    status = ("single_utterance_matches_archive" if passed else
              "same_host_repeat_difference" if not all(repeat_equal.values()) else
              "archived_mismatch_pending_root_cause")
    summary = dict(status=status, single_utterance_gate_passed=passed,
        full_seed_replication_gate_status="not_run", integrity_verified=True,
        repeats=REPEATS, repeat_equal=repeat_equal, archive_equal=archive_equal,
        archive_reference_hyp=reference["hyp"], observed_hypotheses=[r["hyp"] for r in rows],
        archive_logits_available=False, archive_frame_token_comparison="unavailable, not inferred from text",
        cause_established=False, source_state_unchanged=before == after,
        localization_hint=("Enhancement SHA matches; inspect recognizer/runtime differences"
            if archive_equal["enhanced_sha256"] and not archive_equal["hypotheses"] else
            "Enhancement SHA differs; inspect frontend/runtime before attributing decoder differences"
            if not archive_equal["enhanced_sha256"] else "No mismatch reproduced for this utterance"),
        runtime_seconds=time.monotonic()-started, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        rows_sha256=ev.sha_file(out / "repeats.jsonl"),
        warning="Stable current repeats that differ from archive do not pass archival reproducibility; no checks were relaxed")
    ev.json_new(out / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)
    return 0 if passed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "assets", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    args.root, args.assets, args.out = (path.resolve() for path in (args.root, args.assets, args.out))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (":4096:8", ":16:8"):
        raise ValueError("Unsupported CUBLAS determinism configuration")
    support = args.root / "scripts/generic_supplement_20261101"
    sys.path.insert(0, str(support))
    import generic_evaluate as ev

    if Path(ev.__file__).resolve() != (support / "generic_evaluate.py").resolve():
        raise RuntimeError("Refusing a foreign evaluator module")
    out = ev.claim_output(args.out)
    try:
        return diagnose(args, ev, out)
    except Exception as error:
        ev.json_new(out / "failure.json", dict(type=type(error).__name__, message=str(error),
            traceback=traceback.format_exc(), single_utterance_gate_passed=False,
            full_seed_replication_gate_status="not_run", gate_relaxation=False))
        raise


if __name__ == "__main__":
    sys.exit(main())
