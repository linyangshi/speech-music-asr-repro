"""Frozen matched Sym/Asym evaluation. Prepare official backend pins separately."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


VARIANTS = ("sym", "asym")
SNRS = ("-5", "0", "5", "10")
MANIFESTS = {
    "train": "ec7f9008c365bf20cfc3dd877eb739eb7f706c1b7232233a53ba7809d42a6721",
    "dev": "5cb8bef2811ed123deec1194170ba760e251ec91f7680afeb24957a5025621e7",
    "test": "dd6834a34b61b53dddeaaf9d25f391a46acc41e4e3218226e9e78ba1aeca9aac",
}
FRONTEND = "3e272d3a7302ef46ffb02366b6178db3edd94ca71bed0dd1d92db3dafd1f7521"
FRONTEND_STATE = "7486aff487f121908e820f00eebde81afdcc4133e992df5eeda6959929165ee5"
BASE_STATE = "b1b8aaa03d9d05e031a91702c6fa92323398dba3abf10953e83099c55c993e5d"
TEMPLATE = "0000e3999a35b5a0edad331d51bdfc68ede6bcddec2eef38c38260dc39110438"
SOURCE_BUNDLE = "d669cc02677bb7fd5f6f0d38bb9c2cea08cf884670e8aac278bd2833ea9a876b"
EVALUATOR = "477b86b88cd7083e728795fdb0cf63e4b57ad5e12af6f7a0f851e7962155871e"
ESTIMATOR = "3ea268f97fba9ef4c93002fae6c9b4209dfd700a62aacdcd034499ebf8ed0153"
ESTIMATOR_DATA = "4924a7e9875323412f81ffa357e6e8cf5ade01d9b693d6e898a90767c104083e"
OLD_RAW = Path("/home/linyangshi/speech_music_asr_repro/data/raw")
HELPERS = "runs/generic_condition_followup_20261107/repair/revision_source_r1"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for variant in VARIANTS:
        parser.add_argument("--" + variant, type=Path,
                            help="Final checkpoint; adjacent protocol.json is required")
        parser.add_argument("--" + variant + "-sha256",
                            help="Expected checkpoint hash from the training/transfer receipt")
    parser.add_argument("--seed", type=int, help="Shared estimator seed; frontend stays 3407")
    parser.add_argument("--raw", type=Path, help="Defaults to ROOT/data/raw")
    parser.add_argument("--pins", type=Path, help="Defaults to ROOT/assets/pins")
    parser.add_argument("--helpers", type=Path, help=f"Defaults to ROOT/{HELPERS}")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--backend", choices=("base", "large", "hubert"), default="base")
    parser.add_argument("--mode", choices=("mixed", "clean", "profile"), default="mixed")
    parser.add_argument("--smoke", action="store_true", help="Only 4 Dev rows per SNR; no Test access")
    parser.add_argument("--memory-fraction", type=float, default=1.0)
    runtime = parser.add_mutually_exclusive_group()
    runtime.add_argument("--test-normal-reference-only", action="store_true")
    runtime.add_argument("--test-runtime-normal", type=Path)
    parser.add_argument("--test-runtime-normal-sha256")
    args = parser.parse_args(argv)
    if not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must be in (0, 1]")
    if args.smoke and (args.split != "dev" or args.mode == "profile"):
        parser.error("--smoke is Dev evaluation only")
    if args.mode == "profile" and (args.split != "dev" or args.backend != "base"):
        parser.error("Profile does not use a split or alternate backend")
    if args.test_normal_reference_only or args.test_runtime_normal:
        if (args.split, args.backend, args.mode, args.smoke) != ("test", "base", "mixed", False):
            parser.error("Runtime Normal reference is only for full mixed Base Test")
    if args.test_runtime_normal and not re.fullmatch(r"[0-9a-f]{64}", args.test_runtime_normal_sha256 or ""):
        parser.error("Runtime Normal reference requires its summary SHA-256")
    if args.test_runtime_normal_sha256 and not args.test_runtime_normal:
        parser.error("Reference summary SHA-256 requires --test-runtime-normal")
    model_args = [args.seed, *(getattr(args, v + suffix) for v in VARIANTS for suffix in ("", "_sha256"))]
    if args.test_normal_reference_only:
        if any(value is not None for value in model_args):
            parser.error("Normal reference must not load any estimator")
    else:
        if args.seed is None:
            parser.error("--seed is required for estimator evaluation")
        for variant in VARIANTS:
            if not getattr(args, variant) or not re.fullmatch(r"[0-9a-f]{64}", getattr(args, variant + "_sha256") or ""):
                parser.error(f"--{variant} and its lowercase SHA-256 digest are required")
    return args


def check_fields(actual, expected, context):
    for key, value in expected.items():
        if key not in actual or actual[key] != value:
            raise ValueError(f"{context}: unexpected {key}")


def read_split(ev, run, split, source):
    manifest = run / "data/manifests" / (split + ".jsonl")
    if ev.sha_file(manifest) != MANIFESTS[split]:
        raise ValueError(f"Frozen {split} manifest identity mismatch")
    entries = ev.read_manifest(manifest, keep_snrs="all")
    expected_counts = (675, 676, 676, 676) if split == "dev" else (655,) * 4
    if (Counter(row[-1] for row in entries) != Counter(dict(zip(SNRS, expected_counts)))
            or any(row[1].get("clean") or not row[1].get("music_audio") for row in entries)):
        raise ValueError(f"Unexpected frozen {split} layout")
    folder = run / "evaluation" / f"new_seed3407_harmonic_fc_{split}"
    provenance_path, summary_path, items = (folder / name for name in
                                            ("provenance.json", "summary.json", "per_utterance.csv"))
    provenance = json.loads(provenance_path.read_text())
    summary = json.loads(summary_path.read_text())
    hashes = {str(p): ev.sha_file(p) for p in (manifest, provenance_path, summary_path, items)}
    check_fields(provenance, {
        "manifest_sha256": MANIFESTS[split], "backend": "base",
        **{key: source[key] for key in ("source_bundle_sha256", "evaluator_sha256", "frozen_sources")},
    }, "Archived Base runtime")
    check_fields(summary, {"smoke": False, "per_utterance_sha256": hashes[str(items)]}, "Archive")
    check_fields(provenance["frontend"], {"checkpoint_sha256": FRONTEND,
                                          "loaded_state_sha256": FRONTEND_STATE}, "Archive frontend")
    check_fields(provenance["recognizer"], {"loaded_state_sha256": BASE_STATE}, "Archive recognizer")
    with items.open(newline="", encoding="utf-8") as stream:
        refs = list(csv.DictReader(stream))
    if [row["id"] for row in refs] != [row[1]["id"] for row in entries]:
        raise ValueError("Archived utterance order/coverage mismatch")
    return entries, refs, hashes


def validate_protocol(saved, protocol, protocol_sha, variant, seed, source):
    shared = dict(architecture="full_v3", arm="harmonic_fc", variant=variant,
                  seed=seed, smoke=False, template_sha256=TEMPLATE)
    check_fields(saved, dict(**shared, step=20000, protocol_sha256=protocol_sha), "Estimator checkpoint")
    check_fields(protocol, dict(**shared, steps=20000, batch=12, seconds=3, precision="fp32",
        parameters=1213842, optimizer="AdamW", lr=3e-4, betas=[.9, .999], eps=1e-8,
        weight_decay=.01, snr=[-5, 0, 5, 10], active_threshold=.1, confidence_loss_weight=.1,
        underestimate_weight=1 if variant == "sym" else 2, bounded_output=True,
        requires_extra_frontend_pass=False, frontend_gradients=False, deterministic_algorithms=True,
        cudnn_benchmark=False, tf32=False,
        reference_checkpoint_sha256=FRONTEND, reference_state_sha256=FRONTEND_STATE), "Training protocol")
    check_fields(protocol["manifests"], {key: MANIFESTS[key] for key in ("train", "dev")},
                 "Estimator training manifests")
    check_fields(protocol["frozen_sources"],
                 {key: source[key] for key in ("source_bundle_sha256", "evaluator_sha256", "frozen_sources")},
                 "Estimator training runtime")
    if sorted(protocol["sources"].values()) != sorted((ESTIMATOR, ESTIMATOR_DATA, EVALUATOR)):
        raise ValueError("Unexpected estimator training implementation")
    for key in ("data_gate_sha256", "reference_inventory_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", protocol.get(key, "")):
            raise ValueError(f"Training protocol lacks {key}")


def validate_match(protocols):
    # Host paths may differ after transfer; data and code identities may not.
    ignored = {"variant", "underestimate_weight", "hostname", "reference_checkpoint"}
    def comparable(protocol):
        return {**{key: value for key, value in protocol.items()
                   if key not in ignored | {"sources", "frozen_sources"}},
                "sources": sorted(protocol["sources"].values())}
    if comparable(protocols["sym"]) != comparable(protocols["asym"]):
        raise ValueError("Sym/Asym training protocols are not matched")


def load_predictor(ev, torch, estimator, mask, path, expected_sha, variant, seed, source):
    if ev.sha_file(path) != expected_sha:
        raise ValueError(f"{variant}: checkpoint file checksum mismatch")
    protocol_path = path.parent / "protocol.json"
    protocol_sha = ev.sha_file(protocol_path)
    protocol = json.loads(protocol_path.read_text())
    saved = torch.load(path, map_location="cpu", weights_only=True)
    validate_protocol(saved, protocol, protocol_sha, variant, seed, source)
    predictor = estimator(variant, mask)
    predictor.load_state_dict(saved["model"], strict=True)
    torch.testing.assert_close(predictor.template_mask, mask, atol=0, rtol=0)
    if (saved["sha256"] != ev.state_hash(predictor.state_dict())
            or not all(bool(torch.isfinite(value).all()) for value in predictor.state_dict().values())):
        raise ValueError(f"{variant}: invalid estimator state")
    details = dict(checkpoint=str(path.resolve()), checkpoint_sha256=expected_sha,
                   protocol=str(protocol_path.resolve()), protocol_sha256=protocol_sha,
                   state_sha256=saved["sha256"], parameters=sum(p.numel() for p in predictor.parameters()))
    if details["parameters"] != protocol["parameters"]:
        raise ValueError(f"{variant}: loaded parameter count differs from protocol")
    return predictor.eval().requires_grad_(False), protocol, details


def enhance(torch, frontend, feature_pair, predictor, wave):
    model, base = frontend.model, frontend.base
    spec = base.legacy.complex_stft(wave, frontend.n_fft, frontend.hop)
    magnitude = spec.square().sum(-1).clamp_min(1e-16)[None].sqrt()
    energy = model.harmonic_features(magnitude)[0]
    output, confidence = predictor(magnitude, energy)
    if not bool(torch.isfinite(output).all() & torch.isfinite(confidence).all()):
        raise ValueError("Nonfinite estimator output")
    with patch.object(model, "harmonic_features", return_value=feature_pair(torch, output, model.pitch_mask)):
        return frontend(wave)


def check_normal(ev, dest, split, ref, actual, wave_sha):
    if actual != ref["hyp"]:
        ev.json_new(dest / "failure.json", dict(kind="normal_parity", split=split, id=ref["id"],
            expected=ref["hyp"], actual=actual, expected_wave_sha256=ref["enhanced_sha256"],
            actual_wave_sha256=wave_sha))
        raise ValueError("Archived Base Normal transcript differs; parity not relaxed")


RUNTIME_KEYS = (
    "hostname", "gpu", "visible_device", "torch", "torchaudio", "python", "cuda", "cudnn",
    "deterministic_algorithms", "tf32", "memory_fraction", "frontend", "recognizer",
    "source", "code_sha256", "manifest_sha256",
)


def load_runtime_reference(ev, directory, expected_sha, protocol, refs):
    paths = {name: directory / name for name in ("summary.json", "protocol.json", "test_items.jsonl")}
    hashes = {str(path): ev.sha_file(path) for path in paths.values()}
    if hashes[str(paths["summary.json"])] != expected_sha:
        raise ValueError("Runtime Normal summary identity mismatch")
    summary = json.loads(paths["summary.json"].read_text())
    check_fields(summary, dict(split="test", backend="base", mode="mixed", smoke=False,
        estimator_seed=None, all_identity_checks_passed=True, normal_policy="runtime_reference_only",
        items=len(refs), items_file="test_items.jsonl", items_sha256=hashes[str(paths["test_items.jsonl"])],
        protocol_sha256=hashes[str(paths["protocol.json"])]), "Runtime Normal summary")
    saved = json.loads(paths["protocol.json"].read_text())
    check_fields(saved, {"normal_policy": "runtime_reference_only", "estimators": {},
                         **{key: protocol[key] for key in RUNTIME_KEYS}}, "Runtime Normal protocol")
    rows = [json.loads(line) for line in paths["test_items.jsonl"].read_text().splitlines()]
    if len({row["id"] for row in rows}) != len(rows) or len(rows) != len(refs):
        raise ValueError("Runtime Normal coverage mismatch")
    for row, ref in zip(rows, refs, strict=True):
        check_fields(row, {k: ref[k] for k in ("id", "ref", "speech_sha256", "mixture_sha256")},
                     "Runtime Normal input")
        if set(row) & set(VARIANTS):
            raise ValueError("Runtime Normal reference contains candidate output")
    return rows, hashes


def audit_test_normal(ev, dest, ref, row, local_ref):
    current_hyp, current_sha = row["normal"]["hyp"], row["normal_output_sha256"]
    if local_ref is not None:
        same_wave = current_sha == local_ref["normal_output_sha256"]
        same_decode = row["normal"] == local_ref["normal"]
        if not same_wave or not same_decode:
            ev.json_new(dest / "failure.json", dict(kind="runtime_normal_parity", id=ref["id"],
                waveform_exact=same_wave, normal_decode_exact=same_decode))
            raise ValueError("Same-runtime Normal waveform or decode mismatch")
    audit = dict(transcript_exact=current_hyp == ref["hyp"],
                 waveform_exact=current_sha == ref["enhanced_sha256"])
    if not audit["transcript_exact"]:
        audit["archived_hyp"] = ref["hyp"]
    row["archived_normal_audit"] = audit


def load_backend(ev, kind, pins, torch, torchaudio):
    _, _, name = ev.artifact_spec(kind, torchaudio)
    if not (pins / (name + ".pin.json")).is_file():
        raise ValueError(f"Missing {kind} pin receipt; prepare official weights separately")
    return ev.load_official(kind, pins, torch, torchaudio)


def evaluate(ev, torch, study, follow, frontend, recognizer, labels, feature_pair, predictors,
             entries, refs, files, dest, label, backend, *, clean=False,
             audit_archive=False, runtime_normal=None):
    start = time.monotonic()
    rows = []
    base = frontend.base
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), (dest / f"{label}_items.jsonl").open("x", encoding="utf-8") as stream:
        for entry, ref in zip(entries, refs, strict=True):
            pair = study.source_pair(base, entry, files)
            speech_sha, mix_sha = ev.tensor_hash(pair.speech), ev.tensor_hash(pair.mixture)
            if (speech_sha, mix_sha) != (ref["speech_sha256"], ref["mixture_sha256"]):
                raise ValueError("Frozen input waveform differs: " + ref["id"])
            speech = pair.speech.cuda()
            wave = speech if clean else pair.mixture.cuda()
            normal = frontend(wave)
            normal_sha = ev.tensor_hash(normal)
            snr = "clean" if clean else entry[-1]
            simix = None if clean else float(base.legacy.si_snr(wave[None], speech[None])[0])
            def decode(estimated):
                # Clean input has no well-conditioned identity-reference SI-SNR improvement.
                if clean:
                    if estimated.shape != speech.shape or not bool(torch.isfinite(estimated).all()):
                        raise ValueError("Invalid clean-input output")
                    emission, _ = recognizer(estimated[None])
                    hyp = ev.normalize_text(base.legacy.greedy_decode(emission[0].cpu(), labels))
                    result = dict(snr_db=snr, hyp=hyp, **ev.alignment(ref["ref"], hyp),
                                  si_snr_improvement=None)
                else:
                    result = follow.decode(torch, ev, base, recognizer, labels, estimated, speech,
                                           simix, ref["ref"], snr)
                result["wer_pct"] = 100 * result["errors"] / result["words"]
                return result
            row = dict(id=ref["id"], manifest_index=entry[0], snr_db=snr, manifest_snr_db=entry[-1],
                       ref=ref["ref"], music=entry[1]["music_audio"], speech_sha256=speech_sha,
                       mixture_sha256=mix_sha, normal_output_sha256=normal_sha, normal=decode(normal))
            if backend == "base" and not clean:
                if audit_archive:
                    local_ref = None if runtime_normal is None else runtime_normal[len(rows)]
                    audit_test_normal(ev, dest, ref, row, local_ref)
                else:
                    check_normal(ev, dest, label, ref, row["normal"]["hyp"], normal_sha)
            if clean:
                row["direct"] = decode(speech)
            for variant, predictor in predictors.items():
                enhanced = enhance(torch, frontend, feature_pair, predictor, wave)
                row[variant] = dict(**decode(enhanced), output_sha256=ev.tensor_hash(enhanced))
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(entries):
                stream.flush()
                print(json.dumps(dict(split=label, items=len(rows), total=len(entries),
                                      elapsed_seconds=time.monotonic() - start)), flush=True)
    return rows


def summarize(ev, diag, rows, clean):
    groups = {}
    modes = ("direct", "normal", *VARIANTS) if clean else ("normal", *VARIANTS)
    for snr in ("all",) if clean else ("all", *SNRS):
        selected = [r for r in rows if snr == "all" or r["snr_db"] == snr]
        metrics = {m: ev.aggregate([r[m] for r in selected])["overall"] for m in modes}
        effects = {}
        comparisons = [("normal", v) for v in VARIANTS] + [("sym", "asym")]
        if clean:
            comparisons.extend(("direct", v) for v in ("normal", *VARIANTS))
        for before, after in comparisons:
            a, b = metrics[before], metrics[after]
            effects[f"{after}_minus_{before}"] = dict(
                wer_delta_pp=b["wer_pct"] - a["wer_pct"],
                relative_wer_reduction=(a["errors"] - b["errors"]) / a["errors"] if a["errors"] else None,
                **{f"{key}_delta": b[key] - a[key] for key in ("substitutions", "deletions", "insertions")},
                si_snri_delta_db=None if clean else b["si_snri"] - a["si_snri"],
                wer_delta_ci95_music_cluster=None if clean else diag.track_interval(selected, before, after))
        groups[snr] = dict(metrics=metrics, effects=effects)
    return groups


def main(argv=None):
    args = parse_args(argv)
    root = args.root.resolve()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    supplemental = root / "scripts/generic_supplement_20261101"
    helpers = (args.helpers or root / HELPERS).resolve()
    sys.path[:0] = [str(supplemental), str(helpers)]
    import generic_evaluate as ev
    import generic_condition_followup as follow
    import generic_condition_study as study
    import generic_diagnostics as diag
    import generic_condition_estimator_v3 as estimator
    from generic_condition_repair import feature_pair
    import torch
    import torchaudio

    frozen = root / "scripts/generic_frozen_20261027"
    source = ev.source_provenance(SimpleNamespace(frozen=frozen))
    check_fields(source, dict(source_bundle_sha256=SOURCE_BUNDLE, evaluator_sha256=EVALUATOR), "Frozen sources")
    if ev.sha_file(estimator.__file__) != ESTIMATOR:
        raise ValueError("Unexpected full_v3 inference implementation")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU fallback")
    torch.set_num_threads(4)
    torch.manual_seed(3407)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "unspecified")
    with (args.out.parent / f"generic_gpu_{device.replace(',', '_')}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest = ev.claim_output(args.out)
        run = root / "runs/generic_supplement_20261101"
        base = ev.runtime(frozen)
        frontend_path = run / "training/seed3407_stage3_harmonic_fc/checkpoint_step3000.pt"
        if ev.sha_file(frontend_path) != FRONTEND:
            raise ValueError("Frozen frontend checkpoint mismatch")
        frontend = ev.Frontend(SimpleNamespace(front_end="checkpoint", checkpoint=frontend_path), base, torch, None, None)
        mask = frontend.model.pitch_mask.cpu()
        if frontend.details["loaded_state_sha256"] != FRONTEND_STATE or ev.tensor_hash(mask) != TEMPLATE:
            raise ValueError("Frozen frontend state/template mismatch")
        predictors, protocols, details = {}, {}, {}
        for variant in (() if args.test_normal_reference_only else VARIANTS):
            predictors[variant], protocols[variant], details[variant] = load_predictor(
                ev, torch, estimator.FullEstimator, mask, getattr(args, variant),
                getattr(args, variant + "_sha256"), variant, args.seed, source)
        if protocols:
            validate_match(protocols)
        hashes = {str(frontend_path): FRONTEND}
        for detail in details.values():
            hashes.update({detail["checkpoint"]: detail["checkpoint_sha256"],
                           detail["protocol"]: detail["protocol_sha256"]})
        code = {str(Path(path).resolve()): ev.sha_file(path) for path in (
            __file__, follow.__file__, study.__file__, diag.__file__,
            estimator.__file__, sys.modules[feature_pair.__module__].__file__)}
        normal_policy = ("runtime_reference_only" if args.test_normal_reference_only else
                         "runtime_reference_exact" if args.test_runtime_normal else "original")
        protocol = dict(version="generic_complete_runtime_20261112", created_utc=datetime.now(timezone.utc).isoformat(),
            split=None if args.mode == "profile" else args.split, backend=None if args.mode == "profile" else args.backend,
            mode=args.mode, smoke=args.smoke, inference_only=True, test_selection=False,
            estimator_seed=args.seed, frontend_seed=3407, frontend=frontend.details, source=source, code_sha256=code,
            estimators=details, complete_frontend_parameters={k: frontend.parameters + v["parameters"]
                                                              for k, v in details.items()},
            torch=str(torch.__version__), torchaudio=str(torchaudio.__version__), python=sys.version,
            cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), normal_policy=normal_policy,
            hostname=platform.node(), gpu=torch.cuda.get_device_name(0), visible_device=device,
            memory_fraction=args.memory_fraction, deterministic_algorithms=True, tf32=False,
            test_used=args.split == "test", oracle=False,
            bootstrap=dict(unit="music_file", draws=4000, seed=3407, scope="fixed models, not seed variance"))
        started = time.monotonic()
        if args.mode == "profile":
            ev.json_new(dest / "protocol.json", protocol)
            profiles = {"normal": ev.profile_frontend(frontend, torch)}
            for name, predictor in predictors.items():
                predictor.cuda()
                def complete_frontend(wave, predictor=predictor):
                    return enhance(torch, frontend, feature_pair, predictor, wave)
                complete_frontend.parameters = protocol["complete_frontend_parameters"][name]
                profiles[name] = ev.profile_frontend(complete_frontend, torch)
                predictor.cpu()
                torch.cuda.empty_cache()
            result = dict(profiles=profiles, standalone_gpu_required=True)
        else:
            raw, pins = args.raw or root / "data/raw", args.pins or root / "assets/pins"
            verification_path = run / "data/verification.json"
            if json.loads(verification_path.read_text())["passed"] is not True:
                raise ValueError("Archived music split verification failed")
            hashes[str(verification_path)] = ev.sha_file(verification_path)
            train_manifest = run / "data/manifests/train.jsonl"
            if ev.sha_file(train_manifest) != MANIFESTS["train"]:
                raise ValueError("Frozen training manifest mismatch")
            hashes[str(train_manifest)] = MANIFESTS["train"]
            dev, dev_refs, dev_hashes = read_split(ev, run, "dev", source)
            entries, refs, split_hashes = (dev, dev_refs, dev_hashes) if args.split == "dev" else read_split(
                ev, run, "test", source)
            hashes.update(dev_hashes)
            hashes.update(split_hashes)
            train_tracks = {row[1]["music_audio"] for row in ev.read_manifest(train_manifest, keep_snrs="all")}
            dev_tracks = {row[1]["music_audio"] for row in dev}
            selected_tracks = {row[1]["music_audio"] for row in entries}
            if train_tracks & (dev_tracks | selected_tracks) or (args.split == "test" and dev_tracks & selected_tracks):
                raise ValueError("Music paths overlap across splits")
            gate_indices = {i for snr in SNRS for i in [j for j, row in enumerate(dev) if row[-1] == snr][:4]}
            gate_entries, gate_refs = ([row for i, row in enumerate(seq) if i in gate_indices]
                                       for seq in (dev, dev_refs))
            if args.smoke:
                entries, refs = gate_entries, gate_refs
            gate_files = diag.verify_files(ev, gate_entries, gate_refs, OLD_RAW, raw)
            files = diag.verify_files(ev, entries, refs, OLD_RAW, raw)
            ev.json_new(dest / "input_files.json", {key: {"path": str(value[0]), "sha256": value[1]}
                                                   for key, value in (gate_files | files).items()})
            recognizer, bundle, pin = load_backend(ev, "base", pins, torch, torchaudio)
            check_fields(pin, {"loaded_state_sha256": BASE_STATE}, "Frozen Base recognizer")
            recognizer.cuda()
            gate = evaluate(ev, torch, study, follow, frontend, recognizer, bundle.get_labels(), feature_pair, {},
                            gate_entries, gate_refs, gate_files, dest, "dev_parity", "base")
            ev.json_new(dest / "dev_parity_gate.json", dict(passed=True, items=len(gate),
                exact_input_hashes=True, exact_normal_transcripts=True,
                items_sha256=ev.sha_file(dest / "dev_parity_items.jsonl"), recognizer=pin))
            if args.backend != "base":
                del recognizer
                torch.cuda.empty_cache()
                recognizer, bundle, pin = load_backend(ev, args.backend, pins, torch, torchaudio)
                recognizer.cuda()
            for predictor in predictors.values():
                predictor.cuda()
            clean = args.mode == "clean"
            label = args.split + ("_clean" if clean else "")
            audit_archive = normal_policy != "original"
            protocol.update(recognizer=pin, manifest_sha256=MANIFESTS[args.split],
                parity=dict(base_dev_gate=True, raw_file_and_mixed_tensor_sha256=True,
                            archived_normal_transcript_for_target=args.backend == "base" and not clean and not audit_archive,
                            archived_normal_difference_audit=audit_archive,
                            same_runtime_normal_exact=args.test_runtime_normal is not None),
                clean_input_from_matched_speech_stem=clean)
            runtime_normal = None
            if args.test_runtime_normal:
                runtime_normal, reference_hashes = load_runtime_reference(
                    ev, args.test_runtime_normal, args.test_runtime_normal_sha256, protocol, refs)
                hashes.update(reference_hashes)
                protocol["runtime_normal_reference_sha256"] = args.test_runtime_normal_sha256
            ev.json_new(dest / "protocol.json", protocol)
            rows = evaluate(ev, torch, study, follow, frontend, recognizer, bundle.get_labels(), feature_pair,
                            predictors, entries, refs, files, dest, label, args.backend, clean=clean,
                            audit_archive=audit_archive, runtime_normal=runtime_normal)
            if args.test_normal_reference_only:
                groups = {snr: {"metrics": {"normal": ev.aggregate(
                    [row["normal"] for row in rows if snr == "all" or row["snr_db"] == snr])["overall"]}}
                          for snr in ("all", *SNRS)}
            else:
                groups = summarize(ev, diag, rows, clean)
            result = dict(groups=groups, items=len(rows),
                          items_file=f"{label}_items.jsonl", items_sha256=ev.sha_file(dest / f"{label}_items.jsonl"),
                          peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                          peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                memory_scope="Normal and ASR" if args.test_normal_reference_only else
                    "paired evaluation with both estimators and ASR loaded; not standalone")
            if audit_archive:
                result["archived_normal_audit"] = {
                    "transcript_mismatches": sum(not r["archived_normal_audit"]["transcript_exact"] for r in rows),
                    "waveform_mismatches": sum(not r["archived_normal_audit"]["waveform_exact"] for r in rows),
                }
        for path, expected in (hashes | code).items():
            if ev.sha_file(path) != expected:
                raise ValueError("Artifact changed during evaluation: " + path)
        ev.json_new(dest / "summary.json", dict(**result, mode=args.mode, split=protocol["split"],
            backend=protocol["backend"], smoke=args.smoke, estimator_seed=args.seed,
            normal_policy=normal_policy,
            protocol_sha256=ev.sha_file(dest / "protocol.json"), all_identity_checks_passed=True,
            elapsed_seconds=time.monotonic() - started))


if __name__ == "__main__":
    main()
