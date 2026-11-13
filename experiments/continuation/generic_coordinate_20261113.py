"""Seed-3407 matched Asym coordinate controls. Dev only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

ARMS = {
    "ordinary_fc": ("phase_aligned_ordinary_mid",
                    "996954ae7c24a799b55e1fe5eca75ed302f899692ceb5842b7bd926c946f010c",
                    "4e17340af8720e7098c579a9486cee2115ba0502006f21b1be22449a44537de4"),
    "shuffled_fc": ("phase_fixed_shuffled",
                    "9515a1ee581a9b5187b165c5c0bf537ddf394c40179d6e8bd14646199681fa73",
                    "0ca6126248d9abadfe47d2a38ae6a62d407bdf1f81339dd1f6f70afe044c321c"),
}
RECIPE_SHA = "fa335dd9114ff6f8ffc506eb90203e8b77cae65c941f4e48464506fdf5c457a6"
CACHE_SHA = "0723eac2214e34f3fc08e501bf29a4b135a79f2a964344836dd1d0455466a709"
SEEK_SHA = "bc4d44f5d38d3d89e19d1bb273421999973adb1f8f3e75510fe6ed5912095e2b"
EVAL_SHA = "9d14a93aebaa0ff4882ee379783bdf5c4a2e1ed325473091a450e9aded34bbde"
HELPERS = {
    "generic_condition_followup": "fb89fa0cf1d43177926ca1203a5d86a85dbc15dedfb84925d6ddf95a316afa13",
    "generic_condition_repair": "e87d09edd4d028c2b121d526b3c8dc6174e8f72fac67bbffdb6e84f0736e969e",
    "generic_condition_study": "b6f7447da072083274893fa79de30101b26dc78c603e6e61b049a034edbd610b",
    "generic_diagnostics": "c59281119929ae792659e5b5e1827df4b616908181c75961ca64017abd26fa29",
}
SEED = 3407


def read(path):
    return json.loads(path.read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def frontend_identity(ev, torch, base, run, arm, estimator):
    arch, file_sha, state_sha = ARMS[arm]
    path = run / "training" / f"seed3407_stage3_{arm}" / "checkpoint_step3000.pt"
    require(ev.sha_file(path) == file_sha, f"{arm}: frontend file hash")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved["args"]
    require((cfg["seed"], cfg["arch"], cfg["sample_rate"], cfg["n_fft"], cfg["hop_length"],
             cfg["channels"], cfg["blocks"], cfg["steps"], cfg["feature_weight"]) ==
            (SEED, arch, 16000, 1024, 256, 32, 6, 3000, .02), f"{arm}: frontend recipe")
    model = base.factory(arch, cfg["channels"], cfg["blocks"], sample_rate=16000, n_fft=1024)
    model.load_state_dict(saved["model"], strict=True)
    require(ev.state_hash(model.state_dict()) == state_sha, f"{arm}: frontend state hash")
    mask = model.pitch_mask.detach().clone()
    estimator.FullEstimator.validate_mask(mask)
    require(sum(p.numel() for p in model.parameters()) == 118146, f"{arm}: frontend size")
    torch.manual_seed(SEED)
    probe = estimator.FullEstimator("asym", mask)
    require(sum(p.numel() for p in probe.parameters()) == 1213842, f"{arm}: estimator size")
    return dict(arch=arch, checkpoint_sha256=file_sha, state_sha256=state_sha,
                template_sha256=ev.tensor_hash(mask),
                initial_parameters_sha256=ev.state_hash(dict(probe.named_parameters()))), model, mask


def check_train_receipt(ev, dest, recipe, identity, arm, steps):
    protocol = read(dest / "protocol.json")
    summary = read(dest / "training_summary.json")
    first = read(dest / "first_update.json")
    require(first["initial"] == identity["initial_parameters_sha256"] and
            first["updated"] != first["initial"] and first["finite_loss"] and
            first["repeat_forward_exact"] and first["mask_gradient_nonzero"], "First update gate")
    varying = dict(arm=arm, reference_checkpoint_sha256=identity["checkpoint_sha256"],
                   reference_state_sha256=identity["state_sha256"],
                   template_sha256=identity["template_sha256"], steps=steps, smoke=steps != 20000,
                   data_gate_sha256=CACHE_SHA)
    runtime = {"hostname", "gpu", "torch_version", "reference_checkpoint", "template_empty_rows"}
    for key, original in recipe.items():
        if key not in runtime:
            require(protocol[key] == varying.get(key, original), f"Unmatched training field: {key}")
    digest = ev.sha_file(dest / "protocol.json")
    final = dest / f"checkpoint_step{steps}.pt"
    require(summary["steps"] == steps and summary["seed"] == SEED and
            summary["protocol_sha256"] == digest and summary["final_checkpoint"] == str(final) and
            summary["final_checkpoint_sha256"] == ev.sha_file(final), "Invalid training summary")
    return summary, digest, final


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("preflight", "smoke", "train", "dev"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--training", type=Path)
    args = ap.parse_args()
    require((args.arm is None) == (args.mode == "preflight"), "Specify one arm except for preflight")
    require((args.training is not None) == (args.mode == "dev"), "Only Dev accepts a training receipt")
    root, work = args.root, args.work
    run = root / "runs/generic_supplement_20261101"
    data = run / "data"
    frozen = root / "scripts/generic_frozen_20261027"
    repair = root / "runs/generic_condition_followup_20261107/repair"
    cache = work / "train_cache"
    sys.path[:0] = [str(root / "scripts/generic_supplement_20261101"),
                    str(repair / "revision_source_r1"), str(work / "helpers"), str(work)]
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import generic_evaluate as ev
    import torch
    import soundfile
    import generic_condition_estimator_v3 as estimator

    runtime_eval = work / "generic_evaluate_runtime_test.py"
    require(ev.sha_file(runtime_eval) == EVAL_SHA, "Unpinned evaluation primitives")
    import generic_evaluate_runtime_test as evaluation
    recipe_path = repair / "revision_v3_asym_20k/protocol.json"
    require(ev.sha_file(recipe_path) == RECIPE_SHA, "Historical seed-3407 Asym recipe changed")
    recipe = read(recipe_path)
    require(ev.source_provenance(SimpleNamespace(frozen=frozen)) == recipe["frozen_sources"],
            "Frozen source identity changed")
    for name, digest in recipe["sources"].items():
        require(ev.sha_file(name) == digest, "Historical training source changed: " + name)
    for name, digest in HELPERS.items():
        require(ev.sha_file(work / "helpers" / (name + ".py")) == digest, "Changed helper: " + name)
    require(Path(estimator.__file__).resolve() == repair / "revision_source_r1/generic_condition_estimator_v3.py",
            "Incorrect imported estimator")
    require(ev.sha_file(cache / "data_gate.json") == CACHE_SHA, "Unexpected rental data gate")
    gate = read(cache / "data_gate.json")
    require(gate["manifests"] == recipe["manifests"] and gate["train_tracks"] == 462 and
            gate["train_rows"] == 28539 and gate["dev_rows"] == 2703 and
            gate["reference_inventory_sha256"] == recipe["reference_inventory_sha256"], "Cache inventory")
    require(ev.sha_file(work / "seek_validation_20261111.json") == SEEK_SHA, "FLAC recovery receipt")
    if args.mode in ("smoke", "train"):
        require((soundfile.__version__, soundfile.__libsndfile_version__) == ("0.13.1", "1.2.2"),
                "Training requires the verified FLAC seek decoder")
    else:
        require((soundfile.__version__, soundfile.__libsndfile_version__) == ("0.12.1", "1.2.0"),
                "Dev requires the original evaluation decoder")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    base = ev.runtime(frozen)
    identities = {}
    for arm in ARMS if args.arm is None else (args.arm,):
        identities[arm], model, mask = frontend_identity(ev, torch, base, run, arm, estimator)

    if args.mode in ("smoke", "train"):
        require(torch.cuda.is_available(), "CUDA required; no CPU fallback")
        args.steps = 1 if args.mode == "smoke" else 20000
        args.smoke = args.mode == "smoke"
        args.variant, args.seed = "asym", SEED
        dest = ev.claim_output(args.out)
        ev.json_new(dest / "coordinate.json", dict(**identities[args.arm], arm=args.arm,
            wrapper_sha256=ev.sha_file(__file__), recipe_sha256=RECIPE_SHA,
            seek_validation_sha256=SEEK_SHA, test_used=False))
        # The frozen loop uses ARM only to select the reference bank and label artifacts.
        estimator.ARM = args.arm
        estimator.train(ev, base, data, cache, dest, args)
        check_train_receipt(ev, dest, recipe, identities[args.arm], args.arm, args.steps)
        return

    import torchaudio
    import generic_condition_followup as follow
    import generic_condition_repair as repair_tools
    import generic_condition_study as study
    import generic_diagnostics as diag

    require(all(ev.sha_file(data / "manifests" / (split + ".jsonl")) == digest
                for split, digest in recipe["manifests"].items()), "Manifest mismatch")
    entries, refs, hashes = evaluation.read_split(ev, run, "dev", recipe["frozen_sources"])
    require(Counter(row[-1] for row in entries) == {"-5": 675, "0": 676, "5": 676, "10": 676},
            "Development coverage")
    require(not (set(gate["train_music"]) & {row[1]["music_audio"] for row in entries}),
            "Train/Dev music overlap")
    raw = root / "data/raw"
    files = diag.verify_files(ev, entries, refs, evaluation.OLD_RAW, raw)
    recognizer, bundle, pin = evaluation.load_backend(ev, "base", work / "assets/pins", torch, torchaudio)
    require(pin["loaded_state_sha256"] == evaluation.BASE_STATE, "Wav2Vec2 Base state hash")
    if args.mode == "preflight":
        verified_gate, _ = estimator.verify_cache(ev, data, cache)
        require(verified_gate == gate, "Unexpected cache validation")
        first_batch = {v["initial_parameters_sha256"] for v in identities.values()}
        banks = {v["template_sha256"] for v in identities.values()}
        require(len(first_batch) == 1 and len(banks) == 2 and evaluation.TEMPLATE not in banks,
                "Controls must share initial weights and use distinct nonharmonic banks")
        magnitude = torch.rand((2, 513, 7), generator=torch.Generator().manual_seed(SEED))
        for arm in ARMS:
            identity, model, mask = frontend_identity(ev, torch, base, run, arm, estimator)
            require(identity == identities[arm], "Frontend reconstruction is not repeatable")
            energy, spatial = model.harmonic_features(magnitude)
            projected = estimator.estimate.log_template(magnitude.square(), mask)
            torch.testing.assert_close(projected, energy, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(repair_tools.feature_pair(torch, projected, mask)[1],
                                       spatial, atol=1e-6, rtol=1e-6)
        ev.json_new(args.out, dict(passed=True, hostname=socket.gethostname(), arms=identities,
            recipe_sha256=RECIPE_SHA, data_gate_sha256=CACHE_SHA, train_rows=gate["train_rows"],
            cached_train_tracks=gate["train_tracks"], dev_rows=len(entries), dev_files=len(files),
            recognizer=pin, references=hashes, template_projection_matches=True, test_used=False,
            wrapper_sha256=ev.sha_file(__file__)))
        return

    require(torch.cuda.is_available(), "CUDA required; no CPU fallback")
    torch.backends.cudnn.deterministic = True
    identity = identities[args.arm]
    summary, protocol_sha, final = check_train_receipt(ev, args.training, recipe, identity, args.arm, 20000)
    saved = torch.load(final, map_location="cpu", weights_only=True)
    evaluation.check_fields(saved, dict(arm=args.arm, variant="asym", architecture="full_v3",
        seed=SEED, step=20000, smoke=False, protocol_sha256=protocol_sha,
        template_sha256=identity["template_sha256"]), "Estimator checkpoint")
    predictor = estimator.FullEstimator("asym", mask)
    predictor.load_state_dict(saved["model"], strict=True)
    torch.testing.assert_close(predictor.template_mask, mask, rtol=0, atol=0)
    require(ev.state_hash(predictor.state_dict()) == saved["sha256"] == summary["final_state_sha256"]
            and all(bool(x.isfinite().all()) for x in predictor.state_dict().values()), "Invalid estimator state")
    reference = run / "training" / f"seed3407_stage3_{args.arm}" / "checkpoint_step3000.pt"
    frontend = ev.Frontend(SimpleNamespace(front_end="checkpoint", checkpoint=reference), base, torch, None, None)
    torch.testing.assert_close(frontend.model.pitch_mask.cpu(), mask, rtol=0, atol=0)
    dest = ev.claim_output(args.out)
    ev.json_new(dest / "protocol.json", dict(arm=args.arm, split="dev", estimator_seed=SEED,
        frontend_seed=SEED, test_used=False, checkpoint_selection=False, frontend=identity, recognizer=pin,
        estimator_checkpoint_sha256=summary["final_checkpoint_sha256"], training_protocol_sha256=protocol_sha,
        wrapper_sha256=ev.sha_file(__file__), evaluation_primitives_sha256=EVAL_SHA, references=hashes,
        parity="Exact archived input files/waveforms/refs; Normal recomputed for this arm, not archived harmonic Normal.",
        gpu=torch.cuda.get_device_name(0), torch_version=str(torch.__version__), cuda=torch.version.cuda))
    rows = evaluation.evaluate(ev, torch, study, follow, frontend, recognizer.cuda(), bundle.get_labels(),
        repair_tools.feature_pair, {"asym": predictor.cuda().eval().requires_grad_(False)},
        entries, refs, files, dest, "dev", "coordinate_base")
    groups = {}
    for snr in ("all", "-5", "0", "5", "10"):
        group = [r for r in rows if snr == "all" or r["snr_db"] == snr]
        normal, asym = (ev.aggregate([r[k] for r in group])["overall"] for k in ("normal", "asym"))
        groups[snr] = dict(normal=normal, asym=asym, delta_pp=asym["wer_pct"] - normal["wer_pct"],
                           ci95_music_cluster_pp=diag.track_interval(group, "normal", "asym"))
    ev.json_new(dest / "summary.json", dict(arm=args.arm, split="dev", test_used=False,
        items=len(rows), groups=groups, items_sha256=ev.sha_file(dest / "dev_items.jsonl"),
        protocol_sha256=ev.sha_file(dest / "protocol.json")))


if __name__ == "__main__":
    main()
