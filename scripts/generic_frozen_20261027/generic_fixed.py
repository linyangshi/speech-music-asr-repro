"""One matched control, then a locked three-model Test evaluation; no search."""
import fcntl
import json
import math
from pathlib import Path
import socket
import subprocess
import sys

import generic_aligned as common
import generic_queue as queue
from generic_fixed_metrics import audit, expected_items
from generic_pair_metrics import compare
from generic_fixed_records import publish_records

ROOT = queue.ROOT
SOURCE = Path(__file__).resolve().parent
QUEUE = ROOT / "runs/generic_fixed_20261025"
PREVIOUS = ROOT / "runs/generic_coincidence_20261025"
OUT = QUEUE / "generic_shuffled_s3407"
INITIAL = "c15d1e074ce6f572359b81afcbcc47544cb2cb2d368c848f9039fdf9632bf6a0"
MODELS = {
    "harmonic": {"checkpoint": "runs/generic_aligned_20261024/generic_harmonic_mid_s3407/model.pt",
                 "sha256": "bf4cc06dd93018f6a958b076c764454d5f6f35473bd53ff4fe312f96a2f182bf"},
    "ordinary": {"checkpoint": "runs/generic_aligned_20261024/generic_ordinary_mid_s3407/model.pt",
                 "sha256": "6aea32167498c5ac40c210351bcbf60022f4f7ec64730bcc77c62ac5f06f7572"},
}
MANIFEST_SHA = {"dev": "53d3f2a36eb49f13e2f9fdd88b29d5dc4cfad3b32b7e25057da8ee6ccc3ce1aa",
                "test": "c6704a7b4eb707e4c18bca1ff00746a3e50e509322066fa4ddb5f7201be74e16"}
PROTOCOL = {**common.PROTOCOL, "variants": {"shuffled": "phase_fixed_shuffled"},
            "fixed_models_before_test": MODELS, "predecessor": str(PREVIOUS),
            "masks": "original harmonic template; shuffle frequency columns within equal-coverage strata, fixed seed3407",
            "pooling": "unchanged arithmetic power pooling followed by log1p",
            "injection": "after block3, unchanged frequency-aligned FiLM",
            "evaluation": "fixed 3000-step endpoints; new shuffled Dev2163 then all three Test2096; no Test selection",
            "manifest_sha256": MANIFEST_SHA, "test_authorized": True,
            "test_evaluated": False, "paired_comparisons": ["harmonic vs ordinary", "harmonic vs shuffled"],
            "selection_rule": "old harmonic_mid and ordinary_mid locked now; shuffled final3000 only, regardless of Dev/Test outcome",
            "stop": "one control train + Dev audit + three fixed Test WER/SI-SNRi audits; stop on failure; no extra search"}


def read(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def check_models():
    if read(PREVIOUS / "state.json").get("status") != "complete":
        raise RuntimeError("Previous campaign must finish")
    if read(common.OLD / "state.json").get("status") != "cancelled_by_user":
        raise RuntimeError("Cancelled multi-seed queue changed")
    if queue.file_hash(ROOT / common.PARENT) != common.PARENT_SHA:
        raise RuntimeError("Parent changed")
    for name, model in MODELS.items():
        checkpoint = ROOT / model["checkpoint"]
        if queue.file_hash(checkpoint) != model["sha256"]:
            raise RuntimeError("Frozen model changed: " + name)
        prov, done = read(checkpoint.parent / "provenance.json"), read(checkpoint.parent / "completed.json")
        if done.get("steps") != 3000 or prov["initial_state_sha256"] != INITIAL:
            raise RuntimeError("Old model budget/initialization mismatch")
    for split in MANIFEST_SHA:
        expected = expected_items(ROOT / queue.MANIFESTS[split], MANIFEST_SHA[split])
        if len(expected) != {"dev": 2163, "test": 2096}[split]:
            raise RuntimeError("Frozen split count changed")
    return {"passed": True, "checked_at": queue.timestamp(), "models": MODELS,
            "parent_sha256": common.PARENT_SHA, "test_not_used_for_selection": True}


def training_command(arch, out, **kwargs):
    command = ORIGINAL_TRAIN(arch, out, **kwargs)
    command[2] = str(SOURCE / "generic_fixed_training.py")
    return command


def build_jobs():
    return [{"tag": "generic_repeat_gate", "kind": "audit", "seed": 3407, "variant": "gate",
             "out_dir": str(QUEUE / "generic_repeat_gate"), "depends": [], "status": "pending"},
            {"tag": "generic_shuffled_s3407", "kind": "stage2", "seed": 3407, "variant": "shuffled",
             "arch": "phase_fixed_shuffled", "out_dir": str(OUT), "depends": ["generic_repeat_gate"], "status": "pending"}]


def commands(job):
    if job["kind"] == "audit":
        return common.commands(job)
    def phase(*args):
        return [sys.executable, "-u", __file__, *args]
    result = [("train", training_command("phase_fixed_shuffled", OUT)),
              ("freeze_all_models", phase("--freeze")),
              ("shuffled_dev_words", phase("--evaluate", "shuffled", "dev", "words"))]
    for name in ("harmonic", "ordinary", "shuffled"):
        for mode in ("words", "quality"):
            result.append((name + "_test_" + mode, phase("--evaluate", name, "test", mode)))
    return result


def freeze():
    import torch
    from generic_train import state_hash
    check_models()
    queue.prerequisite("data_verification.json")
    gate = read(QUEUE / "generic_repeat_gate/gate_result.json")
    if not gate.get("passed") or gate["source_bundle_sha256"] != queue.source_identity()["source_bundle_sha256"]:
        raise RuntimeError("GPU gate not passed for frozen source")
    prov, done = read(OUT / "provenance.json"), read(OUT / "completed.json")
    history = read(OUT / "loss_history.json")
    if done.get("steps") != 3000 or done.get("parameters_changed") is not True or len(history) != 3000:
        raise RuntimeError("Incomplete formal training")
    if not all(math.isfinite(r["loss"]) and r["update_applied"] for r in history):
        raise RuntimeError("Invalid formal training updates")
    if prov["initial_state_sha256"] != INITIAL or prov["trainable_parameters"] != 118146:
        raise RuntimeError("Matched initialization/parameter count differs")
    reference = read((ROOT / MODELS["harmonic"]["checkpoint"]).parent / "provenance.json")
    keys = ("manifest", "init_checkpoint", "steps", "batch_size", "grad_accum_steps", "channels", "blocks", "seed",
            "seconds", "lr", "weight_decay", "spectral_weight", "si_snr_weight", "mrstft_weight", "max_grad_norm",
            "sample_rate", "n_fft", "hop_length", "allow_nondeterministic")
    for key in keys:
        if prov["args"][key] != reference["args"][key]:
            raise RuntimeError("Training budget mismatch: " + key)
    for key in ("manifest_sha256", "init_checkpoint_sha256", "shared_backbone_sha256"):
        if prov[key] != reference[key]:
            raise RuntimeError("Training provenance mismatch: " + key)
    checkpoint = OUT / "model.pt"
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state_hash(loaded["model"]) != done["model_sha256"]:
        raise RuntimeError("Final tensor fingerprint mismatch")
    models = {**MODELS, "shuffled": {"checkpoint": str(checkpoint.relative_to(ROOT)), "sha256": queue.file_hash(checkpoint)}}
    lock = {"created_at": queue.timestamp(), "models": models, "protocol_sha256": queue.file_hash(QUEUE / "protocol.json"),
            "selection_rule": PROTOCOL["selection_rule"], "shuffled_completed": done, "matched_budget_passed": True}
    if (QUEUE / "model_lock.json").exists():
        raise RuntimeError("Refusing to replace model lock")
    queue.write_json(QUEUE / "model_lock.json", lock)


def evaluate(name, split, mode):
    check_models()
    protocol = read(QUEUE / "protocol.json")
    lock = read(QUEUE / "model_lock.json")
    if not lock.get("matched_budget_passed") or lock["protocol_sha256"] != queue.file_hash(QUEUE / "protocol.json"):
        raise RuntimeError("Models/protocol must be fixed before evaluation")
    if protocol["source_bundle_sha256"] != queue.source_identity()["source_bundle_sha256"]:
        raise RuntimeError("Frozen source changed")
    for model in lock["models"].values():
        if queue.file_hash(ROOT / model["checkpoint"]) != model["sha256"]:
            raise RuntimeError("Locked checkpoint changed")
    model = lock["models"][name]
    out = QUEUE / ("generic_" + name + "_" + split + "_" + mode)
    if out.exists():
        raise RuntimeError("Refusing to overwrite evaluation: " + str(out))
    subprocess.run([sys.executable, "-u", str(SOURCE / "generic_fixed_training.py"), "--mode", mode,
                    "--manifest", queue.MANIFESTS[split], "--checkpoint", model["checkpoint"],
                    "--out-dir", str(out), "--keep-snrs=-5,0,5,10"], cwd=ROOT, check=True)
    verified = audit(out, ROOT / queue.MANIFESTS[split], MANIFEST_SHA[split], model["sha256"], quality=mode == "quality")
    if queue.file_hash(ROOT / model["checkpoint"]) != model["sha256"]:
        raise RuntimeError("Checkpoint changed during evaluation")
    queue.write_json(out / "verified_metrics.json", verified)


def publish(state):
    state["updated_at"] = queue.timestamp()
    queue.write_json(QUEUE / "state.json", state)
    rows, full = [], {}
    for name in ("harmonic", "ordinary", "shuffled"):
        dev_folder = QUEUE / ("generic_" + name + "_dev_words") if name == "shuffled" else (ROOT / MODELS[name]["checkpoint"]).parent.with_name("generic_" + name + "_mid_s3407_dev_words")
        dev = read(dev_folder / "verified_metrics.json")
        test = read(QUEUE / ("generic_" + name + "_test_words/verified_metrics.json"))
        quality = read(QUEUE / ("generic_" + name + "_test_quality/verified_metrics.json"))
        full[name] = {"dev": dev, "test": test}
        rows.append({"variant": name, "dev": {k: v for k, v in dev.items() if k != "items"} or None,
                     "test": {k: v for k, v in test.items() if k != "items"} or None, "quality": quality or None})
    comparisons = {}
    for split in ("dev", "test"):
        for name in ("ordinary", "shuffled"):
            if full["harmonic"][split] and full[name][split]:
                comparisons[split + ": harmonic vs " + name] = compare(full["harmonic"][split], full[name][split])
    summary = {"status": state["status"], "results": rows, "comparisons": comparisons,
               "test_evaluated": any(r["test"] for r in rows)}
    queue.write_json(QUEUE / "summary.json", summary)
    progress = read(OUT / "progress.json")
    history = OUT / "loss_history.jsonl"
    first = json.loads(history.open().readline()) if history.exists() and history.stat().st_size else {}
    gates = {"full_data": {k: v for k, v in read(QUEUE / "evidence/data_verification.json").items() if k not in ("files", "manifests", "inventory")},
             "cpu": read(QUEUE / "evidence/cpu_repeat_result.json"), "gpu": read(QUEUE / "generic_repeat_gate/gate_result.json")}
    snapshot = {"captured_at": state["updated_at"], "protocol": read(QUEUE / "protocol.json"), "state": state, "summary": summary,
                "runs": {"shuffled": {"progress": progress, "first_log": first, "completed": read(OUT / "completed.json"),
                                      "checkpoints": [p.name for p in sorted(OUT.glob("checkpoint_step*.pt"))]}},
                "gates": gates, "model_lock": read(QUEUE / "model_lock.json")}
    queue.write_json(QUEUE / "evidence/latest_snapshot.json", snapshot)
    publish_records(snapshot, ROOT.parent / "speech_daily_report", server=True)


def prepare():
    checked = check_models()
    QUEUE.mkdir(exist_ok=False)
    evidence = QUEUE / "evidence"
    evidence.mkdir()
    queue.write_json(evidence / "predecessor.json", checked)
    queue.write_json(QUEUE / "protocol.json", {**PROTOCOL, **queue.source_identity(), "created_at": queue.timestamp()})
    env = {**queue.os.environ, "PYTHONPATH": str(SOURCE / "src"), "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": "3407"}
    with (evidence / "unit_tests.log").open("x") as log:
        subprocess.run([sys.executable, "-m", "unittest", "test_generic_fixed_units", "test_generic_fixed_metrics", "test_generic_fixed_protocol",
                        "test_generic_aligned", "test_context_controls", "test_generic_deterministic_stft"],
                       cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run([sys.executable, str(SOURCE / "generic_data_verify.py"), "--root", str(ROOT),
                    "--verify", str(common.OLD / "evidence/data_inventory.json"),
                    "--out", str(evidence / "data_verification.json")], cwd=ROOT, check=True)
    queue.gate_manifest_evidence()
    paths = [QUEUE / "cpu_repeat" / ("phase_fixed_shuffled_" + repeat) for repeat in ("a", "b")]
    for path in paths:
        path.parent.mkdir(exist_ok=True)
        with (path.parent / (path.name + ".log")).open("x") as log:
            subprocess.run(training_command("phase_fixed_shuffled", path, device="cpu", steps=10, audit=True),
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = common.compare_pair(*paths, "cpu")
    provenance = read(paths[0] / "provenance.json")
    matched = (provenance["initial_state_sha256"] == INITIAL and provenance["shared_backbone_sha256"] ==
               "2803c10d66907d583ed362ca51b2c7484e75271a812e008ecbf6a2dda53e4967")
    gate = {"passed": result["passed"] and matched, "provenance_equal": result["checks"]["provenance_equal"],
            "hostname": socket.gethostname(), "source_bundle_sha256": queue.source_identity()["source_bundle_sha256"],
            "matched_initialization": matched, "architectures": {"phase_fixed_shuffled": result}}
    queue.write_json(evidence / "cpu_repeat_result.json", gate)
    print(json.dumps(gate))
    if not gate["passed"]:
        raise RuntimeError("CPU gate failed")


def launch():
    lock = (QUEUE / "launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check_models()
    if any((QUEUE / f).exists() for f in ("state.json", "launch.json")):
        raise RuntimeError("Existing queue must not be duplicated")
    cpu = queue.require_cpu_prerequisite()
    if not queue.prerequisite("data_verification.json").get("passed"):
        raise RuntimeError("Full data verification required")
    env = {**queue.os.environ, "PYTHONPATH": str(SOURCE / "src"), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "PYTHONHASHSEED": "3407", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    with (QUEUE / "controller.log").open("xb") as log:
        child = subprocess.Popen([sys.executable, "-u", __file__, "--max-parallel", "1"], cwd=ROOT, env=env,
                                 stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    queue.write_json(QUEUE / "launch.json", {"pid": child.pid, "launched_at": queue.timestamp(),
                                           "source_bundle_sha256": cpu["source_bundle_sha256"]})
    print(json.dumps(read(QUEUE / "launch.json")))


ORIGINAL_TRAIN = common.training_command
common.QUEUE, common.SOURCE, common.PROTOCOL = QUEUE, SOURCE, PROTOCOL
common.VARIANTS = {"shuffled": "phase_fixed_shuffled"}
common.check_predecessor, common.training_command = check_models, training_command
queue.QUEUE, queue.SOURCE, queue.__file__ = QUEUE, SOURCE, __file__
queue.build_jobs, queue.commands, queue.publish = build_jobs, commands, publish

if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        prepare()
    elif sys.argv[1:] == ["--launch"]:
        launch()
    elif sys.argv[1:] == ["--freeze"]:
        freeze()
    elif sys.argv[1:2] == ["--evaluate"]:
        evaluate(*sys.argv[2:])
    else:
        queue.main()
