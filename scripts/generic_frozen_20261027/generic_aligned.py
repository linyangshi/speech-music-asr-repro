"""Four predeclared dev-only tasks, after the completed predecessor campaign."""
import json
import math
from pathlib import Path
import socket
import subprocess
import sys

import torch

import generic_queue as queue
import generic_report as metrics
from generic_tuning import compare_pair
from generic_aligned_units import ARCHITECTURES
from generic_aligned_records import publish_records
from generic_pair_metrics import compare


ROOT = queue.ROOT
SOURCE = Path(__file__).resolve().parent
QUEUE = ROOT / "runs/generic_aligned_20261024"
PREDECESSOR = ROOT / "runs/generic_tuning_20261024"
OLD = ROOT / "runs/generic_revision_20261023"
PARENT = "runs/generic_revision_20261023/generic_stage1_s3407/model.pt"
PARENT_SHA = "ff7e42637d2f3ab8f721f8f22417b74bd506eaf2ed6385f0192d4d125373340e"
VARIANTS = {arch.removeprefix("phase_aligned_"): arch for arch in ARCHITECTURES}
PROTOCOL = {"schema_version": 1, "seed": 3407, "variants": VARIANTS,
            "parent": PARENT, "parent_sha256": PARENT_SHA, "predecessor": str(PREDECESSOR),
            "steps_each": 3000, "lr": 3e-5, "batch_size": 12, "seconds": 3., "precision": "FP32",
            "trainable_parameters": 118146, "channels": 32, "blocks": 6, "n_fft": 1024, "hop_length": 256,
            "optimizer": "AdamW; reset independently for each variant", "weight_decay": 1e-4,
            "spectral_weight": 1., "si_snr_weight": .001, "mrstft_weight": 0., "max_grad_norm": 1.,
            "data_and_sampling": "unchanged cyclic manifest order, speech prefix 3s and deterministic music offset",
            "formula": "sum_p W[c,p]*E[b,p,t]*M[p,f] / max(1,sum_p M[p,f]); bias then GroupNorm+SiLU",
            "masks": "original hard harmonic vs original ordinary triangular mask; neither soft nor whitened",
            "injection": "after residual block 6 (late) or 3 (mid); same one FiLM module",
            "evaluation": "fixed final 3000-step model; dev2163 at -5/0/5/10dB; frozen WAV2VEC2_ASR_BASE_960H/greedy",
            "test_evaluated": False, "multi_seed_cancelled": True,
            "paired_comparisons": ["harmonic_late vs ordinary_late", "harmonic_mid vs ordinary_mid",
                                   "ordinary_mid vs ordinary_late", "harmonic_mid vs harmonic_late"],
            "engineering_reference": "0.10pp lower harmonic WER vs matched ordinary; not a significance test",
            "stop": "four training/dev/CSV-audit tasks, or first gate/numerical/infrastructure failure; no expansion",
            "timers": "no scheduled automation; finite dependency queue only"}


def check_predecessor():
    state = json.loads((PREDECESSOR / "state.json").read_text())
    summary = json.loads((PREDECESSOR / "summary.json").read_text())
    if state["status"] != "complete" or any(j["status"] != "complete" for j in state["jobs"]):
        raise RuntimeError("Predecessor has not completed; do not overlap or skip it")
    if len(summary["results"]) != 3 or any(not r.get("dev") for r in summary["results"]):
        raise RuntimeError("Predecessor dev results missing")
    if json.loads((OLD / "state.json").read_text())["status"] != "cancelled_by_user":
        raise RuntimeError("Cancelled multi-seed queue state changed")
    if queue.file_hash(ROOT / PARENT) != PARENT_SHA:
        raise RuntimeError("Parent checkpoint changed")
    return {"passed": True, "checked_at": queue.timestamp(), "state_sha256": queue.file_hash(PREDECESSOR / "state.json"),
            "summary_sha256": queue.file_hash(PREDECESSOR / "summary.json"), "parent_sha256": PARENT_SHA}


def build_jobs():
    jobs = [{"tag": "generic_repeat_gate", "kind": "audit", "seed": 3407,
             "variant": "gate", "out_dir": str(QUEUE / "generic_repeat_gate"), "depends": [], "status": "pending"}]
    previous = "generic_repeat_gate"
    for name, arch in VARIANTS.items():
        tag = "generic_" + name + "_s3407"
        jobs.append({"tag": tag, "kind": "stage2", "seed": 3407, "variant": name, "arch": arch,
                     "out_dir": str(QUEUE / tag), "init_checkpoint": PARENT,
                     "depends": [previous], "status": "pending"})
        previous = tag
    return jobs


def training_command(arch, out, *, device="cuda", steps=3000, audit=False):
    command = [sys.executable, "-u", str(SOURCE / "generic_training.py"), "--arch", arch,
               "--manifest", queue.GATE_MANIFEST if audit else queue.MANIFESTS["train"],
               "--out-dir", str(out), "--init-checkpoint", PARENT, "--device", device,
               "--steps", str(steps), "--lr", "3e-5", "--batch-size", "12" if device == "cuda" else "2",
               "--seconds", "3" if device == "cuda" else "1", "--channels", "32", "--blocks", "6", "--seed", "3407"]
    if audit:
        command += ["--save-every", str(steps), "--log-every", "1"]
    return command


def commands(job):
    if job["kind"] == "audit":
        result = []
        for arch in VARIANTS.values():
            for suffix, steps in (("a", 10), ("b", 10), ("benchmark", 110)):
                name = arch + "_" + suffix
                result.append((name, training_command(arch, Path(job["out_dir"]) / name, steps=steps, audit=True)))
        return result
    out = job["out_dir"]
    return [("train", training_command(job["arch"], out)),
            ("dev_words", [sys.executable, "-u", str(SOURCE / "generic_training.py"), "--mode", "words",
                           "--manifest", queue.MANIFESTS["dev"], "--checkpoint", out + "/model.pt",
                           "--out-dir", out + "_dev_words", "--keep-snrs=-5,0,5,10"]),
            ("verify_dev", [sys.executable, str(SOURCE / "generic_pair_metrics.py"), "--folder", out + "_dev_words"])]


def compare_repeats(job, gpu):
    folder = Path(job["out_dir"])
    architectures, benchmarks = {}, {}
    for arch in VARIANTS.values():
        architectures[arch] = compare_pair(folder / (arch + "_a"), folder / (arch + "_b"), "cuda")
        bench = folder / (arch + "_benchmark")
        history = json.loads((bench / "loss_history.json").read_text())
        progress = json.loads((bench / "progress.json").read_text())
        passed = len(history) == 110 and all(math.isfinite(r["loss"]) and r["update_applied"] for r in history)
        benchmarks[arch] = {"passed": passed, "warmup_steps": 10, "measured_steps": 100,
                            "seconds_per_step": (history[-1]["elapsed_seconds"] - history[9]["elapsed_seconds"]) / 100,
                            "peak_allocated_mib": progress["peak_allocated_mib"], "batch_size": 12,
                            "seconds": 3., "precision": "FP32", "formal_training": False}
    report = {"passed": all(v["passed"] for v in [*architectures.values(), *benchmarks.values()]),
              "architectures": architectures, "benchmarks": benchmarks, "hostname": socket.gethostname(),
              "gpu_uuid": gpu["uuid"], "source_bundle_sha256": queue.source_identity()["source_bundle_sha256"]}
    queue.write_json(folder / "gate_result.json", report)
    if not report["passed"]:
        raise RuntimeError("GPU repetition/representative-workload gate failed")


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def make_snapshot(state, summary):
    runs = {}
    for job in state["jobs"]:
        if job["kind"] == "audit":
            continue
        out = Path(job["out_dir"])
        if not (out / "progress.json").exists():
            continue
        first = json.loads((out / "loss_history.jsonl").open().readline())
        runs[job["tag"]] = {"progress": read_json(out / "progress.json"), "first_log": first,
                             "completed": read_json(out / "completed.json"),
                             "checkpoints": [p.name for p in sorted(out.glob("checkpoint_step*.pt"))]}
    return {"captured_at": queue.timestamp(), "protocol": read_json(QUEUE / "protocol.json"),
            "state": state, "summary": summary, "runs": runs,
            "gates": {"full_data": read_json(QUEUE / "evidence/data_verification.json"),
                      "cpu": read_json(QUEUE / "evidence/cpu_repeat_result.json"),
                      "gpu": read_json(QUEUE / "generic_repeat_gate/gate_result.json")}}


def publish(state):
    state["updated_at"] = queue.timestamp()
    queue.write_json(QUEUE / "state.json", state)
    rows = []
    for job in state["jobs"]:
        if job["kind"] == "audit":
            continue
        out = Path(job["out_dir"] + "_dev_words")
        raw = read_json(out / "summary.json")
        verified = read_json(out / "verified_metrics.json")
        rows.append({"tag": job["tag"], "variant": job["variant"], "status": job["status"],
                     "dev": metrics.normalize_words(raw, 2163) if raw else None,
                     "verified": {k: v for k, v in verified.items() if k != "items"} if verified else None})
    by_name = {r["variant"]: r["verified"] for r in rows}
    comparisons = {}
    for a, b in (("harmonic_late", "ordinary_late"), ("harmonic_mid", "ordinary_mid"),
                 ("ordinary_mid", "ordinary_late"), ("harmonic_mid", "harmonic_late")):
        if by_name[a] and by_name[b]:
            comparisons[a + " minus " + b] = compare(by_name[a], by_name[b])
    summary = {"updated_at": state["updated_at"], "status": state["status"], "results": rows,
               "comparisons": comparisons, "test_evaluated": False}
    queue.write_json(QUEUE / "summary.json", summary)
    snapshot = make_snapshot(state, summary)
    queue.write_json(QUEUE / "evidence/latest_snapshot.json", snapshot)
    publish_records(snapshot, ROOT.parent / "speech_daily_report", server=True)


def prepare():
    predecessor = check_predecessor()
    QUEUE.mkdir(exist_ok=False)
    evidence = QUEUE / "evidence"
    evidence.mkdir()
    queue.write_json(evidence / "predecessor.json", predecessor)
    queue.write_json(QUEUE / "protocol.json", {**PROTOCOL, **queue.source_identity(), "created_at": queue.timestamp()})
    environment = {**queue.os.environ, "PYTHONPATH": str(SOURCE / "src"), "CUDA_VISIBLE_DEVICES": "",
                   "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    with (evidence / "unit_tests.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "unittest", "test_generic_aligned", "test_generic_aligned_protocol",
                        "test_context_controls", "test_generic_deterministic_stft"], cwd=SOURCE,
                       env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run([sys.executable, str(SOURCE / "generic_data_verify.py"), "--root", str(ROOT),
                    "--verify", str(OLD / "evidence/data_inventory.json"), "--out", str(evidence / "data_verification.json")],
                   cwd=ROOT, check=True)
    queue.gate_manifest_evidence()
    results = {}
    for arch in VARIANTS.values():
        paths = [QUEUE / "cpu_repeat" / (arch + "_" + repeat) for repeat in ("a", "b")]
        for path in paths:
            path.parent.mkdir(exist_ok=True)
            with (path.parent / (path.name + ".log")).open("w") as log:
                subprocess.run(training_command(arch, path, device="cpu", steps=10, audit=True), cwd=ROOT,
                               env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        results[arch] = compare_pair(*paths, "cpu")
    gate = {"passed": all(v["passed"] for v in results.values()),
            "provenance_equal": all(v["checks"]["provenance_equal"] for v in results.values()),
            "hostname": socket.gethostname(), "architectures": results,
            "source_bundle_sha256": queue.source_identity()["source_bundle_sha256"]}
    provenance = [read_json(QUEUE / "cpu_repeat" / (arch + "_a") / "provenance.json") for arch in VARIANTS.values()]
    gate["cross_variant_initial_equal"] = len({p["initial_state_sha256"] for p in provenance}) == 1
    gate["cross_variant_shared_parent_equal"] = {p["shared_backbone_sha256"] for p in provenance} == {
        "2803c10d66907d583ed362ca51b2c7484e75271a812e008ecbf6a2dda53e4967"}
    gate["passed"] = gate["passed"] and gate["cross_variant_initial_equal"] and gate["cross_variant_shared_parent_equal"]
    queue.write_json(evidence / "cpu_repeat_result.json", gate)
    print(json.dumps(gate))
    if not gate["passed"]:
        raise RuntimeError("CPU repeatability gate failed")


def launch():
    import fcntl
    lock = (QUEUE / "launch.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check_predecessor()
    if any((QUEUE / name).exists() for name in ("state.json", "launch.json")):
        raise RuntimeError("Existing queue must not be duplicated")
    cpu = queue.require_cpu_prerequisite()
    if not queue.prerequisite("data_verification.json")["passed"]:
        raise RuntimeError("Full data must be verified")
    env = {**queue.os.environ, "PYTHONPATH": str(SOURCE / "src"), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "PYTHONHASHSEED": "3407", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    with (QUEUE / "controller.log").open("xb") as log:
        process = subprocess.Popen([sys.executable, "-u", __file__, "--max-parallel", "1"], cwd=ROOT, env=env,
                                   stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    record = {"pid": process.pid, "launched_at": queue.timestamp(), "source_bundle_sha256": cpu["source_bundle_sha256"]}
    queue.write_json(QUEUE / "launch.json", record)
    print(json.dumps(record))


queue.QUEUE = QUEUE
queue.SOURCE = SOURCE
queue.__file__ = __file__
queue.build_jobs = build_jobs
queue.commands = commands
queue.compare_repeats = compare_repeats
queue.publish = publish


if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        prepare()
    elif sys.argv[1:] == ["--launch"]:
        launch()
    else:
        queue.main()
