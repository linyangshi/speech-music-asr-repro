"""Bounded single-seed, dev-only experiments using the existing safe scheduler."""
import json
from pathlib import Path
import socket
import subprocess
import sys

import torch

import generic_queue as queue
import generic_report as metrics
from generic_train import object_hash, state_hash
from generic_verify import provenance_identity


ROOT = queue.ROOT
SOURCE = Path(__file__).resolve().parent
QUEUE = ROOT / "runs/generic_tuning_20261024"
OLD = ROOT / "runs/generic_revision_20261023"
PARENT = "runs/generic_revision_20261023/generic_stage1_s3407/model.pt"
VARIANTS = {"soft_harmonic": "phase_soft_harmonic_lite",
            "whitened_harmonic": "phase_whitened_harmonic_lite",
            "whitened_ordinary": "phase_whitened_ordinary_lite"}
PROTOCOL = {"schema_version": 1, "mode": "single_seed_dev_optimization", "seed": 3407,
            "supersedes": str(OLD), "multi_seed_cancelled_by_user": True,
            "parent": PARENT, "variants": VARIANTS, "steps_each": 3000, "lr": 3e-5,
            "batch_size": 12, "seconds": 3.0, "precision": "FP32", "channels": 32, "blocks": 6,
            "n_fft": 1024, "hop_length": 256, "weight_decay": 1e-4,
            "spectral_weight": 1.0, "si_snr_weight": .001, "mrstft_weight": 0.0,
            "data": "unchanged LibriSpeech train-clean-100 + MUSAN music",
            "sampling": "unchanged cyclic sample/crop order, optimizer reset per branch",
            "evaluation": "dev only, full 2163 items at -5/0/5/10 dB; frozen recognizer/greedy decoder",
            "selection": "minimum dev corpus WER among these three predeclared runs; no test access",
            "stop": "stop after these three training/dev tasks, or an infrastructure/numerical failure; no automatic expansion",
            "interpretation": "exploratory optimization; preserve negative results; does not guarantee harmonic superiority",
            "parameter_matching": "all three use the same 118146 trainable parameters and shared parent backbone",
            "changes": {"soft_harmonic": "six triangular harmonic windows, minimum one FFT-bin half-width, 1/h weighting",
                        "whitened_harmonic": "same soft mask plus local 31-bin power-envelope normalization",
                        "whitened_ordinary": "88 ordinary triangular bands with the identical envelope normalization"}}


def build_jobs():
    jobs = [{"tag": "generic_repeat_gate", "kind": "audit", "seed": 3407,
             "variant": "gate", "out_dir": str(QUEUE / "generic_repeat_gate"),
             "depends": [], "status": "pending"}]
    for name, arch in VARIANTS.items():
        tag = "generic_" + name + "_s3407"
        jobs.append({"tag": tag, "kind": "stage2", "seed": 3407, "variant": name,
                     "arch": arch, "out_dir": str(QUEUE / tag), "init_checkpoint": PARENT,
                     "depends": ["generic_repeat_gate"], "status": "pending"})
    return jobs


def training_command(arch, out, *, device="cuda", audit=False):
    command = [sys.executable, "-u", str(SOURCE / "generic_training.py"), "--arch", arch,
               "--manifest", queue.GATE_MANIFEST if audit else queue.MANIFESTS["train"],
               "--out-dir", str(out), "--init-checkpoint", PARENT, "--device", device,
               "--steps", "10" if audit else "3000", "--lr", "3e-5", "--batch-size", "12" if device == "cuda" else "2",
               "--seconds", "3" if device == "cuda" else "1", "--channels", "32", "--blocks", "6", "--seed", "3407"]
    if audit:
        command += ["--save-every", "10", "--log-every", "1"]
    return command


def commands(job):
    if job["kind"] == "audit":
        return [(arch + "_" + repeat, training_command(arch, Path(job["out_dir"]) / (arch + "_" + repeat), audit=True))
                for arch in VARIANTS.values() for repeat in ("a", "b")]
    return [("train", training_command(job["arch"], job["out_dir"])),
            ("dev_words", [sys.executable, "-u", str(SOURCE / "generic_training.py"), "--mode", "words",
                           "--manifest", queue.MANIFESTS["dev"], "--checkpoint", job["out_dir"] + "/model.pt",
                           "--out-dir", job["out_dir"] + "_dev_words", "--keep-snrs=-5,0,5,10"])]


def compare_pair(a_path, b_path, device, expected_parameters=118146):
    a, b = [torch.load(Path(p) / "model.pt", map_location="cpu", weights_only=False) for p in (a_path, b_path)]
    keys = ("step", "loss", "spec_loss", "si_snr_loss", "mrstft_loss", "grad_norm", "update_applied", "input_sha256")
    checks = {"provenance_equal": provenance_identity(a["provenance"], b["provenance"], device),
              "initial_equal": a["provenance"]["initial_state_sha256"] == b["provenance"]["initial_state_sha256"],
              "final_equal": state_hash(a["model"]) == state_hash(b["model"]),
              "history_equal": len(a["history"]) == len(b["history"]) == 10 and all(
                  all(x.get(k) == y.get(k) for k in keys) for x, y in zip(a["history"], b["history"])),
              "optimizer_equal": object_hash(a["optimizer"]) == object_hash(b["optimizer"]),
              "rng_equal": object_hash(a["rng"]) == object_hash(b["rng"]),
              "parameters_changed": state_hash(a["model"]) != a["provenance"]["initial_state_sha256"],
              "parameters_finite": all(bool(torch.isfinite(t).all()) for t in a["model"].values()),
              "parameter_count": a["provenance"]["trainable_parameters"] == b["provenance"]["trainable_parameters"] == expected_parameters,
              "source_current": a["provenance"]["source_bundle_sha256"] == queue.source_identity()["source_bundle_sha256"]}
    return {"passed": all(checks.values()), "checks": checks,
            "final_sha256": state_hash(a["model"]), "device": device}


def compare_repeats(job, gpu):
    folder = Path(job["out_dir"])
    architectures = {arch: compare_pair(folder / (arch + "_a"), folder / (arch + "_b"), "cuda")
                     for arch in VARIANTS.values()}
    report = {"passed": all(r["passed"] for r in architectures.values()), "architectures": architectures,
              "hostname": socket.gethostname(), "gpu_uuid": gpu["uuid"],
              "source_bundle_sha256": queue.source_identity()["source_bundle_sha256"],
              "scope": "two independent ten-step GPU warm-start runs per new architecture, not multi-seed experiments"}
    queue.write_json(folder / "gate_result.json", report)
    if not report["passed"]:
        raise RuntimeError("New-architecture GPU repeat gate failed")


def publish(state):
    state["updated_at"] = queue.timestamp()
    queue.write_json(QUEUE / "state.json", state)
    results = []
    for job in state["jobs"]:
        if job["kind"] == "audit":
            continue
        out = Path(job["out_dir"])
        row = {"tag": job["tag"], "variant": job["variant"], "status": job["status"], "dev": None}
        path = Path(str(out) + "_dev_words") / "summary.json"
        if path.exists():
            row["dev"] = metrics.normalize_words(json.loads(path.read_text()), 2163)
        results.append(row)
    queue.write_json(QUEUE / "summary.json", {"updated_at": state["updated_at"], "status": state["status"],
                                              "protocol": PROTOCOL, "results": results, "test_evaluated": False})


def prepare():
    if json.loads((OLD / "state.json").read_text())["status"] != "cancelled_by_user":
        raise RuntimeError("Old campaign must be cancelled first")
    if queue.file_hash(ROOT / PARENT) != "ff7e42637d2f3ab8f721f8f22417b74bd506eaf2ed6385f0192d4d125373340e":
        raise RuntimeError("Shared seed3407 parent checkpoint differs")
    QUEUE.mkdir(exist_ok=False)
    evidence = QUEUE / "evidence"
    evidence.mkdir()
    queue.write_json(QUEUE / "protocol.json", {**PROTOCOL, **queue.source_identity(), "created_at": queue.timestamp()})
    verification = [sys.executable, str(SOURCE / "generic_data_verify.py"), "--root", str(ROOT),
                    "--verify", str(OLD / "evidence/data_inventory.json"), "--out", str(evidence / "data_verification.json")]
    subprocess.run(verification, cwd=ROOT, check=True)
    results = {}
    environment = {**queue.os.environ, "PYTHONPATH": str(SOURCE / "src"), "CUDA_VISIBLE_DEVICES": "",
                   "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    for arch in VARIANTS.values():
        paths = [QUEUE / "cpu_repeat" / (arch + "_" + repeat) for repeat in ("a", "b")]
        for path in paths:
            path.parent.mkdir(exist_ok=True)
            with (path.parent / (path.name + ".log")).open("w") as log:
                subprocess.run(training_command(arch, path, device="cpu", audit=True), cwd=ROOT,
                               env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        results[arch] = compare_pair(*paths, "cpu")
    gate = {"passed": all(v["passed"] for v in results.values()), "provenance_equal": all(v["checks"]["provenance_equal"] for v in results.values()),
            "hostname": socket.gethostname(), "architectures": results,
            "source_bundle_sha256": queue.source_identity()["source_bundle_sha256"]}
    queue.write_json(evidence / "cpu_repeat_result.json", gate)
    print(json.dumps(gate))
    if not gate["passed"]:
        raise RuntimeError("New-architecture CPU repeat gate failed")


queue.QUEUE = QUEUE
queue.__file__ = __file__
queue.build_jobs = build_jobs
queue.commands = commands
queue.compare_repeats = compare_repeats
queue.publish = publish


if __name__ == "__main__":
    if sys.argv[1:] == ["--prepare"]:
        prepare()
    else:
        queue.main()
