"""Dependency-aware queue which acquires only genuinely unused GPUs."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/linyangshi/speech_music_asr_repro")
SOURCE = Path(__file__).resolve().parent
QUEUE = ROOT / "runs/generic_revision_20261023"
PYTHON = sys.executable
MANIFESTS = {split: f"data/manifests_{'train_clean_100' if split == 'train' else split + '_clean'}_full_musan_all/librispeech_musan_music_mixed_pairs.jsonl"
             for split in ("train", "dev", "test")}
GATE_MANIFEST = "data/generic_gate_pairs.jsonl"
GATE_ROWS = 12
VARIANTS = {"baseline": "phase_lite", "harmonic": "phase_harmonic_lite",
            "linear": "phase_linear_context_lite", "shuffled": "phase_shuffled_context_lite",
            "ordinary": "phase_ordinary_context_lite", "full": "phase_harmonic_full_lite"}


def timestamp():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def source_identity():
    paths = sorted(SOURCE.glob("*.py")) + sorted((SOURCE / "src").rglob("*.py"))
    sources = {str(path.relative_to(SOURCE)): file_hash(path) for path in paths}
    return {"sources": sources, "source_bundle_sha256": hashlib.sha256(
        json.dumps(sources, sort_keys=True).encode()).hexdigest()}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gate_manifest_evidence():
    path = ROOT / GATE_MANIFEST
    with path.open("rb") as stream:
        rows = stream.readlines()
    if len(rows) != GATE_ROWS or any(not isinstance(json.loads(row), dict) for row in rows):
        raise ValueError(f"GPU smoke manifest must contain exactly {GATE_ROWS} JSON object rows")
    with (ROOT / MANIFESTS["train"]).open("rb") as stream:
        prefix = [stream.readline() for _ in range(GATE_ROWS)]
    if rows != prefix:
        raise ValueError("GPU smoke manifest must be a verbatim prefix of the unchanged formal training manifest")
    return {"path": GATE_MANIFEST, "rows": len(rows), "sha256": file_hash(path),
            "verbatim_prefix_of": MANIFESTS["train"]}


def prerequisite(name):
    path = QUEUE / "evidence" / name
    try:
        evidence = json.loads(path.read_text())
        if evidence.get("passed") is not True or evidence.get("hostname") != socket.gethostname():
            raise ValueError("requires passed=true and this execution hostname")
        return evidence
    except (OSError, ValueError, AttributeError) as error:
        return {"passed": False, "path": str(path), "error": str(error)}


def require_cpu_prerequisite():
    evidence = prerequisite("cpu_repeat_result.json")
    if (evidence.get("passed") is not True or evidence.get("provenance_equal") is not True
            or evidence.get("source_bundle_sha256") != source_identity()["source_bundle_sha256"]):
        raise RuntimeError("CPU prerequisite must pass on this host with the current frozen source; rerun it on the rental")
    return evidence


class QueueTerminated(Exception):
    pass


@contextmanager
def termination_signals():
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            raise QueueTerminated(f"received signal {signum}")

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def stop_owned_process(process, timeout=30):
    """Only Popen children created with start_new_session=True belong here."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        pass
    finally:
        # Reap descendants too, even when the session leader has already exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=5)


def gpu_by_uuid(snapshot, uuid):
    return next((row for row in snapshot if row["uuid"] == uuid), None)


def gpu_lock_path(uuid):
    if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", uuid):
        raise ValueError("GPU selection must be an nvidia-smi GPU UUID, not an index")
    return Path(f"/tmp/linyangshi_generic_gpu_{uuid}.lock")


def foreign_pids(card, child):
    foreign = []
    for pid in card["pids"]:
        if pid == child.pid:
            continue
        try:
            if os.getpgid(pid) == child.pid:
                continue
        except ProcessLookupError:
            continue
        except PermissionError:
            pass
        foreign.append(pid)
    return foreign


def build_jobs():
    jobs = [{"tag": "gpu_repeat_gate", "kind": "audit", "seed": 3407, "variant": "mp_full",
             "out_dir": "runs/generic_revision_20261023/gpu_repeat_gate", "depends": [], "status": "pending"}]
    for seed in (3407, 2026, 42):
        tag = f"generic_stage1_s{seed}"
        jobs.append({"tag": tag, "kind": "stage1", "seed": seed, "variant": "baseline",
                     "arch": "phase_lite", "out_dir": f"runs/generic_revision_20261023/{tag}",
                     "depends": ["gpu_repeat_gate"], "status": "pending"})
        for name, arch in VARIANTS.items():
            child = f"generic_{name}_s{seed}"
            jobs.append({"tag": child, "kind": "stage2", "seed": seed, "variant": name, "arch": arch,
                         "out_dir": f"runs/generic_revision_20261023/{child}", "depends": [tag],
                         "init_checkpoint": f"runs/generic_revision_20261023/{tag}/model.pt", "status": "pending"})
    return jobs


def gpu_snapshot():
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu,name",
                             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
                          check=True, capture_output=True, text=True)
    pids = {}
    for line in apps.stdout.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) == 2 and fields[1].isdigit():
            pids.setdefault(fields[0], []).append(int(fields[1]))
    rows = []
    for line in result.stdout.splitlines():
        index, uuid, memory, util, name = [f.strip() for f in line.split(",", 4)]
        rows.append({"index": int(index), "uuid": uuid, "name": name, "memory_used": int(memory), "utilization": int(util), "pids": pids.get(uuid, [])})
    return rows


def free_gpu(gpu):
    return not gpu["pids"] and gpu["memory_used"] < 1024 and gpu["utilization"] < 10


def commands(job):
    base = [PYTHON, "-u", str(SOURCE / "generic_train.py")]
    if job["kind"] == "audit":
        result = []
        for arch in ("mp_full", *VARIANTS.values()):
            full = arch == "mp_full"
            for repeat in ("a", "b"):
                name = arch + "_" + repeat
                result.append((name, base + ["--arch", arch, "--manifest", GATE_MANIFEST, "--out-dir", job["out_dir"] + "/" + name,
                    "--steps", "10", "--batch-size", "2" if full else "12", "--seconds", "2" if full else "3",
                    "--channels", "64" if full else "32", "--blocks", "4" if full else "6",
                    "--lr", "0.0001", "--mrstft-weight", "0.04" if full else "0", "--n-fft", "400" if full else "1024",
                    "--hop-length", "100" if full else "256", "--seed", "3407", "--log-every", "1", "--save-every", "10"]))
        return result
    stage1 = job["kind"] == "stage1"
    result = [("train", base + ["--arch", job["arch"], "--manifest", MANIFESTS["train"], "--out-dir", job["out_dir"],
        "--steps", "6000" if stage1 else "3000", "--lr", "1e-4" if stage1 else "3e-5",
        "--batch-size", "12", "--seconds", "3", "--channels", "32", "--blocks", "6", "--seed", str(job["seed"])]
        + ([] if stage1 else ["--init-checkpoint", job["init_checkpoint"]]))]
    if not stage1:
        for split, mode in (("dev", "words"), ("test", "words"), ("test", "quality")):
            phase = split + "_" + mode
            result.append((phase, base + ["--mode", mode, "--manifest", MANIFESTS[split], "--checkpoint", job["out_dir"] + "/model.pt",
                                         "--out-dir", job["out_dir"] + "_" + phase, "--keep-snrs=-5,0,5,10"]))
    return result


def runtime_environment():
    # Version queries do not initialize a CUDA context in this worker.
    import numpy
    import torch
    import torchaudio
    return {"torch": str(torch.__version__), "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "numpy": str(numpy.__version__),
            "torchaudio": str(torchaudio.__version__), "python": sys.version}


def expected_config(command):
    # Lock the legacy runner's defaults as well as explicitly requested options.
    config = dict(mode="train", arch="phase_lite", checkpoint="", init_checkpoint="",
                  steps=3000, batch_size=12, grad_accum_steps=1, channels=32, blocks=6,
                  sample_rate=16000, n_fft=1024, hop_length=256, save_every=1000,
                  log_every=100, seed=3407, limit=0, seconds=3., lr=3e-5,
                  weight_decay=1e-4, spectral_weight=1., si_snr_weight=.001,
                  mrstft_weight=0., max_grad_norm=1., device="cuda",
                  keep_snrs="-5,0,5,10", allow_nondeterministic=False)
    options = iter(command[3:])
    for flag in options:
        key = flag.removeprefix("--").replace("-", "_")
        value = next(options)
        default = config.get(key, "")
        config[key] = type(default)(value)
    return config


def rng_evidence(path, provenance):
    import torch
    from generic_train import object_hash
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["provenance"] != provenance:
        raise ValueError("checkpoint and sidecar provenance differ")
    rng = checkpoint["rng"]
    if set(rng) != {"cpu", "cuda"} or not isinstance(rng["cuda"], list) or len(rng["cuda"]) != 1:
        raise ValueError("one UUID-visible CUDA RNG state and the full CPU RNG state are required")
    for state in (rng["cpu"], *rng["cuda"]):
        if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8 or state.ndim != 1 or not state.numel():
            raise ValueError("invalid RNG tensor")
    return {"sha256": object_hash(rng), "cpu_sha256": object_hash(rng["cpu"]),
            "cuda_sha256": [object_hash(state) for state in rng["cuda"]]}


def compare_repeats(job, gpu):
    from generic_verify import provenance_identity
    folder = ROOT / job["out_dir"]
    manifest = gate_manifest_evidence()
    expected = {**runtime_environment(), **source_identity(), "hostname": socket.gethostname(),
                "cuda_visible_devices": gpu["uuid"], "gpu": gpu["name"],
                "cublas_workspace_config": ":4096:8", "strict_determinism": True,
                "manifest_sha256": manifest["sha256"],
                "init_checkpoint_sha256": None}
    configurations = {name: expected_config(command) for name, command in commands(job)}
    results = {}
    for arch in ("mp_full", *VARIANTS.values()):
        names = (arch + "_a", arch + "_b")
        row = {"passed": False}
        try:
            a, b = [json.loads((folder / key / "completed.json").read_text()) for key in names]
            provenance = [json.loads((folder / key / "provenance.json").read_text()) for key in names]
            row["provenance"] = dict(zip(names, provenance))
            histories = [json.loads((folder / key / "loss_history.json").read_text()) for key in names]
            keys = ("step", "loss", "spec_loss", "si_snr_loss", "mrstft_loss", "grad_norm", "update_applied")
            history_equal = (len(histories[0]) == len(histories[1]) == 10
                and all(all(key in x and key in y and x[key] == y[key] for key in keys)
                        and x.get("input_sha256") == y.get("input_sha256")
                        and x["step"] == index and x["update_applied"] is True
                        and (index not in (0, 1, 9) or bool(x.get("input_sha256")))
                        for index, (x, y) in enumerate(zip(*histories))))
            rng = [rng_evidence(folder / name / "model.pt", prov) for name, prov in zip(names, provenance)]
            row.update({"initial_equal": a["initial_state_sha256"] == b["initial_state_sha256"],
                "final_equal": a["model_sha256"] == b["model_sha256"], "history_equal": history_equal,
                "optimizer_equal": a["optimizer_sha256"] == b["optimizer_sha256"],
                "rng_equal": a["rng_sha256"] == b["rng_sha256"] == rng[0]["sha256"] == rng[1]["sha256"],
                "rng": dict(zip(names, rng)),
                "provenance_equal": provenance_identity(*provenance, expected_device="cuda"),
                "provenance_expected": all(all(prov.get(key) == value for key, value in expected.items())
                    and prov["args"] == configurations[name] for name, prov in zip(names, provenance)),
                "parameters_changed": a["parameters_changed"] is True and b["parameters_changed"] is True,
                "steps_equal": a["steps"] == b["steps"] == 10, "steps": [a["steps"], b["steps"]]})
            row["passed"] = all(row[key] for key in ("initial_equal", "final_equal", "history_equal",
                "optimizer_equal", "rng_equal", "provenance_equal", "provenance_expected", "parameters_changed", "steps_equal"))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            row["error"] = str(error)
        results[arch] = row
    report = {"architectures": results, "passed": all(row["passed"] for row in results.values()),
              "hostname": socket.gethostname(), "gpu": gpu["index"], "gpu_uuid": gpu["uuid"],
              "manifest": manifest,
              "provenance": expected, "rng_scope": "full CPU and all visible CUDA generator states",
              "scope": "determinism/GPU smoke only: 12 rows cycled, first 10 steps per architecture, "
                       "same GPU and current frozen source/environment; not a formal result or proof of full-run "
                       "exactness or historical unique cause"}
    write_json(folder / "gate_result.json", report)
    if not report["passed"]:
        raise RuntimeError(f"Strict GPU repeat gate failed: {report}")


def worker(job_path, gpu, controller_pid=None):
    job = json.loads(Path(job_path).read_text())
    target = QUEUE / (job["tag"] + "_worker.json")
    gpu_lock_path(gpu)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
           "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": str(job["seed"]),
           "PYTHONPATH": str(SOURCE / "src"), "PYTHONUNBUFFERED": "1"}
    child = None
    status = {"status": "failed", "gpu_uuid": gpu, "hostname": socket.gethostname()}
    with termination_signals():
        try:
            require_cpu_prerequisite()
            if job["kind"] == "audit":
                gate_manifest_evidence()
            for phase, command in commands(job):
                if controller_pid is not None and os.getppid() != controller_pid:
                    raise QueueTerminated("controller exited; stopping only this worker's children")
                if job["kind"] != "audit" and prerequisite("data_verification.json").get("passed") is not True:
                    raise RuntimeError("full-data verification must pass on this host before every formal phase")
                card = gpu_by_uuid(gpu_snapshot(), gpu)
                if card is None or not free_gpu(card):
                    raise RuntimeError(f"GPU {gpu} became busy or disappeared before {phase}; no automatic retry")
                status.pop("pid", None)
                status.update({"phase": phase, "status": "running", "gpu": card["index"], "updated_at": timestamp(), "command": command})
                write_json(target, status)
                with (QUEUE / (job["tag"] + "_" + phase + ".log")).open("w") as log:
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    status["pid"] = child.pid
                    write_json(target, status)
                    while child.poll() is None:
                        if controller_pid is not None and os.getppid() != controller_pid:
                            raise QueueTerminated("controller exited; stopping only this worker's children")
                        card = gpu_by_uuid(gpu_snapshot(), gpu)
                        if card is None:
                            raise RuntimeError(f"GPU {gpu} disappeared during {phase}")
                        foreign = foreign_pids(card, child)
                        if foreign:
                            raise RuntimeError(f"GPU conflict with foreign compute PIDs {foreign}; only our child will be stopped; no automatic retry")
                        time.sleep(10)
                    if child.returncode:
                        raise RuntimeError(f"{phase} exited {child.returncode}; see {job['tag']}_{phase}.log; no automatic retry")
                    stop_owned_process(child)
                    child = None
            if job["kind"] == "audit":
                compare_repeats(job, card)
            status.update({"status": "complete", "phase": "complete"})
        except (Exception, KeyboardInterrupt) as error:
            status.update({"status": "failed", "error": str(error) or type(error).__name__})
        finally:
            try:
                if child is not None:
                    stop_owned_process(child)
            except (OSError, subprocess.TimeoutExpired) as error:
                status.update({"status": "failed", "error": f"child cleanup failed: {error}"})
                raise
            finally:
                status["updated_at"] = timestamp()
                write_json(target, status)
    return 0 if status["status"] == "complete" else 1


def publish(state):
    state["updated_at"] = timestamp()
    write_json(QUEUE / "state.json", state)
    result = subprocess.run([PYTHON, str(SOURCE / "generic_report.py"), "--root", str(ROOT), "--queue-dir", str(QUEUE)], capture_output=True, text=True)
    if result.returncode:
        (QUEUE / "report_error.log").write_text(result.stderr)


def supervise(max_parallel):
    if max_parallel < 1:
        raise ValueError("max_parallel must be positive")
    QUEUE.mkdir(parents=True, exist_ok=True)
    lock = (QUEUE / "controller.lock").open("w")
    running, free_since = {}, {}
    state = None
    with termination_signals():
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (QUEUE / "state.json").exists():
                raise RuntimeError("Existing queue state must be reviewed rather than silently restarted")
            cpu_result = require_cpu_prerequisite()
            state = {"status": "waiting_for_free_gpu", "hostname": socket.gethostname(),
                     "started_at": timestamp(), "jobs": build_jobs(), "max_parallel": max_parallel,
                     "cpu_prerequisite": cpu_result}
            while True:
                snapshot = gpu_snapshot()
                visible = {card["uuid"] for card in snapshot}
                free_since = {uuid: since for uuid, since in free_since.items() if uuid in visible}
                state["gpu_snapshot"] = snapshot
                state["data_verification"] = prerequisite("data_verification.json")
                for tag, process_info in list(running.items()):
                    process, gpu_lock, job = process_info
                    report_path = QUEUE / (tag + "_worker.json")
                    if report_path.exists():
                        job.update(json.loads(report_path.read_text()))
                    progress_path = ROOT / job["out_dir"] / "progress.json"
                    if job["kind"] == "audit" and job.get("phase"):
                        progress_path = ROOT / job["out_dir"] / job["phase"] / "progress.json"
                    if progress_path.exists():
                        job["progress"] = json.loads(progress_path.read_text())
                    if process.poll() is not None:
                        job["status"] = "complete" if process.returncode == 0 and job.get("status") == "complete" else "failed"
                        stop_owned_process(process, timeout=45)
                        gpu_lock.close()
                        del running[tag]
                by_tag = {job["tag"]: job for job in state["jobs"]}
                for job in state["jobs"]:
                    if job["status"] == "pending" and any(by_tag[dep]["status"] in ("failed", "blocked") for dep in job["depends"]):
                        job["status"] = "blocked"
                for card in snapshot:
                    uuid = card["uuid"]
                    if not free_gpu(card):
                        free_since.pop(uuid, None)
                        continue
                    if any(job["gpu_uuid"] == uuid for _, _, job in running.values()):
                        continue
                    free_since.setdefault(uuid, time.monotonic())
                    if time.monotonic() - free_since[uuid] < 30 or len(running) >= max_parallel:
                        continue
                    ready = next((job for job in state["jobs"] if job["status"] == "pending"
                        and all(by_tag[dep]["status"] == "complete" for dep in job["depends"])
                        and (job["kind"] == "audit" or state["data_verification"].get("passed") is True)), None)
                    if ready is None:
                        continue
                    gpu_lock = gpu_lock_path(uuid).open("a")
                    acquired = False
                    try:
                        try:
                            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            free_since.pop(uuid, None)
                            continue
                        current = gpu_by_uuid(gpu_snapshot(), uuid)
                        if current is None or not free_gpu(current):
                            free_since.pop(uuid, None)
                            continue
                        ready.update({"status": "running", "gpu": current["index"], "gpu_uuid": uuid, "started_at": timestamp()})
                        path = QUEUE / (ready["tag"] + "_job.json")
                        write_json(path, ready)
                        with (QUEUE / (ready["tag"] + "_worker.log")).open("w") as log:
                            process = subprocess.Popen([PYTHON, "-u", str(Path(__file__)), "--worker", str(path),
                                "--gpu", uuid, "--controller-pid", str(os.getpid())], cwd=ROOT, stdout=log,
                                stderr=subprocess.STDOUT, pass_fds=(gpu_lock.fileno(),), start_new_session=True)
                            ready["worker_pid"] = process.pid
                            running[ready["tag"]] = (process, gpu_lock, ready)
                            acquired = True
                        free_since.pop(uuid, None)
                    finally:
                        if not acquired:
                            gpu_lock.close()
                terminal = all(job["status"] in ("complete", "failed", "blocked") for job in state["jobs"])
                state["status"] = ("complete" if all(j["status"] == "complete" for j in state["jobs"]) else "needs_attention") if terminal else ("running" if running else "waiting_for_free_gpu")
                publish(state)
                if terminal:
                    break
                time.sleep(30)
        except BaseException as error:
            if state is not None:
                state.update({"status": "interrupted" if isinstance(error, (QueueTerminated, KeyboardInterrupt)) else "needs_attention",
                              "error": str(error) or type(error).__name__})
            raise
        finally:
            for process, gpu_lock, job in running.values():
                try:
                    stop_owned_process(process, timeout=45)
                    job.update({"status": "failed", "error": "controller stopped; own worker and child groups terminated"})
                except (OSError, subprocess.TimeoutExpired) as error:
                    if state is not None:
                        state.setdefault("cleanup_errors", []).append(str(error))
                finally:
                    gpu_lock.close()
            lock.close()
            if state is not None:
                state["updated_at"] = timestamp()
                write_json(QUEUE / "state.json", state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker")
    p.add_argument("--gpu", help="physical GPU UUID; indices are display-only")
    p.add_argument("--controller-pid", type=int)
    p.add_argument("--max-parallel", type=int, default=4)
    args = p.parse_args()
    if args.worker:
        if not args.gpu:
            p.error("--worker requires --gpu GPU-UUID")
        raise SystemExit(worker(args.worker, args.gpu, args.controller_pid))
    supervise(args.max_parallel)


if __name__ == "__main__":
    main()
