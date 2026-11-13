"""One bounded four-condition campaign using the existing gated supervisor."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import generic_aligned as base
import generic_queue as queue
from generic_pair_metrics import audit, compare
from generic_refinement_records import publish_records
from generic_refinement_units import ARCHITECTURES
from generic_tuning import compare_pair


SOURCE = Path(__file__).resolve().parent
ROOT = queue.ROOT
QUEUE = ROOT / "runs/generic_refinement_20261024"
PREDECESSOR = ROOT / "runs/generic_attribution_20261024"
VARIANTS = {arch.removeprefix("phase_refined_"): arch for arch in ARCHITECTURES}
PAIRS = (("harmonic_contrast", "ordinary_contrast"),
         ("harmonic_persistent", "ordinary_persistent"),
         ("ordinary_persistent", "ordinary_contrast"),
         ("harmonic_persistent", "harmonic_contrast"))
PROTOCOL = {**base.PROTOCOL, "variants": VARIANTS, "predecessor": str(PREDECESSOR),
            "masks": "unchanged hard harmonic or ordinary triangular; exactly the same processing in both",
            "injection": "after residual block3, one unchanged FiLM; no attribution supervision",
            "context_power": "power/(replicate-padded 31-bin frequency mean + frame power mean*0.001 + 1e-8), clip max20",
            "persistence": "E*(0.5+0.5*min(E,avg9(E))/(max(E,avg9(E))+1e-8)); replicate temporal boundaries",
            "paired_comparisons": [a + " vs " + b for a, b in PAIRS],
            "selection": "Dev exploratory only; fixed final3000-step endpoints. No Test; no guaranteed improvement.",
            "success_criteria": "matched harmonic lower than ordinary; and harmonic lower than previous aligned_mid20.0721%",
            "stop": "four tasks plus fixed repeatability/workload gates, or first failure; no auto expansion",
            "rationale": "attribution20.3601% did not improve aligned_mid20.0721%; refine spectral evidence without changing loss"}


def check_predecessor():
    for name, expected in (("generic_aligned_20261024", 4), ("generic_attribution_20261024", 2)):
        folder = ROOT / "runs" / name
        state, summary = [base.read_json(folder / file) for file in ("state.json", "summary.json")]
        if state.get("status") != "complete" or any(j["status"] != "complete" for j in state.get("jobs", [])):
            raise RuntimeError("Prior campaign incomplete: " + name)
        if summary.get("test_evaluated") is not False or len(summary.get("results", [])) != expected:
            raise RuntimeError("Prior summary mismatched: " + name)
        for row in summary["results"]:
            verified = audit(folder / (row["tag"] + "_dev_words"))
            if verified["overall"] != row["verified"]["overall"] or not verified["passed"]:
                raise RuntimeError("Predecessor CSV disagrees with its published result")
    if base.read_json(base.OLD / "state.json").get("status") != "cancelled_by_user":
        raise RuntimeError("Cancelled multi-seed queue state changed")
    if queue.file_hash(ROOT / base.PARENT) != base.PARENT_SHA:
        raise RuntimeError("Original shared stage1 parent changed")
    return {"passed": True, "checked_at": queue.timestamp(), "parent_sha256": base.PARENT_SHA,
            "summary_sha256": queue.file_hash(PREDECESSOR / "summary.json"), "predecessor_csv_reaudited": True}


def wait_for_idle(gpu, *, snapshot=None, clock=time.monotonic, sleep=time.sleep,
                  stable_seconds=30, timeout_seconds=180):
    snapshot = snapshot or queue.gpu_snapshot
    started, idle_since = clock(), None
    while clock() - started < timeout_seconds:
        card = queue.gpu_by_uuid(snapshot(), gpu)
        if card is None or card["pids"]:
            raise RuntimeError("GPU disappeared or foreign compute process present; no automatic retry")
        if queue.free_gpu(card):
            idle_since = clock() if idle_since is None else idle_since
            if clock() - idle_since >= stable_seconds:
                return card
        else:
            idle_since = None
        sleep(2)
    raise TimeoutError("Original idle thresholds not met continuously for30s within180s")


def commands(job):
    for phase, command in base.commands(job):
        card = wait_for_idle(job["gpu_uuid"])
        queue.write_json(QUEUE / "evidence" / (job["tag"] + "_" + phase + "_idle.json"),
                         {"checked_at": queue.timestamp(), "stable_seconds": 30, "card": card})
        yield phase, command


def publish(state, *, save_state=True):
    state["updated_at"] = queue.timestamp()
    if save_state:
        queue.write_json(QUEUE / "state.json", state)
    rows = []
    for job in state["jobs"]:
        if job["kind"] == "audit":
            continue
        folder = Path(job["out_dir"] + "_dev_words")
        raw = base.read_json(folder / "summary.json")
        verified = base.read_json(folder / "verified_metrics.json")
        rows.append({"tag": job["tag"], "variant": job["variant"], "status": job["status"],
                     "dev": base.metrics.normalize_words(raw, 2163) if raw and verified else None,
                     "verified": {k: v for k, v in verified.items() if k != "items"} if verified else None})
    by_name = {row["variant"]: row["verified"] for row in rows}
    comparisons = {a + " minus " + b: compare(by_name[a], by_name[b])
                   for a, b in PAIRS if by_name[a] and by_name[b]}
    summary = {"updated_at": state["updated_at"], "status": state["status"], "results": rows,
               "comparisons": comparisons, "test_evaluated": False}
    queue.write_json(QUEUE / "summary.json", summary)
    snapshot = base.make_snapshot(state, summary)
    queue.write_json(QUEUE / "evidence/latest_snapshot.json", snapshot)
    publish_records(snapshot, ROOT.parent / "speech_daily_report", server=True)


def prepare():
    predecessor = check_predecessor()
    QUEUE.mkdir(exist_ok=False)
    evidence = QUEUE / "evidence"
    evidence.mkdir()
    queue.write_json(evidence / "predecessor.json", predecessor)
    queue.write_json(QUEUE / "protocol.json", {**PROTOCOL, **queue.source_identity(), "created_at": queue.timestamp()})
    publish({"status": "preparing_prerequisites", "jobs": base.build_jobs()}, save_state=False)
    env = {**os.environ, "PYTHONPATH": str(SOURCE / "src"), "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    for name in ("test_generic_refinement", "test_generic_refinement_protocol", "test_generic_aligned",
                 "test_generic_aligned_protocol", "test_context_controls", "test_generic_deterministic_stft"):
        with (evidence / (name + ".log")).open("x") as log:
            subprocess.run([sys.executable, "-m", "unittest", name], cwd=SOURCE, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run([sys.executable, str(SOURCE / "generic_data_verify.py"), "--root", str(ROOT),
                    "--verify", str(base.OLD / "evidence/data_inventory.json"),
                    "--out", str(evidence / "data_verification.json")], cwd=ROOT, check=True)
    queue.gate_manifest_evidence()
    results, provenance = {}, []
    for arch in VARIANTS.values():
        paths = [QUEUE / "cpu_repeat" / (arch + "_" + suffix) for suffix in ("a", "b")]
        for path in paths:
            path.parent.mkdir(exist_ok=True)
            with (path.parent / (path.name + ".log")).open("x") as log:
                subprocess.run(base.training_command(arch, path, device="cpu", steps=10, audit=True),
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        results[arch] = compare_pair(*paths, "cpu")
        provenance.append(base.read_json(paths[0] / "provenance.json"))
    gate = {"passed": all(v["passed"] for v in results.values()),
            "provenance_equal": all(v["checks"]["provenance_equal"] for v in results.values()),
            "hostname": socket.gethostname(), "architectures": results,
            "source_bundle_sha256": queue.source_identity()["source_bundle_sha256"],
            "cross_variant_initial_equal": len({p["initial_state_sha256"] for p in provenance}) == 1,
            "cross_variant_shared_parent_equal": {p["shared_backbone_sha256"] for p in provenance} == {
                "2803c10d66907d583ed362ca51b2c7484e75271a812e008ecbf6a2dda53e4967"}}
    gate["passed"] &= gate["cross_variant_initial_equal"] and gate["cross_variant_shared_parent_equal"]
    queue.write_json(evidence / "cpu_repeat_result.json", gate)
    if not gate["passed"]:
        raise RuntimeError("CPU reproducibility or shared initialization failed")


base.QUEUE = queue.QUEUE = QUEUE
base.SOURCE = queue.SOURCE = SOURCE
base.VARIANTS = VARIANTS
base.PROTOCOL = PROTOCOL
queue.__file__ = __file__
queue.build_jobs = base.build_jobs
queue.commands = commands
queue.compare_repeats = base.compare_repeats
queue.publish = publish


def main():
    if sys.argv[1:] == ["--start"]:
        if QUEUE.exists():
            raise RuntimeError("Existing campaign must not be duplicated or overwritten")
        try:
            prepare()
            queue.supervise(1)
        except BaseException as error:
            if QUEUE.exists():
                state = base.read_json(QUEUE / "state.json") or {"jobs": base.build_jobs()}
                state.update(status="needs_attention", error=str(error) or type(error).__name__)
                publish(state)
            raise
    else:
        queue.main()


if __name__ == "__main__":
    main()
