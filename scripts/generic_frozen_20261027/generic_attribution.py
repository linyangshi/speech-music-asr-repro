"""One finite result-dependent successor pair; never touches predecessor jobs."""
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import generic_aligned as campaign
import generic_queue as queue
import generic_report as metrics
from generic_pair_metrics import audit, compare
from generic_attribution_records import publish_records


SOURCE = Path(__file__).resolve().parent
ROOT = queue.ROOT
QUEUE = ROOT / "runs/generic_attribution_20261024"
WAIT = ROOT / "runs/generic_attribution_wait_20261024"
PREDECESSOR = ROOT / "runs/generic_aligned_20261024"
EXPECTED_PREDECESSOR_SHA = "b1418003e8de76b705bf975931121c5f14dfed66212e69095b000579bd198152"
BASE_PROTOCOL = {
    **campaign.PROTOCOL, "schema_version": 2,
    "variants": {"ordinary": "unresolved", "harmonic": "unresolved"},
    "predecessor": str(PREDECESSOR), "music_weight": .02,
    "mechanism": "fixed context channel zero predicts music share; sigmoid gates context; no new parameters",
    "music_target": "|mix_spec-clean_spec|^2 / (|mix_spec-clean_spec|^2+|clean_spec|^2); train only",
    "silence_rule": "ignore bins <= per-item maximum total source power*1e-6+1e-12",
    "selected_injection": None,
    "selection_rule": "lowest verified ordinary Dev WER across completed mid/late; ties late; common position for both",
    "paired_comparisons": ["harmonic minus ordinary"],
    "stop": "one ordinary/harmonic pair only; any failed predecessor, gate or task blocks downstream",
    "interpretation": "Dev-only exploratory optimization; no guaranteed harmonic advantage or confirmatory test claim",
    "waiting_timeout_hours": 18,
}
ORIGINAL_TRAINING_COMMAND = campaign.training_command
ORIGINAL_COMPARE_PAIR = campaign.compare_pair


def compare_pair(a_path, b_path, device):
    report = ORIGINAL_COMPARE_PAIR(a_path, b_path, device)
    histories = [campaign.read_json(Path(path) / "loss_history.json") for path in (a_path, b_path)]
    report["checks"]["music_loss_equal_finite"] = all(
        math.isfinite(a["music_loss"]) and a["music_loss"] == b["music_loss"]
        for a, b in zip(*histories))
    report["checks"]["music_projection_updated"] = all(h[0]["music_parameter_max_update"] > 0 for h in histories)
    report["passed"] = all(report["checks"].values())
    return report


def select_injection(rows):
    expected = {"ordinary_late", "harmonic_late", "ordinary_mid", "harmonic_mid"}
    if len(rows) != 4 or {r["variant"] for r in rows} != expected:
        raise ValueError("All four distinct predecessor results are required")
    values = {}
    for row in rows:
        verified = row.get("verified")
        if row["status"] != "complete" or not verified or not row.get("dev"):
            raise ValueError("Predecessor result is incomplete or unaudited")
        if verified["overall"]["words"] <= 0:
            raise ValueError("Invalid reference word count")
        wer = verified["overall"]["wer_pct"]
        if not math.isfinite(wer) or wer < 0:
            raise ValueError("Invalid predecessor WER")
        values[row["variant"]] = wer
    depth = min(("late", "mid"), key=lambda d: (values["ordinary_" + d], d != "late"))
    return {"selected_injection": depth, "all_predecessor_dev_wer_pct": values,
            "ordinary_selection_wer_pct": values["ordinary_" + depth],
            "harmonic_minus_ordinary_pp": values["harmonic_" + depth] - values["ordinary_" + depth],
            "rule": BASE_PROTOCOL["selection_rule"]}


def check_predecessor():
    state = campaign.read_json(PREDECESSOR / "state.json")
    summary = campaign.read_json(PREDECESSOR / "summary.json")
    protocol = campaign.read_json(PREDECESSOR / "protocol.json")
    if state.get("status") != "complete" or not state.get("jobs") or any(j["status"] != "complete" for j in state["jobs"]):
        raise RuntimeError("All predecessor jobs must finish normally")
    if protocol.get("source_bundle_sha256") != EXPECTED_PREDECESSOR_SHA or summary.get("test_evaluated") is not False:
        raise RuntimeError("Predecessor frozen source/protocol changed")
    selection = select_injection(summary["results"])
    for row in summary["results"]:
        actual = audit(PREDECESSOR / (row["tag"] + "_dev_words"))
        # Full CSV re-audit prevents selection from unaudited or stale summary values.
        saved = {k: v for k, v in actual.items() if k != "items"}
        if saved != row["verified"]:
            raise RuntimeError("Predecessor CSV and summary disagree")
    if campaign.read_json(campaign.OLD / "state.json").get("status") != "cancelled_by_user":
        raise RuntimeError("Cancelled multi-seed queue must remain cancelled")
    if queue.file_hash(ROOT / campaign.PARENT) != campaign.PARENT_SHA:
        raise RuntimeError("Shared original parent changed")
    return {"passed": True, "checked_at": queue.timestamp(), **selection,
            "state_sha256": queue.file_hash(PREDECESSOR / "state.json"),
            "summary_sha256": queue.file_hash(PREDECESSOR / "summary.json"),
            "parent_sha256": campaign.PARENT_SHA}


def training_command(arch, out, **kwargs):
    return ORIGINAL_TRAINING_COMMAND(arch, out, **kwargs) + ["--music-weight", "0.02"]


def publish(state):
    state["updated_at"] = queue.timestamp()
    queue.write_json(QUEUE / "state.json", state)
    rows = []
    for job in state["jobs"]:
        if job["kind"] == "audit":
            continue
        folder = Path(job["out_dir"] + "_dev_words")
        raw = campaign.read_json(folder / "summary.json")
        verified = campaign.read_json(folder / "verified_metrics.json")
        rows.append({"tag": job["tag"], "variant": job["variant"], "status": job["status"],
                     "dev": metrics.normalize_words(raw, 2163) if raw else None,
                     "verified": {k: v for k, v in verified.items() if k != "items"} if verified else None})
    by_name = {row["variant"]: row["verified"] for row in rows}
    comparisons = {}
    if by_name.get("ordinary") and by_name.get("harmonic"):
        comparisons["harmonic minus ordinary"] = compare(by_name["harmonic"], by_name["ordinary"])
    summary = {"updated_at": state["updated_at"], "status": state["status"], "results": rows,
               "comparisons": comparisons, "test_evaluated": False}
    queue.write_json(QUEUE / "summary.json", summary)
    snapshot = campaign.make_snapshot(state, summary)
    queue.write_json(QUEUE / "evidence/latest_snapshot.json", snapshot)
    publish_records(snapshot, ROOT.parent / "speech_daily_report", server=True)


def configure(selection):
    depth = selection["selected_injection"]
    if depth not in ("late", "mid"):
        raise ValueError("Resolved shared position required")
    variants = {name: "phase_attributed_" + name + "_" + depth for name in ("ordinary", "harmonic")}
    campaign.QUEUE, campaign.SOURCE = QUEUE, SOURCE
    campaign.PREDECESSOR = PREDECESSOR
    campaign.VARIANTS = variants
    campaign.PROTOCOL = {**BASE_PROTOCOL, "variants": variants, "selected_injection": depth, "selection_evidence": selection}
    campaign.check_predecessor = check_predecessor
    campaign.training_command = training_command
    campaign.compare_pair = compare_pair
    campaign.__file__ = __file__
    queue.QUEUE, queue.SOURCE, queue.__file__ = QUEUE, SOURCE, __file__
    queue.build_jobs, queue.commands = campaign.build_jobs, campaign.commands
    queue.compare_repeats, queue.publish = campaign.compare_repeats, publish


def waiting_snapshot(status, error=None):
    protocol = {**BASE_PROTOCOL, **queue.source_identity()}
    state = {"status": status, "jobs": [], "error": error}
    snapshot = {"captured_at": queue.timestamp(), "protocol": protocol, "state": state, "runs": {}, "gates": {},
                "summary": {"status": status, "test_evaluated": False, "results": [
                    {"tag": "generic_" + name + "_s3407", "variant": name, "status": "waiting_predecessor", "dev": None}
                    for name in ("ordinary", "harmonic")]}}
    queue.write_json(WAIT / "evidence/latest_snapshot.json", snapshot)
    publish_records(snapshot, ROOT.parent / "speech_daily_report", server=True)


def follow():
    WAIT.mkdir(exist_ok=True)
    (WAIT / "evidence").mkdir(exist_ok=True)
    lock = (WAIT / "follow.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (WAIT / "registered.json").exists() or QUEUE.exists():
        raise RuntimeError("Existing successor registration must not be duplicated")
    identity = queue.source_identity()
    queue.write_json(WAIT / "registered.json", {**BASE_PROTOCOL, **identity, "pid": queue.os.getpid(), "registered_at": queue.timestamp()})
    queue.write_json(WAIT / "state.json", {"status": "waiting_predecessor", "pid": queue.os.getpid(), "started_at": queue.timestamp()})
    waiting_snapshot("waiting_predecessor")
    started = time.monotonic()
    try:
        while time.monotonic() - started < 18 * 3600:
            state = campaign.read_json(PREDECESSOR / "state.json")
            if state.get("status") in ("needs_attention", "interrupted", "cancelled_by_user"):
                raise RuntimeError("Predecessor stopped: " + state["status"])
            if state.get("status") == "complete":
                break
            time.sleep(60)
        else:
            raise TimeoutError("Finite 18-hour predecessor wait expired; no training launched")
        if queue.source_identity() != identity:
            raise RuntimeError("Successor source changed after registration")
        selection = check_predecessor()
        queue.write_json(WAIT / "evidence/selection.json", selection)
        configure(selection)
        env = {**queue.os.environ, "PYTHONPATH": str(SOURCE / "src"), "CUDA_VISIBLE_DEVICES": "",
               "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
        with (WAIT / "evidence/unit_tests.log").open("x") as log:
            subprocess.run([sys.executable, "-m", "unittest", "test_generic_attribution", "test_generic_attribution_protocol"],
                           cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        campaign.prepare()
        campaign.launch()
        queue.write_json(WAIT / "state.json", {"status": "launched", "updated_at": queue.timestamp(), "selection": selection,
                                               "launch": campaign.read_json(QUEUE / "launch.json")})
    except BaseException as error:
        queue.write_json(WAIT / "state.json", {"status": "needs_attention", "updated_at": queue.timestamp(), "error": str(error)})
        waiting_snapshot("needs_attention", str(error))
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["--follow"]:
        follow()
    else:
        resolved = campaign.read_json(QUEUE / "protocol.json")
        configure(resolved["selection_evidence"])
        queue.main()
