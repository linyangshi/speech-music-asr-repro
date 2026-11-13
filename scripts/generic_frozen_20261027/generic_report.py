"""Refresh queue-local summaries and the managed section of a fixed-date daily.

All WERs in this module are percentages, recomputed from word error counts.
Only standard-library modules are used; importing this file never starts a job.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile


REPORT_DATE = "2026-10-23"
DEFAULT_DAILY_DIR = "/home/linyangshi/speech_daily_report"
SEEDS = (3407, 2026, 42)
VARIANTS = ("baseline", "harmonic", "full", "linear", "shuffled", "ordinary")
SNRS = (-5, 0, 5, 10)
EXPECTED_ITEMS = {"dev": 2163, "test": 2096}
FIXED_BASELINE_WER = 25.84
DAILY_BEGIN = "<!-- generic_report:2026-10-23:begin -->"
DAILY_END = "<!-- generic_report:2026-10-23:end -->"
PAIRS = (("baseline", "harmonic"), ("baseline", "full"),
         ("linear", "harmonic"), ("shuffled", "harmonic"),
         ("ordinary", "harmonic"))
# Fixed snapshots of the original manuscript tables, never queue measurements.
HISTORICAL_REFERENCES = (
    {"title": "Original best main table", "status": "historical_single_seed",
     "columns": ["Historical method", "Dev WER %", "Test WER %", "RWR mix %", "SI-SNRi dB"],
     "rows": [
         ["Clean speech", "not reported", "3.50", "not applicable", "not applicable"],
         ["Mixture", "not reported", "36.17", "0.00", "0.00"],
         ["Conv-TasNet from scratch", "not reported", "25.84", "28.57", "not reported"],
         ["TF-GridNet-style lite", "23.91", "23.30", "35.59", "4.71"],
         ["Implicit phase backbone from scratch", "23.18", "22.31", "38.33", "6.29"],
         ["baselinewarm (two-stage backbone)", "not reported", "20.24", "44.05", "7.48"],
         ["Full MP-style baseline", "22.74", "22.45", "37.94", "5.25"],
         ["Full backbone with proposed modules", "20.64", "20.14", "44.32", "5.71"],
         ["full (proposed lite)", "20.74", "19.86", "45.10", "7.49"]]},
    {"title": "Original best lite ablation table", "status": "historical_single_seed",
     "columns": ["Historical configuration", "From-scratch test WER %", "Two-stage test WER %",
                 "Two-stage SI-SNRi dB"],
     "rows": [["baselinewarm / implicit phase backbone", "22.31", "20.24", "7.48"],
              ["H (harmonic)", "21.41", "19.94", "7.51"],
              ["H + speech preservation", "24.76", "19.90", "7.51"],
              ["full (H + preservation + residual)", "25.18", "19.86", "7.49"]]},
)


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a finite number")
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def _count(value):
    value = _finite(value)
    if value < 0 or int(value) != value:
        raise ValueError("Expected a nonnegative integer count")
    return int(value)


def _snr(value):
    if isinstance(value, bool):
        raise ValueError("Invalid SNR")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Invalid SNR")
    return number


def _exact_filter(value):
    try:
        parts = value.split(",") if isinstance(value, str) else value
        if not isinstance(parts, (tuple, list)):
            return False
        numbers = [_snr(part) for part in parts]
        return len(numbers) == len(SNRS) and set(numbers) == set(SNRS)
    except (ValueError, TypeError):
        return False


def _snr_groups(value):
    if not isinstance(value, dict):
        raise ValueError("Missing by_snr evidence")
    result = {}
    for key, group in value.items():
        number = _snr(key)
        if number in result:
            raise ValueError("Duplicate numeric SNR keys")
        result[number] = group
    if not set(SNRS).issubset(result):
        raise ValueError("Missing one or more of -5/0/5/10 dB")
    return result


def _selected_items(summary, groups, csv_path=None):
    """Do not pass an all-SNR sample count off as a four-SNR count."""
    counts = [groups[s].get("num_items") if isinstance(groups[s], dict)
              else None for s in SNRS]
    total = summary.get("num_items")
    if all(value is not None for value in counts):
        selected = sum(_count(value) for value in counts)
        if set(groups) == set(SNRS) and total is not None and _count(total) != selected:
            raise ValueError("num_items disagrees with by_snr counts")
        return selected
    if any(value is not None for value in counts):
        raise ValueError("Incomplete per-SNR sample counts")
    if set(groups) == set(SNRS):
        return _count(total)
    if csv_path is not None and Path(csv_path).is_file():
        with Path(csv_path).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if total is not None and len(rows) != _count(total):
            raise ValueError("num_items disagrees with per_utterance.csv")
        return sum(_snr(row["snr_db"]) in SNRS for row in rows)
    raise ValueError("Cannot verify selected sample count for an all-SNR summary")


def _word_counts(value):
    if not isinstance(value, dict):
        raise ValueError("Missing word error counts; sentence-WER averages are not accepted")
    errors, words = _count(value.get("errors")), _count(value.get("words"))
    if words == 0:
        raise ValueError("Word denominator must be positive")
    return {"errors": errors, "words": words, "wer_pct": 100.0 * errors / words}


def normalize_words(summary, expected_items, csv_path=None):
    """Validate four-SNR corpus WER, filtering broad summaries by token counts."""
    groups = _snr_groups(summary.get("by_snr"))
    selected = _selected_items(summary, groups, csv_path)
    if selected != expected_items:
        raise ValueError(f"Expected {expected_items} samples, got {selected}")
    by_snr = {}
    for snr in SNRS:
        group = groups[snr]
        if not isinstance(group, dict):
            raise ValueError("Missing per-SNR word counts")
        by_snr[str(snr)] = {mode: _word_counts(group.get(mode))
                            for mode in ("mixed", "enhanced")}
        if by_snr[str(snr)]["mixed"]["words"] != by_snr[str(snr)]["enhanced"]["words"]:
            raise ValueError("Mixed/enhanced reference word counts differ")
    overall = {}
    for mode in ("mixed", "enhanced"):
        counts = {key: sum(group[mode][key] for group in by_snr.values())
                  for key in ("errors", "words")}
        overall[mode] = _word_counts(counts)
        if _exact_filter(summary.get("keep_snrs")) and set(groups) == set(SNRS):
            saved_overall = summary.get("overall")
            if saved_overall is not None and not isinstance(saved_overall, dict):
                raise ValueError("Invalid overall word counts")
            saved = (saved_overall or {}).get(mode)
            if saved is not None:
                saved = _word_counts(saved)
                if any(saved[key] != counts[key] for key in ("errors", "words")):
                    raise ValueError("Overall counts disagree with four-SNR counts")
    mixed = overall["mixed"]["wer_pct"]
    enhanced = overall["enhanced"]["wer_pct"]
    return {"num_items": selected, "snrs": list(SNRS), "overall": overall,
            "by_snr": by_snr, "wer_pct": enhanced, "mixture_wer_pct": mixed,
            "relative_reduction_vs_mixture_pct":
                100.0 * (mixed - enhanced) / mixed if mixed else None,
            "relative_reduction_vs_25_84_pct":
                100.0 * (FIXED_BASELINE_WER - enhanced) / FIXED_BASELINE_WER,
            "aggregation": "sum(errors) / sum(words), selected SNRs only",
            "filter_evidence": "exact keep_snrs + by_snr counts"
                if _exact_filter(summary.get("keep_snrs")) else "by_snr counts"}


def normalize_quality(summary, expected_items=2096, csv_path=None):
    raw = summary.get("by_snr")
    if raw is None:
        raw = summary.get("by_snr_si_snri")
    groups = _snr_groups(raw)
    selected = _selected_items(summary, groups, csv_path)
    if selected != expected_items:
        raise ValueError(f"Expected {expected_items} quality samples, got {selected}")
    by_snr = {}
    for snr in SNRS:
        value = groups[snr]
        if isinstance(value, dict):
            value = value.get("si_snri", value.get("overall_si_snri"))
        by_snr[str(snr)] = _finite(value)
    if set(groups) == set(SNRS):
        overall = _finite(summary.get("overall_si_snri"))
    else:
        # Unlike WER token totals, quality averages require sample weights.
        if not all(isinstance(groups[s], dict) and "num_items" in groups[s] for s in SNRS):
            raise ValueError("Cannot filter quality means without per-SNR sample counts")
        overall = sum(by_snr[str(s)] * _count(groups[s]["num_items"]) for s in SNRS) / selected
    return {"num_items": selected, "overall_si_snri": overall, "by_snr": by_snr,
            "snrs": list(SNRS)}


def _reject_constant(value):
    raise ValueError(f"Nonfinite JSON number: {value}")


def _read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _evaluation(path, normalizer, expected):
    record = {"path": str(path), "status": "pending", "metrics": None}
    try:
        record["metrics"] = normalizer(_read_json(path), expected,
                                          path.with_name("per_utterance.csv"))
        record["status"] = "valid"
    except FileNotFoundError:
        record["error"] = "Summary not available yet"
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        record.update(status="invalid", error=str(exc))
    return record


def _resolve(root, path):
    path = Path(path)
    return path if path.is_absolute() else root / path


def _training_evidence(root, job):
    if not job.get("out_dir"):
        return {}
    folder = _resolve(root, job["out_dir"])
    result = {}
    fields = {"progress": ("step", "steps_total", "elapsed_seconds", "loss",
                           "effective_batch_size", "update_applied", "first_parameter_max_update",
                           "peak_allocated_mib"),
              "provenance": ("strict_determinism", "source_bundle_sha256", "manifest_sha256",
                             "init_checkpoint_sha256", "shared_backbone_sha256"),
              "completed": ("steps", "elapsed_seconds", "parameters_changed", "model_sha256")}
    for name, keys in fields.items():
        path = folder / (name + ".json")
        if path.is_file():
            try:
                data = _read_json(path)
                result[name] = {key: data[key] for key in keys if key in data}
            except (OSError, ValueError) as exc:
                result[name] = {"error": str(exc)}
    return result


def _progress_summary(job, training_evidence):
    value = job.get("progress")
    source = "state.jobs.progress"
    if value is None:
        value = training_evidence.get("progress")
        source = "out_dir/progress.json"
    if value is None:
        return {"status": "pending", "source": None}
    result = {"status": "available", "source": source}
    try:
        if not isinstance(value, dict):
            raise ValueError("Progress must be an object")
        if value.get("error"):
            raise ValueError(value["error"])
        # The trainer records step=0 after the first successful optimizer step.
        result["completed_steps"] = _count(value["step"]) + 1
        result["steps_total"] = _count(value["steps_total"])
        if result["completed_steps"] > result["steps_total"]:
            raise ValueError("Completed steps exceed steps_total")
        for key in ("loss", "elapsed_seconds", "peak_allocated_mib", "effective_batch_size"):
            result[key] = _finite(value[key]) if key in value else None
        if any(result[key] is not None and result[key] < 0 for key in
               ("elapsed_seconds", "peak_allocated_mib", "effective_batch_size")):
            raise ValueError("Progress resource/timing fields must be nonnegative")
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        return {"status": "invalid", "source": source, "error": str(exc)}
    return result


def _result(root, job):
    record = {key: job.get(key) for key in
              ("tag", "seed", "variant", "out_dir", "phase", "pid", "gpu", "error")}
    record.update(queue_status=job.get("status", "pending"), status="pending", evaluations={})
    if not job.get("out_dir"):
        record["error"] = "Missing out_dir"
        return record
    base = _resolve(root, job["out_dir"])
    for name, suffix, normalizer, count in (
        ("dev", "_dev_words", normalize_words, 2163),
        ("test", "_test_words", normalize_words, 2096),
        ("quality", "_test_quality", normalize_quality, 2096),
    ):
        path = Path(str(base) + suffix) / "summary.json"
        record["evaluations"][name] = _evaluation(path, normalizer, count)
    if job.get("status") == "failed":
        record["status"] = "failed"
    elif any(e["status"] == "invalid" for e in record["evaluations"].values()):
        record["status"] = "invalid"
    elif job.get("status") == "complete" and all(
            e["status"] == "valid" for e in record["evaluations"].values()):
        record["status"] = "complete"
    return record


def _metric_values(record):
    evaluations = record["evaluations"]
    dev, test, quality = (evaluations[key]["metrics"] for key in ("dev", "test", "quality"))
    values = {"dev_wer_pct": dev["wer_pct"], "test_wer_pct": test["wer_pct"],
              "mixture_wer_pct": test["mixture_wer_pct"],
              "relative_reduction_vs_mixture_pct": test["relative_reduction_vs_mixture_pct"],
              "relative_reduction_vs_25_84_pct": test["relative_reduction_vs_25_84_pct"],
              "si_snri_db": quality["overall_si_snri"]}
    for snr in SNRS:
        values[f"test_wer_snr_{snr}_pct"] = test["by_snr"][str(snr)]["enhanced"]["wer_pct"]
        values[f"si_snri_snr_{snr}_db"] = quality["by_snr"][str(snr)]
    return values


def _mean_sd(values):
    ready = len(values) == len(SEEDS) and all(value is not None for value in values)
    return {"status": "complete" if ready else "pending", "n": len(values),
            "mean": statistics.mean(values) if ready else None,
            "sample_sd": statistics.stdev(values) if ready else None}


def _same_evaluation(left, right):
    for split in ("dev", "test"):
        a, b = (r["evaluations"][split]["metrics"] for r in (left, right))
        if a["num_items"] != b["num_items"] or a["overall"]["mixed"] != b["overall"]["mixed"]:
            return False
        if any(a["by_snr"][str(s)]["mixed"] != b["by_snr"][str(s)]["mixed"] for s in SNRS):
            return False
    return True


def aggregate_results(results):
    """Seed, not token or utterance, is the unit of cross-run aggregation."""
    indexed = {}
    for result in results:
        indexed.setdefault((result["seed"], result["variant"]), []).append(result)
    unique = {key: rows[0] for key, rows in indexed.items()
              if len(rows) == 1 and rows[0]["status"] == "complete"}
    aggregates = {}
    for variant in VARIANTS:
        complete = [seed for seed in SEEDS if (seed, variant) in unique]
        values = [_metric_values(unique[(seed, variant)]) for seed in complete]
        names = values[0].keys() if values else (
            "dev_wer_pct", "test_wer_pct", "mixture_wer_pct", "relative_reduction_vs_mixture_pct",
            "relative_reduction_vs_25_84_pct", "si_snri_db",
            *(f"test_wer_snr_{s}_pct" for s in SNRS), *(f"si_snri_snr_{s}_db" for s in SNRS))
        aggregates[variant] = {"status": "complete" if len(complete) == 3 else "pending",
                               "complete_seeds": complete,
                               "metrics": {name: _mean_sd([v[name] for v in values]) for name in names}}
    pairs = {}
    for left, right in PAIRS:
        differences, issues = {}, []
        for seed in SEEDS:
            a, b = unique.get((seed, left)), unique.get((seed, right))
            if a is not None and b is not None:
                if _same_evaluation(a, b):
                    differences[str(seed)] = (_metric_values(a)["test_wer_pct"]
                                              - _metric_values(b)["test_wer_pct"])
                else:
                    issues.append(f"seed {seed}: evaluation reference counts/mixture mismatch")
        pairs[left + "_minus_" + right] = {
            "left": left, "right": right, "unit": "test WER percentage points",
            "positive_favors": right, "by_seed": differences, "issues": issues,
            **_mean_sd(list(differences.values()))}
    return aggregates, pairs


def _audit_evidence(root, queue_dir, state, jobs):
    candidates = [queue_dir / "evidence" / "historical_audit.json",
                  root / "evidence" / "historical_audit.json",
                  queue_dir / "audit.json", queue_dir / "audit" / "summary.json"]
    for key in ("audit_json", "audit_path"):
        if isinstance(state.get(key), str):
            candidates.append(_resolve(root, state[key]))
    for job in jobs:
        if job.get("kind") == "audit" and job.get("out_dir"):
            base = _resolve(root, job["out_dir"])
            candidates.extend([base] if base.suffix == ".json" else
                              [base / "audit.json", base / "summary.json"])
    records, seen = [], set()
    for path in candidates:
        path = path.resolve()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            data = _read_json(path)
            keys = ("config_differences", "history_lengths", "first_numeric_divergence",
                    "source_comparison", "conclusion", "current_environment")
            evidence = {key: data[key] for key in keys if key in data}
            evidence["current_data"] = {
                split: {key: value[key] for key in
                        ("manifest", "sha256", "num_items", "snr_counts", "audio_hash_scope") if key in value}
                for split, value in data.get("current_data", {}).items() if isinstance(value, dict)}
            evidence["historical_runs"] = [
                {key: run[key] for key in ("tag", "checkpoint_sha256",
                    "_dev_words_evaluation_identity_sha256", "_test_words_evaluation_identity_sha256",
                    "_dev_words_num_items", "_test_words_num_items") if key in run}
                for run in data.get("historical_runs", []) if isinstance(run, dict)]
            records.append({"path": str(path), "status": "available", "evidence": evidence})
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            records.append({"path": str(path), "status": "invalid", "error": str(exc)})
    return records


def _repeat_evidence(root, queue_dir, jobs):
    candidates = [(queue_dir / "evidence" / "cpu_repeat_result.json", "cpu_repeat")]
    if (root / "evidence" / "cpu_repeat_result.json").is_file():
        candidates.append((root / "evidence" / "cpu_repeat_result.json", "cpu_repeat"))
    for job in jobs:
        if job.get("kind") == "audit" and job.get("out_dir"):
            base = _resolve(root, job["out_dir"])
            if base.suffix != ".json":
                candidates.append((base / "gate_result.json", "gpu_repeat"))
    records, seen = [], set()
    checks = ("initial_equal", "final_equal", "history_equal", "optimizer_equal",
              "rng_equal", "parameters_changed")
    for path, kind in candidates:
        path = path.resolve()
        if path in seen:
            continue
        seen.add(path)
        record = {"path": str(path), "kind": kind, "status": "pending"}
        try:
            data = _read_json(path)
            architectures = data.get("architectures") if kind == "gpu_repeat" else None
            rows = list(architectures.values()) if isinstance(architectures, dict) else [data]
            passed = (data.get("passed") is True and bool(rows)
                      and all(isinstance(row, dict) and all(row.get(key) is True for key in checks)
                              and _count(row.get("steps")) > 0 for row in rows))
            record["status"] = "passed" if passed else "failed_or_incomplete"
            record["evidence"] = {key: data[key] for key in
                (*checks, "passed", "steps", "arch", "scope", "architectures") if key in data}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            record.update(status="invalid", error=str(exc))
        records.append(record)
    return records


def build_report(root, queue_dir, *, now=None):
    """Read a single state snapshot without writing or selecting any models."""
    root = Path(root).resolve()
    queue_dir = _resolve(root, queue_dir).resolve()
    warnings = []
    try:
        state = _read_json(queue_dir / "state.json")
    except (OSError, ValueError) as exc:
        state = {}
        warnings.append(f"state.json unavailable: {exc}")
    jobs = state.get("jobs", [])
    if not isinstance(jobs, list):
        jobs = []
        warnings.append("state.jobs is not a list")
    jobs = [job for job in jobs if isinstance(job, dict)]
    queue_jobs, results = [], []
    for job in jobs:
        snapshot = dict(job)
        snapshot["training_evidence"] = _training_evidence(root, job) if job.get("kind") != "audit" else {}
        snapshot["progress_summary"] = _progress_summary(job, snapshot["training_evidence"])
        queue_jobs.append(snapshot)
        if job.get("kind") == "stage2":
            result = _result(root, job)
            try:
                seed = _count(result["seed"])
            except (ValueError, TypeError, OverflowError):
                seed = None
            result["seed"] = seed
            if seed not in SEEDS or result["variant"] not in VARIANTS:
                warnings.append(f"Unrecognized seed/variant: {job.get('tag')}")
                continue
            results.append(result)
    # Ambiguous reruns must never be silently selected by test WER or list order.
    counts = Counter((r["seed"], r["variant"]) for r in results)
    for result in results:
        if counts[(result["seed"], result["variant"])] > 1:
            result.update(status="invalid", error="Duplicate seed/variant jobs; no automatic run selection")
    aggregates, pairs = aggregate_results(results)
    for seed in SEEDS:
        for variant in VARIANTS:
            if (seed, variant) not in counts:
                results.append({"tag": None, "seed": seed, "variant": variant, "status": "pending",
                                "queue_status": "pending", "evaluations": {}, "error": "Not in queue yet"})
    results.sort(key=lambda r: (SEEDS.index(r["seed"]), VARIANTS.index(r["variant"])))
    return {"schema_version": 1, "report_date": REPORT_DATE,
            "updated_at": (now or datetime.now().astimezone()).isoformat(timespec="seconds"),
            "root": str(root), "queue_dir": str(queue_dir),
            "queue": {"updated_at": state.get("updated_at"), "status": state.get("status", "unknown"),
                      "hostname": state.get("hostname"),
                      "counts": dict(Counter(j.get("status", "pending") for j in jobs)),
                      "gpu_snapshot": state.get("gpu_snapshot", []), "jobs": queue_jobs},
            "protocol": {"seeds": list(SEEDS), "variants": list(VARIANTS), "snrs": list(SNRS),
                         "expected_items": EXPECTED_ITEMS, "stage1_steps_per_seed": 6000,
                         "stage2_steps_per_branch": 3000, "batch_size": 12, "seconds": 3,
                         "strict_determinism_required": True, "test_used_for_model_selection": False,
                         "note": "Declared protocol; evidence, when available, is reported separately."},
            "results": results, "seed_aggregates": aggregates, "paired_differences": pairs,
            "historical_references": list(HISTORICAL_REFERENCES),
            "audit": _audit_evidence(root, queue_dir, state, jobs),
            "reproducibility": _repeat_evidence(root, queue_dir, jobs), "warnings": warnings}


def _cell(value):
    if value is None:
        return "pending"
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _number(value):
    return "pending" if value is None else f"{value:.3f}"


def _stat(value):
    if value["status"] != "complete":
        return "pending"
    return f"{value['mean']:.3f} +/- {value['sample_sd']:.3f}"


def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows), ""]


def render_markdown(report):
    queue = report["queue"]
    lines = [f"# Speech experiment queue: {REPORT_DATE}", "",
             f"Report refreshed: {report['updated_at']}",
             f"Execution host (state.hostname): {_cell(queue['hostname'] or 'unknown')}",
             f"Queue snapshot: {_cell(queue['updated_at'])}; status: {_cell(queue['status'])}",
             f"Queue directory: `{report['queue_dir']}`", "", "## Protocol", "",
             "- Each seed (3407, 2026, 42) has its own independent stage1: 6000 steps.",
             "- Six stage2 branches per seed: baseline/harmonic/full/linear/shuffled/ordinary; 3000 steps each.",
             "- Batch size 12; 3 s crops; strict determinism required.",
             "- Dev 2163 / test 2096 samples at -5/0/5/10 dB. Test is not used to select models.",
             "- This is the declared protocol, not proof of execution. Available run/audit evidence follows.",
             "- WER = 100 * sum(errors) / sum(words), never an average of sentence WERs.",
             "- Seed means and sample SD (n-1 denominator) require all three completed seeds/pairs.",
             "  Tokens are not pooled across seeds. No statistical significance claim is made.", "",
             "## GPU and queue progress", "",
             "Job counts: " + ", ".join(f"{s}={queue['counts'].get(s, 0)}"
                                         for s in dict.fromkeys(("pending", "running", "complete", "failed",
                                                                 *queue["counts"]))), ""]
    gpus = queue["gpu_snapshot"]
    lines += _table(["GPU", "Memory used (snapshot units)", "Utilization", "PIDs"],
                    ([g.get("index"), g.get("memory_used"), g.get("utilization"), g.get("pids")]
                     for g in gpus if isinstance(g, dict)) if isinstance(gpus, list) else [])
    lines += _table(["Job", "Kind", "Seed / variant", "Status", "Phase", "PID / GPU", "Depends", "Error"],
                    ([j.get("tag"), j.get("kind"), f"{j.get('seed')} / {j.get('variant')}",
                      j.get("status"), j.get("phase"), f"{j.get('pid')} / {j.get('gpu')}",
                      j.get("depends", []), j.get("error", "")]
                     for j in queue["jobs"]))
    lines += ["### Training progress", "",
              "Completed steps = zero-based trainer step + 1, for the indicated phase.",
              "Progress is the controller snapshot when present, otherwise out_dir/progress.json.", ""]
    progress_rows = []
    for job in queue["jobs"]:
        progress = job["progress_summary"]
        available = progress["status"] == "available"
        progress_rows.append([job.get("tag"), job.get("phase"),
            f"{progress['completed_steps']} / {progress['steps_total']}" if available else "pending",
            f"{progress['loss']:.6g}" if available and progress["loss"] is not None else "pending",
            *(_number(progress.get(key)) if available else "pending" for key in
              ("peak_allocated_mib", "elapsed_seconds", "effective_batch_size")),
            progress.get("error", progress["source"])])
    lines += _table(["Job", "Phase", "Completed / total", "Loss", "Peak allocated MiB",
                     "Elapsed s", "Effective batch", "Progress evidence"], progress_rows)
    for job in queue["jobs"]:
        if job["training_evidence"]:
            lines += [f"Run evidence `{_cell(job.get('tag'))}`: "
                      + json.dumps(job["training_evidence"], sort_keys=True), ""]
    for index, reference in enumerate(report["historical_references"], 1):
        lines += [f"## Historical reference {index}: {reference['title']}", "",
                  "Historical single-seed reference only, NOT new results from this queue.",
                  "Original reported snapshots, not re-estimated here; not three paired seeds or evidence of significance.", ""]
        lines += _table(reference["columns"], reference["rows"])
    lines += ["## Current round: per-seed results", "",
              "Incomplete/failed/invalid runs show pending metrics, never historical substitutions.",
              "RWR mix = 100*(mixture WER - test WER)/mixture WER; RWR 25.84 uses the fixed historical baseline.", ""]
    rows = []
    for result in report["results"]:
        values = _metric_values(result) if result["status"] == "complete" else {}
        keys = ("dev_wer_pct", "test_wer_pct", "mixture_wer_pct", "relative_reduction_vs_mixture_pct",
                "relative_reduction_vs_25_84_pct", "si_snri_db")
        rows.append([result["seed"], result["variant"], result["status"],
                     *(_number(values.get(key)) for key in keys)])
    lines += _table(["Seed", "Variant", "Result status", "Dev WER %", "Test WER %", "Mixture WER %",
                     "RWR mix %", "RWR 25.84 %", "SI-SNRi dB"], rows)
    lines += ["## Current round: four SNRs", ""]
    rows = []
    for result in report["results"]:
        values = _metric_values(result) if result["status"] == "complete" else {}
        rows.append([result["seed"], result["variant"],
                     *(_number(values.get(f"test_wer_snr_{s}_pct")) for s in SNRS),
                     *(_number(values.get(f"si_snri_snr_{s}_db")) for s in SNRS)])
    lines += _table(["Seed", "Variant", *(f"WER {s} dB %" for s in SNRS),
                     *(f"SI-SNRi {s} dB" for s in SNRS)], rows)
    lines += ["## Across seeds: mean +/- sample SD", ""]
    names = list(report["seed_aggregates"]["baseline"]["metrics"])
    lines += _table(["Variant", "Completed seeds", *names],
                    ([variant, group["complete_seeds"], *(_stat(group["metrics"][key]) for key in names)]
                     for variant, group in report["seed_aggregates"].items()))
    lines += ["## Paired differences: test WER percentage points", "",
              "Subtract within the same seed first, then mean +/- sample SD across all three pairs.",
              "For control - harmonic, a positive gap favors harmonic; no significance is inferred.", ""]
    lines += _table(["Comparison", *(str(seed) for seed in SEEDS), "Pairs", "Mean +/- sample SD (pp)"],
                    ([name, *(_number(pair["by_seed"].get(str(seed))) for seed in SEEDS),
                      pair["n"], _stat(pair)] for name, pair in report["paired_differences"].items()))
    lines += ["## Validation and audit evidence", ""]
    lines += ["### Repeatability evidence", "",
              "CPU repeat checks cover the current CPU source/environment only, not CUDA repeatability,",
              "historical unique-cause attribution, or full-length training. GPU gates are separate evidence.",
              "Copied evidence files do not establish repeatability on a newly selected execution host.", ""]
    for repeat in report["reproducibility"]:
        lines += [f"- [{repeat['kind']}]({repeat['path']}): {repeat['status']}"]
        if repeat.get("evidence"):
            data = repeat["evidence"]
            if repeat["kind"] == "cpu_repeat":
                lines += [f"  Architecture: {_cell(data.get('arch'))}; steps: {_cell(data.get('steps'))}.",
                          "  Checks: " + ", ".join(f"{key}={data.get(key, 'missing')}" for key in
                              ("initial_equal", "final_equal", "history_equal", "optimizer_equal",
                               "rng_equal", "parameters_changed")) + "."]
            lines += ["", "```json", json.dumps(data, indent=2, ensure_ascii=True), "```", ""]
        elif repeat.get("error"):
            lines.append("  " + _cell(repeat["error"]))
    for warning in report["warnings"]:
        lines.append("- " + _cell(warning))
    for result in report["results"]:
        if result.get("error"):
            lines.append(f"- {result['seed']} / {result['variant']}: {_cell(result['error'])}")
        for name, evaluation in result["evaluations"].items():
            if evaluation["status"] != "valid":
                lines.append(f"- {result['seed']} / {result['variant']} / {name}: "
                             f"{evaluation['status']}: {_cell(evaluation.get('error'))}")
    for name, pair in report["paired_differences"].items():
        lines.extend(f"- {name}: {_cell(issue)}" for issue in pair["issues"])
    if not report["audit"]:
        lines.append("Audit JSON: pending (no evidence file available).")
    for audit in report["audit"]:
        lines += ["", f"Audit `{audit['path']}` ({audit['status']}):", "", "```json",
                  json.dumps(audit.get("evidence", {"error": audit.get("error")}),
                             indent=2, ensure_ascii=True), "```"]
    return "\n".join(lines) + "\n"


def _atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            temporary.chmod(path.stat().st_mode & 0o777)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def update_daily(path, markdown):
    """Replace only our marker span, retaining all other UTF-8 bytes/newlines."""
    path = Path(path)
    existing = path.read_bytes().decode("utf-8") if path.exists() else ""
    begin_count, end_count = existing.count(DAILY_BEGIN), existing.count(DAILY_END)
    block = DAILY_BEGIN + "\n" + markdown.rstrip("\n") + "\n" + DAILY_END
    if begin_count == end_count == 0:
        separator = "" if not existing or existing.endswith("\n\n") else (
            "\n" if existing.endswith("\n") else "\n\n")
        updated = existing + separator + block + "\n"
    elif begin_count == end_count == 1:
        start, end = existing.index(DAILY_BEGIN), existing.index(DAILY_END)
        if end < start:
            raise ValueError("Daily managed markers are reversed; file left unchanged")
        updated = existing[:start] + block + existing[end + len(DAILY_END):]
    else:
        raise ValueError("Daily managed markers are ambiguous; file left unchanged")
    _atomic_write(path, updated)


def generate_report(root, queue_dir, daily_dir=DEFAULT_DAILY_DIR, *, no_daily=False, now=None):
    """Write queue/summary.{json,md}; optionally update daily/2026-10-23.md."""
    report = build_report(root, queue_dir, now=now)
    markdown = render_markdown(report)
    folder = Path(report["queue_dir"])
    _atomic_write(folder / "summary.json", json.dumps(report, indent=2, ensure_ascii=True,
                                                    allow_nan=False) + "\n")
    _atomic_write(folder / "summary.md", markdown)
    if not no_daily:
        update_daily(Path(daily_dir) / (REPORT_DATE + ".md"), markdown)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Project root")
    parser.add_argument("--queue-dir", required=True, help="Absolute path or path relative to --root")
    parser.add_argument("--daily-dir", default=DEFAULT_DAILY_DIR)
    parser.add_argument("--no-daily", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = generate_report(args.root, args.queue_dir, args.daily_dir, no_daily=args.no_daily)
    except (OSError, ValueError) as exc:
        print(f"generic_report: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"updated_at": report["updated_at"], "queue_dir": report["queue_dir"],
                      "completed_results": sum(r["status"] == "complete" for r in report["results"]),
                      "daily": None if args.no_daily else str(Path(args.daily_dir) / (REPORT_DATE + ".md"))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
