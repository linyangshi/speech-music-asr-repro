"""Audit full, frozen split coverage rather than assuming Dev/Test have equal size."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from generic_pair_metrics import alignment

SNRS = (-5, 0, 5, 10)
RECOGNIZER = "b1b8aaa03d9d05e031a91702c6fa92323398dba3abf10953e83099c55c993e5d"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_items(manifest, expected_sha):
    if sha(manifest) != expected_sha:
        raise ValueError("Frozen manifest changed")
    result = []
    for index, line in enumerate(Path(manifest).read_text().splitlines()):
        row = json.loads(line)
        if row["snr_db"] in SNRS:
            ref = " ".join(re.sub(r"[^A-Z ]+", " ", row["text"].upper()).split())
            result.append((row["id"], index, float(row["snr_db"]), ref))
    if len({r[0] for r in result}) != len(result):
        raise ValueError("Duplicate manifest IDs")
    if {r[2] for r in result} != set(SNRS):
        raise ValueError("Incomplete SNR coverage")
    return result


def audit(folder, manifest, expected_sha, checkpoint_sha, *, quality=False):
    folder = Path(folder)
    expected = expected_items(manifest, expected_sha)
    with (folder / "per_utterance.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [(r["id"], int(r["manifest_index"]), float(r["snr_db"])) for r in rows] != [r[:3] for r in expected]:
        raise ValueError("Missing/duplicate/reordered or wrong-split evaluation items")
    provenance = json.loads((folder / "provenance.json").read_text())
    if provenance["manifest_sha256"] != expected_sha or provenance["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError("Evaluation did not use frozen manifest/checkpoint")
    if provenance["args"]["limit"] != 0 or provenance["args"]["keep_snrs"] != "-5,0,5,10":
        raise ValueError("Evaluation subset differs from protocol")
    summary = json.loads((folder / "summary.json").read_text())
    if summary["num_items"] != len(expected):
        raise ValueError("Summary item count mismatch")
    by_snr, identity, paired = {}, [], []
    for row, (_, _, snr, ref) in zip(rows, expected):
        key = str(int(snr))
        if quality:
            values = [float(row[k]) for k in ("mixture_si_snr", "estimated_si_snr", "si_snr_improvement")]
            if not all(math.isfinite(v) for v in values) or not math.isclose(values[2], values[1]-values[0], abs_tol=1e-5):
                raise ValueError("Nonfinite or inconsistent SI-SNRi")
            by_snr.setdefault(key, []).append(values[2])
            continue
        if row["ref"] != ref:
            raise ValueError("Transcript differs from frozen manifest")
        counts = None
        for condition in ("clean", "mixed", "enhanced"):
            counts = alignment(ref, row[condition + "_hyp"])
            if any(counts[k] != int(row[condition + "_" + k]) for k in ("errors", "words")):
                raise ValueError("CSV word-error mismatch")
        group = by_snr.setdefault(key, {**dict.fromkeys(counts, 0), "items": 0})
        for k, v in counts.items():
            group[k] += v
        group["items"] += 1
        identity.append({k: row[k] for k in ("id", "manifest_index", "snr_db", "ref", "clean_hyp", "mixed_hyp")})
        paired.append({"id": row["id"], "snr": key, **counts})
    base = {"passed": True, "num_items": len(expected), "manifest_sha256": expected_sha,
            "checkpoint_sha256": checkpoint_sha}
    if quality:
        overall = sum(sum(v) for v in by_snr.values()) / len(expected)
        groups = {k: sum(v)/len(v) for k, v in by_snr.items()}
        if not math.isclose(overall, summary["overall_si_snri"], abs_tol=1e-6):
            raise ValueError("Quality overall mismatch")
        raw = {str(int(float(k))): v for k, v in summary["by_snr_si_snri"].items()}
        if set(raw) != set(groups) or any(not math.isclose(v, raw[k], abs_tol=1e-6) for k, v in groups.items()):
            raise ValueError("Quality SNR mismatch")
        return {**base, "overall_si_snri": overall, "by_snr_si_snri": groups}
    if provenance["loaded_recognizer_state_sha256"] != RECOGNIZER:
        raise ValueError("Frozen recognizer changed")
    raw_groups = {str(int(float(k))): v for k, v in summary["by_snr"].items()}
    if set(raw_groups) != set(by_snr):
        raise ValueError("Summary SNR mismatch")
    for snr, group in by_snr.items():
        if any(group[k] != raw_groups[snr]["enhanced"][k] for k in ("errors", "words")):
            raise ValueError("SNR count mismatch")
        group["wer_pct"] = 100 * group["errors"] / group["words"]
    totals = {k: sum(v[k] for v in by_snr.values()) for k in counts}
    if any(totals[k] != summary["overall"]["enhanced"][k] for k in ("errors", "words")):
        raise ValueError("Overall count mismatch")
    totals["wer_pct"] = 100 * totals["errors"] / totals["words"]
    return {**base, "overall": totals, "by_snr": by_snr, "items": paired,
            "recognizer_sha256": RECOGNIZER,
            "identity_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--manifest-sha", required=True)
    p.add_argument("--checkpoint-sha", required=True)
    p.add_argument("--quality", action="store_true")
    args = p.parse_args()
    result = audit(args.folder, args.manifest, args.manifest_sha, args.checkpoint_sha, quality=args.quality)
    target = Path(args.folder) / "verified_metrics.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(result))
    temp.replace(target)
    print(json.dumps({k: v for k, v in result.items() if k != "items"}))
