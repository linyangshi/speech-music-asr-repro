"""Dev-only CSV verification and deterministic S/D/I alignment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def alignment(reference, hypothesis):
    reference, hypothesis = reference.split(), hypothesis.split()
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, word in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, predicted in enumerate(hypothesis, 1):
            cost, s, d, ins = previous[j - 1]
            choices = [(cost + (word != predicted), s + (word != predicted), d, ins)]
            cost, s, d, ins = previous[j]
            choices.append((cost + 1, s, d + 1, ins))
            cost, s, d, ins = current[-1]
            choices.append((cost + 1, s, d, ins + 1))
            # Ties use lexicographic (errors, substitutions, deletions, insertions).
            current.append(min(choices))
        previous = current
    errors, s, d, ins = previous[-1]
    return {"errors": errors, "words": len(reference), "substitutions": s, "deletions": d, "insertions": ins}


def audit(folder):
    folder = Path(folder)
    rows = list(csv.DictReader((folder / "per_utterance.csv").open(newline="")))
    if len(rows) != 2163 or len({r["id"] for r in rows}) != 2163:
        raise ValueError("Dev requires 2163 unique items")
    if len({r["manifest_index"] for r in rows}) != 2163:
        raise ValueError("Dev manifest indices must be unique")
    by_snr, paired, identity = {}, [], []
    for row in rows:
        snr = str(int(float(row["snr_db"])))
        if float(row["snr_db"]) not in (-5, 0, 5, 10):
            raise ValueError("Unexpected SNR")
        counts = alignment(row["ref"], row["enhanced_hyp"])
        if counts["errors"] != int(row["enhanced_errors"]) or counts["words"] != int(row["enhanced_words"]):
            raise ValueError("CSV word-error mismatch")
        group = by_snr.setdefault(snr, {**dict.fromkeys(counts, 0), "items": 0})
        for key in counts:
            group[key] += counts[key]
        group["items"] += 1
        identity.append({key: row[key] for key in ("id", "manifest_index", "snr_db", "ref", "clean_hyp", "mixed_hyp")})
        paired.append({"id": row["id"], "snr": snr, **counts})
    summary = json.loads((folder / "summary.json").read_text())
    groups = {str(int(float(key))): value for key, value in summary["by_snr"].items()}
    for snr, group in by_snr.items():
        expected = groups[snr]["enhanced"]
        if any(group[key] != expected[key] for key in ("words", "errors")):
            raise ValueError("CSV/SNR summary mismatch")
        group["wer_pct"] = 100 * group["errors"] / group["words"]
    totals = {key: sum(g[key] for g in by_snr.values()) for key in counts}
    if any(totals[key] != summary["overall"]["enhanced"][key] for key in ("words", "errors")):
        raise ValueError("CSV/overall summary mismatch")
    totals["wer_pct"] = 100 * totals["errors"] / totals["words"]
    if {snr: group["items"] for snr, group in by_snr.items()} != {"-5": 541, "0": 541, "5": 541, "10": 540}:
        raise ValueError("Dev per-SNR coverage differs from the frozen manifest")
    provenance = json.loads((folder / "provenance.json").read_text())
    return {"passed": True, "num_items": 2163, "test_accessed": False, "overall": totals, "by_snr": by_snr,
            "identity_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
            "manifest_sha256": provenance["manifest_sha256"],
            "recognizer_sha256": provenance["loaded_recognizer_state_sha256"], "items": paired,
            "alignment_tie_break": "minimum (errors, substitutions, deletions, insertions)"}


def compare(candidate, reference):
    for key in ("identity_sha256", "manifest_sha256", "recognizer_sha256"):
        if candidate[key] != reference[key]:
            raise ValueError("Unmatched evaluations: " + key)
    a, b = candidate["overall"], reference["overall"]
    return {"candidate_minus_reference_pp": a["wer_pct"] - b["wer_pct"],
            "relative_wer_reduction_pct": 100 * (b["wer_pct"] - a["wer_pct"]) / b["wer_pct"],
            "paired_error_difference": a["errors"] - b["errors"],
            "by_snr": {s: {"paired_error_difference": candidate["by_snr"][s]["errors"] - reference["by_snr"][s]["errors"],
                            "candidate_minus_reference_pp": candidate["by_snr"][s]["wer_pct"] - reference["by_snr"][s]["wer_pct"]}
                       for s in candidate["by_snr"]}}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", required=True)
    args = p.parse_args()
    result = audit(args.folder)
    target = Path(args.folder) / "verified_metrics.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(target)
    print(json.dumps({k: v for k, v in result.items() if k != "items"}))
