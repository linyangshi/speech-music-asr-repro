"""Require matched initialization and reproducible GPU smoke training."""
import json
from pathlib import Path
import sys


def read(run, name, file):
    return json.loads((run / name / file).read_text())


def require_smoke_gate(run):
    names = ("smoke_sym_a", "smoke_sym_b", "smoke_asym")
    first = [read(run, name, "first_update.json") for name in names]
    summaries = [read(run, name, "training_summary.json") for name in names]
    protocols = [read(run, name, "protocol.json") for name in names]
    for row, summary in zip(first, summaries, strict=True):
        if not all(row[key] for key in ("repeat_forward_exact", "finite_loss",
                                       "mask_gradient_nonzero", "smoke")):
            raise ValueError("Smoke forward/update evidence failed")
        if row["initial"] == row["updated"] or summary["steps"] != 30:
            raise ValueError("No parameter update or incomplete smoke budget")
    if len({row["initial"] for row in first}) != 1:
        raise ValueError("Sym/Asym initialization differs")
    if summaries[0]["final_state_sha256"] != summaries[1]["final_state_sha256"]:
        raise ValueError("Repeated Sym smoke does not match")
    if first[0]["updated"] == first[2]["updated"]:
        raise ValueError("Changing the loss did not alter the first update")
    for key in ("data_gate_sha256", "reference_checkpoint_sha256", "template_sha256",
                "parameters", "batch", "seconds", "precision", "seed", "steps"):
        if len({row[key] for row in protocols}) != 1:
            raise ValueError(f"Mismatched smoke protocol field: {key}")
    return {
        "passed": True,
        "matched_initial_state_sha256": first[0]["initial"],
        "repeated_sym_final_state_sha256": summaries[0]["final_state_sha256"],
        "sym_seconds_per_step": summaries[0]["mean_seconds_per_step"],
        "asym_seconds_per_step": summaries[2]["mean_seconds_per_step"],
        "peak_reserved_mib": max(row["peak_reserved_mib"] for row in summaries),
    }


if __name__ == "__main__":
    run = Path(sys.argv[1])
    gate = require_smoke_gate(run)
    with (run / "smoke_gate.json").open("x") as stream:
        json.dump(gate, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(gate, flush=True)
