"""Compare the forecast artifacts produced by two EcoRetrieve runs."""

import argparse
import json
from pathlib import Path

SCORE_TABLES = ("benchmark.csv", "ablation.csv", "depth.csv", "robustness.csv")


def verify(reference: Path, reproduced: Path) -> None:
    for name in SCORE_TABLES:
        if (reference / name).read_bytes() != (reproduced / name).read_bytes():
            raise SystemExit(f"Score table differs: {name}")
        print(f"Identical score table: {name}")

    trace_name = "evidence_traces.json"
    before = json.loads((reference / trace_name).read_text())
    after = json.loads((reproduced / trace_name).read_text())
    for key in ("context_columns", "predictions", "variant_records"):
        if before[key] != after[key]:
            raise SystemExit(f"Evidence trace differs: {key}")
    for key in ("data_sha256", "model_weights_sha256", "config"):
        if before["metadata"][key] != after["metadata"][key]:
            raise SystemExit(f"Run inputs differ: {key}")
    print(f"Identical predictions and evidence for {len(after['predictions'])} origins.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Reference results directory")
    parser.add_argument("reproduced", type=Path, help="Rerun results directory")
    arguments = parser.parse_args()
    verify(arguments.reference, arguments.reproduced)
