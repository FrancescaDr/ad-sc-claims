"""The hand-checked reference set of experiment records: Sun et al. 2023 (Cell, PMC10644954), compared field by
field with tests/expected_sun2023_experiments.tsv. A change to these records must change the expected table too.

Needs pyyaml and pytest:  pytest tests/test_sun2023_reference.py
"""
import csv
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LISTS = {"claims", "targets", "counterstain"}


def _value(rec, field):
    v = rec.get(field)
    if v is None:
        return ""
    return ";".join(map(str, v)) if isinstance(v, list) else str(v)


def test_sun2023_experiments_match_the_reference():
    recs = {r["id"]: r for r in yaml.safe_load((ROOT / "claims" / "experiments" / "sun2023.yaml").read_text())}
    with open(Path(__file__).with_name("expected_sun2023_experiments.tsv"), newline="") as fh:
        expected = list(csv.DictReader(fh, delimiter="\t"))
    assert sorted(recs) == [e["id"] for e in expected], "records added or removed"
    diffs = [f"{e['id']} {k}: {_value(recs[e['id']], k)!r} != expected {v!r}"
             for e in expected for k, v in e.items() if k != "id" and _value(recs[e["id"]], k) != v]
    assert not diffs, "\n".join(diffs)


def test_sun2023_converted_claims_are_gone():
    ids = {c["id"] for c in yaml.safe_load((ROOT / "claims" / "sun2023.yaml").read_text())}
    assert not {"sun2023-C08", "sun2023-C09", "sun2023-C10"} & ids
