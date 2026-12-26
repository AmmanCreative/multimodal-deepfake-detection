from typing import Any

from mdd.data.settings import SplitSettings
from mdd.data.splits import assign_splits, check_no_leakage


def rec(
    sid: str, label: str = "fake", split: str = "train", sha: str | None = None
) -> dict[str, Any]:
    return {
        "sample_id": sid,
        "label": label,
        "generator": "none" if label == "real" else "ADM",
        "source_split": split,
        "sha256": sha or sid.ljust(64, "0"),
        "decode_ok": True,
    }


def test_whole_groups_stay_together() -> None:
    records = [rec(f"s{i:03}") for i in range(200)]
    groups = {r["sample_id"]: f"g{int(r['sample_id'][1:]) // 4}" for r in records}
    assignments = assign_splits(records, groups, SplitSettings(val_fraction=0.2), seed=0)

    splits_per_group: dict[str, set[str]] = {}
    for a in assignments:
        splits_per_group.setdefault(a["dup_group"], set()).add(a["split"])
    assert all(len(s) == 1 for s in splits_per_group.values())
    val = sum(a["split"] == "val" for a in assignments)
    assert 36 <= val <= 44  # close to 20% of 200, in whole groups of 4
    assert check_no_leakage(assignments, records) == []


def test_leakage_check_catches_a_broken_split() -> None:
    records = [rec("a", sha="1" * 64), rec("b", sha="1" * 64)]
    assignments = [
        {"sample_id": "a", "split": "train", "exclusion_reason": None, "dup_group": "a"},
        {"sample_id": "b", "split": "val", "exclusion_reason": None, "dup_group": "b"},
    ]
    assert check_no_leakage(assignments, records) == [
        "1 identical files appear in more than one split"
    ]
