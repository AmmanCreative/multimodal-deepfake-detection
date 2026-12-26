"""Leakage-safe train / validation / test splits.

Rules, applied in order:

1. Files that do not decode are excluded.
2. Duplicate groups that contain both real and fake samples are excluded,
   because their label is ambiguous.
3. Published test samples stay in the test set. Any training sample that
   duplicates one is excluded, so the test set is never seen during training.
4. Exact byte copies keep one member; the rest are excluded.
5. The published training split is divided into train and validation by whole
   duplicate groups, balanced per label and generator, using a seeded hash so
   the result does not depend on row order.
"""

import hashlib
from collections import Counter, defaultdict
from typing import Any

import pyarrow as pa

from mdd.data.settings import SplitSettings

TRAIN, VAL, TEST, EXCLUDED = "train", "val", "test", "excluded"

SPLIT_SCHEMA = pa.schema(
    [
        pa.field("sample_id", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("exclusion_reason", pa.string(), nullable=True),
        pa.field("dup_group", pa.string(), nullable=False),
    ]
)


def _order_key(seed: int, group: str) -> str:
    return hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()


def assign_splits(
    records: list[dict[str, Any]],
    groups: dict[str, str],
    settings: SplitSettings,
    seed: int,
) -> list[dict[str, Any]]:
    """Return one row per record with its split and, if excluded, why."""
    records = sorted(records, key=lambda r: r["sample_id"])
    test_sources = set(settings.test_source_splits)
    members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        members[groups[record["sample_id"]]].append(record)

    split: dict[str, str] = {}
    reason: dict[str, str | None] = {}

    def exclude(record: dict[str, Any], why: str) -> None:
        split[record["sample_id"]] = EXCLUDED
        reason[record["sample_id"]] = why

    # Rules 1-3.
    for group in members.values():
        mixed_labels = len({r["label"] for r in group}) > 1
        has_test = any(r["source_split"] in test_sources for r in group)
        for record in group:
            if not record["decode_ok"]:
                exclude(record, "decode_failed")
            elif mixed_labels:
                exclude(record, "cross_label_duplicate")
            elif has_test and record["source_split"] not in test_sources:
                exclude(record, "duplicate_of_test")
            elif record["source_split"] in test_sources:
                split[record["sample_id"]] = TEST
                reason[record["sample_id"]] = None

    # Rule 4.
    seen_sha: set[tuple[str, str]] = set()
    for record in records:
        sid = record["sample_id"]
        if split.get(sid) == EXCLUDED:
            continue
        bucket = "test" if split.get(sid) == TEST else "train"
        key = (bucket, record["sha256"])
        if key in seen_sha:
            exclude(record, "exact_duplicate")
        seen_sha.add(key)

    # Rule 5: whole groups, stratified by the label and generator of their first member.
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    sizes: Counter[str] = Counter()
    for group_id, group in members.items():
        open_members = [r for r in group if r["sample_id"] not in split]
        if open_members:
            strata[(open_members[0]["label"], open_members[0]["generator"])].append(group_id)
            sizes[group_id] = len(open_members)

    for group_ids in strata.values():
        target = round(settings.val_fraction * sum(sizes[g] for g in group_ids))
        taken = 0
        for group_id in sorted(group_ids, key=lambda g: _order_key(seed, g)):
            destination = VAL if taken < target else TRAIN
            if destination == VAL:
                taken += sizes[group_id]
            for record in members[group_id]:
                if record["sample_id"] not in split:
                    split[record["sample_id"]] = destination
                    reason[record["sample_id"]] = None

    return [
        {
            "sample_id": r["sample_id"],
            "split": split[r["sample_id"]],
            "exclusion_reason": reason[r["sample_id"]],
            "dup_group": groups[r["sample_id"]],
        }
        for r in records
    ]


def check_no_leakage(assignments: list[dict[str, Any]], records: list[dict[str, Any]]) -> list[str]:
    """Independent checks on the final splits. Returns a list of problems."""
    sha = {r["sample_id"]: r["sha256"] for r in records}
    used = [a for a in assignments if a["split"] != EXCLUDED]
    problems = []

    splits_of_group: dict[str, set[str]] = defaultdict(set)
    splits_of_sha: dict[str, set[str]] = defaultdict(set)
    for a in used:
        splits_of_group[a["dup_group"]].add(a["split"])
        splits_of_sha[sha[a["sample_id"]]].add(a["split"])

    spread = [g for g, s in splits_of_group.items() if len(s) > 1]
    if spread:
        problems.append(f"{len(spread)} duplicate groups appear in more than one split")
    copied = [h for h, s in splits_of_sha.items() if len(s) > 1]
    if copied:
        problems.append(f"{len(copied)} identical files appear in more than one split")
    if len(assignments) != len(records):
        problems.append("not every record has a split assignment")
    return problems


def summarise_splits(
    assignments: list[dict[str, Any]], records: list[dict[str, Any]]
) -> dict[str, Any]:
    record = {r["sample_id"]: r for r in records}
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for a in assignments:
        r = record[a["sample_id"]]
        table[a["split"]][f"{r['label']}/{r['generator']}"] += 1
    return {
        "counts": {s: sum(c.values()) for s, c in sorted(table.items())},
        "by_label_and_generator": {s: dict(sorted(c.items())) for s, c in sorted(table.items())},
        "exclusions": dict(
            Counter(a["exclusion_reason"] for a in assignments if a["exclusion_reason"])
        ),
    }
