"""Batch planner for a consensus cluster.

Every cluster keeps a small batch plan.  The plan is stored per family of
clusters so the shipped table has a fixed size, and families are spread by
cluster name.
"""

from __future__ import annotations

import hashlib

HEADER = "RA1\n"
FAMILIES = 6


def _family(name):
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[0:8], "big") % FAMILIES


def fit(samples):
    """Average the observed batch budgets inside each cluster family."""
    grouped = {}
    for row in samples:
        budget = max(1, min(8, int(row["budget"])))
        grouped.setdefault(_family(str(row["cluster"])), []).append(budget)
    table = {}
    for family, values in grouped.items():
        table[family] = max(1, min(8, int(round(sum(values) / float(len(values))))))
    return {"table": table}


def score(model, queries):
    """Return the planned batch size of each cluster family."""
    table = model["table"]
    return [table.get(_family(str(row["cluster"])), 1) for row in queries]


def serialize(model):
    """Encode one batch size per family; the length is the memory cost."""
    lines = ["%d:%d" % (family, value) for family, value in sorted(model["table"].items())]
    return (HEADER + "\n".join(lines)).encode("ascii")


def deserialize(data):
    """Rebuild the batching plan from the serialized bytes."""
    text = data.decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != "RA1":
        raise ValueError("bad magic")
    table = {}
    for line in lines[1:]:
        if not line:
            continue
        family, value = line.split(":")
        table[int(family)] = int(value)
    return {"table": table}