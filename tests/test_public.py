"""Public multi-objective checks for the consensus batch planner.

Every check asserts the batching quality and the serialized plan size in the
same run.  Each cluster reports the largest batch that still fits one packet;
a plan that uses one family of batches for all clusters either wastes rounds or
overruns the packet budget.  Quality mixes both effects, so only a plan with the
right batch for each cluster passes.
"""

from __future__ import annotations

import random

from raftplan import deserialize, fit, score, serialize

QUALITY_MIN = 0.85
SIZE_MAX = 384
CLUSTERS = 40


def make_workload(seed, clusters=CLUSTERS, budget_lo=2, budget_hi=8):
    """Deterministic cluster shapes, packet budgets and flush sizes."""
    rng = random.Random(seed)
    samples = []
    for index in range(clusters):
        name = "c-%02d" % (index + 1)
        peers = 3 + 2 * ((index + seed) % 2)
        proposals = 20 + rng.randrange(0, 41)
        budget = budget_lo + rng.randrange(0, budget_hi - budget_lo + 1)
        samples.append(
            {"cluster": name, "peers": peers, "proposals": proposals, "budget": budget}
        )
    queries = [{"cluster": row["cluster"]} for row in samples]
    truth = [{"proposals": row["proposals"], "budget": row["budget"]} for row in samples]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    """Rounds against the packet sized target, plus how close the batch is."""
    scores = []
    for pred, real in zip(preds, truth):
        proposals = int(real["proposals"])
        budget = int(real["budget"])
        batch = max(1, min(8, int(pred)))
        target_rounds = (proposals + budget - 1) // budget
        rounds = (proposals + batch - 1) // batch
        rounds_score = min(1.0, target_rounds / float(rounds))
        batch_score = max(0.0, 1.0 - abs(batch - budget) / 4.0)
        scores.append(0.4 * rounds_score + 0.6 * batch_score)
    return sum(scores) / len(scores)


def build(seed, clusters=CLUSTERS, budget_lo=2, budget_hi=8):
    workload = make_workload(seed, clusters, budget_lo, budget_hi)
    model = fit(workload["samples"])
    data = serialize(model)
    restored = deserialize(data)
    preds = score(restored, workload["queries"])
    assert isinstance(preds, list) and len(preds) == len(workload["queries"])
    assert all(isinstance(value, int) and 1 <= value <= 8 for value in preds)
    assert score(restored, workload["queries"]) == preds
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, clusters=CLUSTERS, budget_lo=2, budget_hi=8):
    quality, size = build(seed, clusters, budget_lo, budget_hi)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)
    return quality, size


CASES = {
    "baseline": {"seed": 91},
    "wide_budgets": {"seed": 92, "budget_lo": 1, "budget_hi": 8},
    "low_budgets": {"seed": 93, "budget_lo": 2, "budget_hi": 6},
    "high_budgets": {"seed": 94, "budget_lo": 4, "budget_hi": 8},
    "large_cluster": {"seed": 95, "clusters": 44},
}


def test_baseline_batches():
    assert_balanced(**CASES["baseline"])


def test_wide_budget_range():
    assert_balanced(**CASES["wide_budgets"])


def test_low_budget_range():
    assert_balanced(**CASES["low_budgets"])


def test_high_budget_range():
    assert_balanced(**CASES["high_budgets"])


def test_large_cluster():
    assert_balanced(**CASES["large_cluster"])