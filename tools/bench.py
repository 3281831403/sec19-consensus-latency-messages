"""Benchmark the current consensus batching plan at two sizes.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from raftplan import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.85
SIZE_MAX = 384


def make_workload(scale):
    clusters = 12 if scale == "small" else 40
    rng = random.Random(20261119)
    samples = []
    for index in range(clusters):
        name = "c-%02d" % (index + 1)
        peers = 3 + 2 * (index % 2)
        proposals = 20 + rng.randrange(0, 41)
        budget = 4 if scale == "small" else 2 + rng.randrange(0, 7)
        samples.append({"cluster": name, "peers": peers, "proposals": proposals, "budget": budget})
    queries = [{"cluster": row["cluster"]} for row in samples]
    truth = [{"proposals": row["proposals"], "budget": row["budget"]} for row in samples]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="consensus batching benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    workload = make_workload(args.scale)
    model = fit(workload["samples"])
    data = serialize(model)
    preds = score(deserialize(data), workload["queries"])
    quality = quality_of(preds, workload["truth"])
    verdict = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
    print(
        "scale=%s clusters=%d quality=%.4f (min %.2f) size=%d (max %d) result=%s"
        % (
            args.scale,
            len(workload["samples"]),
            quality,
            QUALITY_MIN,
            len(data),
            SIZE_MAX,
            verdict,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())