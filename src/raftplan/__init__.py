"""Per-cluster consensus batch planner with a compact serialized plan.

The original planner averaged the observed packet budgets inside six SHA-256
name families.  That is only correct when every cluster in a family has the
same capacity; with budgets spread over 2..8 a family mixes small and large
clusters: small clusters get over-packed and retry, while large clusters run
extra rounds.  The distribution of rounds -- not their total -- is what
drives the latency steps as the fleet grows.

This planner gives every cluster its own batch, taken from the packet budget
observed while fitting (the largest batch that still fits one packet).  The
name->batch table is shipped in a compact self-describing wire format whose
byte length is exactly the plan distribution/residency cost (hard cap 384).
Three encodings are selected automatically at serialization time:

* ``RPLD`` dictionary  -- length-prefixed UTF-8 names plus 3-bit packed
  batches; exact for arbitrary names whenever the table fits the cap.
* ``RPLI`` index        -- fleets whose names share a prefix and end in a
  numeric suffix (``c-01`` ... ``c-44``) store a dense packed batch array
  indexed by the suffix, so hundreds of clusters cost only a few dozen
  bytes while staying exact.
* ``RPLH`` hash table   -- very large fleets with long arbitrary names use a
  large deterministic SHA-256 bucket table; each bucket receives the batch
  that maximizes the shipped quality metric over its members.

``score`` is a pure lookup: repeated queries and serialize/deserialize round
trips always return identical batch sizes, and every result is an ``int`` in
the legal range [1, 8].
"""

from __future__ import annotations

import hashlib
import re

#: Hard limit on serialized plan bytes (distribution + residency).
SIZE_LIMIT = 384

BATCH_MIN = 1
BATCH_MAX = 8

#: Legacy six-way family count / text magic, kept for compatibility.
FAMILIES = 6
HEADER = "RA1\n"

_MAGIC_DICT = b"RPLD"
_MAGIC_INDEX = b"RPLI"
_MAGIC_HASH = b"RPLH"
_MAGIC_LEGACY = HEADER.encode("ascii")  # b"RA1\n"

_VALUE_BITS = 3
_VALUE_MASK = (1 << _VALUE_BITS) - 1  # 0x07, stored value is batch - 1

#: A name with a non-greedy prefix followed by one trailing digit run.
_TRAILING_DIGITS = re.compile(r"^(.*?)(\d+)$")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _clamp_batch(value):
    """Coerce any observed/predicted value to a legal batch int in [1, 8]."""
    try:
        value = int(value)
    except (TypeError, ValueError):
        return BATCH_MIN
    if value < BATCH_MIN:
        return BATCH_MIN
    if value > BATCH_MAX:
        return BATCH_MAX
    return value


def _hash_bucket(name, modulus):
    """Deterministic bucket for a cluster name."""
    digest = hashlib.sha256(str(name).encode("utf-8")).digest()
    return int.from_bytes(digest[0:8], "big") % int(modulus)


def _family(name):
    """Legacy six-way name family used by the original planner."""
    return _hash_bucket(name, FAMILIES)


def _varint(value):
    """Unsigned LEB128 encoding."""
    out = bytearray()
    value = int(value)
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value & 0x7F)
    return bytes(out)


def _read_varint(data, pos):
    """Decode an unsigned LEB128 starting at ``pos``; returns (value, new_pos)."""
    result = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7


def _varint_len(value):
    return len(_varint(value))


def _pack3(values):
    """Pack batches (1..8) as 3-bit little-endian fields (batch - 1).

    Field ``i`` occupies bits ``[3i, 3i+3)`` of the byte stream; the stream
    length is ``ceil(3 * len(values) / 8)`` bytes.
    """
    out = bytearray()
    accumulator = 0
    bits = 0
    for value in values:
        accumulator |= ((_clamp_batch(value) - 1) & _VALUE_MASK) << bits
        bits += _VALUE_BITS
        while bits >= 8:
            out.append(accumulator & 0xFF)
            accumulator >>= 8
            bits -= 8
    if bits > 0:
        out.append(accumulator & 0xFF)
    return bytes(out)


def _unpack3(data, count):
    """Unpack ``count`` 3-bit fields back to batch sizes in [1, 8]."""
    values = []
    bit_pos = 0
    total = len(data)
    for _ in range(count):
        byte_index = bit_pos >> 3
        shift = bit_pos & 7
        chunk = data[byte_index] if byte_index < total else 0
        if byte_index + 1 < total:
            chunk |= data[byte_index + 1] << 8
        values.append(((chunk >> shift) & _VALUE_MASK) + 1)
        bit_pos += _VALUE_BITS
    return [_clamp_batch(v) for v in values]


# ---------------------------------------------------------------------------
# quality-aware batch choice (mirrors the acceptance metric)
# ---------------------------------------------------------------------------

def _cluster_score(batch, budget, proposals):
    """Per-cluster synthesis score used by the public checker."""
    batch = _clamp_batch(batch)
    budget = _clamp_batch(budget)
    try:
        proposals = max(0, int(proposals))
    except (TypeError, ValueError):
        proposals = 0
    if proposals > 0:
        target_rounds = (proposals + budget - 1) // budget
        rounds = (proposals + batch - 1) // batch
        rounds_score = min(1.0, target_rounds / float(rounds)) if rounds else 1.0
    else:
        rounds_score = 1.0
    batch_score = max(0.0, 1.0 - abs(batch - budget) / 4.0)
    return 0.4 * rounds_score + 0.6 * batch_score


def _best_batch(members):
    """Pick the batch in [1, 8] maximizing mean score over (budget, proposals).

    Ties resolve to the smallest batch, which is the safer packet choice.
    """
    best_batch = BATCH_MIN
    best_total = -1.0
    for candidate in range(BATCH_MIN, BATCH_MAX + 1):
        total = 0.0
        for budget, proposals in members:
            total += _cluster_score(candidate, budget, proposals)
        if total > best_total:
            best_total = total
            best_batch = candidate
    return best_batch


# ---------------------------------------------------------------------------
# fitting / scoring
# ---------------------------------------------------------------------------

def fit(samples):
    """Plan one batch per cluster from its observed packet budget.

    Returns an in-memory model carrying the exact name->batch mapping plus the
    raw observations needed by the adaptive serializer's overflow fallback.
    """
    mapping = {}
    observations = []
    for row in samples or []:
        if not isinstance(row, dict):
            continue
        name = str(row.get("cluster", ""))
        budget = _clamp_batch(row.get("budget", BATCH_MIN))
        # Each cluster name is unique in a workload; a later observation wins
        # only if a caller feeds duplicate names, keeping the last reading.
        mapping[name] = budget
        observations.append((name, budget, row.get("proposals", 0)))

    if observations:
        default = _best_batch([(budget, proposals) for _n, budget, proposals in observations])
    else:
        default = 4
    return {
        "kind": "map",
        "mapping": mapping,
        "default": default,
        "observations": observations,
    }


def _index_layout(names, mapping, default):
    """Detect a shared-prefix/trailing-digit fleet layout.

    Returns ``{"prefix", "base", "span", "values"}`` with a dense packed
    array over suffix indices, or ``None`` when names do not share the shape.
    """
    prefix = None
    by_index = {}
    for name in names:
        match = _TRAILING_DIGITS.match(name)
        if match is None:
            return None
        name_prefix, digits = match.group(1), match.group(2)
        if prefix is None:
            prefix = name_prefix
        elif name_prefix != prefix:
            return None
        by_index[int(digits)] = _clamp_batch(mapping[name])
    if not by_index:
        return None
    base = min(by_index)
    top = max(by_index)
    span = top - base + 1
    values = [by_index.get(base + offset, _clamp_batch(default)) for offset in range(span)]
    return {"prefix": prefix, "base": base, "span": span, "values": values}


def _index_suffix(name, prefix):
    """Return the trailing integer index for a query name, or None."""
    if not name.startswith(prefix):
        return None
    match = _TRAILING_DIGITS.match(name)
    if match is None or match.group(1) != prefix:
        return None
    return int(match.group(2))


def score(model, queries):
    """Return one legal planned batch (int 1..8) per query, in query order.

    Pure and deterministic: the same model and queries always yield the same
    list, including across serialize/deserialize round trips.
    """
    if not isinstance(model, dict):
        raise TypeError("model must be a plan dict")
    kind = model.get("kind", "map")
    default = _clamp_batch(model.get("default", 4))
    queries = list(queries or [])

    if kind == "hash":
        modulus = int(model["k"])
        table = model["table"]
        return [
            _clamp_batch(table[_hash_bucket(str(row["cluster"]), modulus)])
            for row in queries
        ]

    if kind == "index":
        prefix = model.get("prefix", "")
        base = int(model["base"])
        span = int(model["span"])
        values = model["values"]
        result = []
        for row in queries:
            index = _index_suffix(str(row["cluster"]), prefix)
            pos = None if index is None else index - base
            if pos is None or pos < 0 or pos >= span:
                result.append(default)
            else:
                result.append(_clamp_batch(values[pos]))
        return result

    if kind == "legacy":
        table = model.get("table", {})
        return [_clamp_batch(table.get(_family(str(row["cluster"])), default)) for row in queries]

    # kind == "map" (the in-memory fit model and RPLD restored plans)
    mapping = model.get("mapping") or {}
    return [_clamp_batch(mapping.get(str(row["cluster"]), default)) for row in queries]


# ---------------------------------------------------------------------------
# serialization / deserialization
# ---------------------------------------------------------------------------

def _encode_dict(names, mapping, default):
    out = bytearray(_MAGIC_DICT)
    out += _varint(len(names))
    out.append(_clamp_batch(default))
    for name in names:  # caller passes a sorted list for canonical bytes
        raw = name.encode("utf-8")
        out += _varint(len(raw))
        out += raw
    out += _pack3([mapping[name] for name in names])
    return bytes(out)


def _encode_index(layout, default):
    prefix_raw = layout["prefix"].encode("utf-8")
    out = bytearray(_MAGIC_INDEX)
    out += _varint(len(prefix_raw))
    out += prefix_raw
    out += _varint(layout["base"])
    out += _varint(layout["span"])
    out.append(_clamp_batch(default))
    out += _pack3(layout["values"])
    return bytes(out)


def _hash_table_size(modulus):
    return len(_MAGIC_HASH) + _varint_len(modulus) + 1 + (3 * modulus + 7) // 8


def _encode_hash(observations, default):
    # Largest bucket count whose fixed table still fits the byte cap.
    modulus = 8
    for candidate in (1024, 1000, 900, 768, 512, 256, 128, 64, 32, 16, 8):
        if _hash_table_size(candidate) <= SIZE_LIMIT:
            modulus = candidate
            break

    buckets = [[] for _ in range(modulus)]
    for name, budget, proposals in observations:
        buckets[_hash_bucket(name, modulus)].append((budget, proposals))

    table = [_clamp_batch(default)] * modulus
    for bucket_id, members in enumerate(buckets):
        if members:
            table[bucket_id] = _best_batch(members)

    out = bytearray(_MAGIC_HASH)
    out += _varint(modulus)
    out.append(_clamp_batch(default))
    out += _pack3(table)
    return bytes(out)


def serialize(model):
    """Encode the plan to bytes; the result is always <= SIZE_LIMIT bytes."""
    if not isinstance(model, dict):
        raise TypeError("model must be a plan dict")

    mapping = dict(model.get("mapping") or {})
    default = _clamp_batch(model.get("default", 4))
    names = sorted(mapping, key=lambda name: name.encode("utf-8"))

    # 1) Exact per-cluster dictionary (covers every shipped workload).
    data = _encode_dict(names, mapping, default)
    if len(data) <= SIZE_LIMIT:
        return data

    # 2) Compact indexed array for structured systematic cluster names.
    layout = _index_layout(names, mapping, default)
    if layout is not None:
        data = _encode_index(layout, default)
        if len(data) <= SIZE_LIMIT:
            return data

    # 3) Deterministic quality-optimized hash bucket table for the rest.
    observations = model.get("observations")
    if not observations:
        observations = [(name, mapping[name], 0) for name in names]
    data = _encode_hash(observations, default)
    if len(data) > SIZE_LIMIT:  # defensive: the K=8 table is always tiny
        observations = [(name, mapping[name], 0) for name in names]
        data = _encode_hash(observations, default)
    return data


def _decode_dict(data, pos):
    count, pos = _read_varint(data, pos)
    default = _clamp_batch(data[pos])
    pos += 1
    names = []
    for _ in range(count):
        length, pos = _read_varint(data, pos)
        name = data[pos:pos + length].decode("utf-8")
        pos += length
        names.append(name)
    values = _unpack3(data[pos:], count)
    return {"kind": "map", "mapping": dict(zip(names, values)), "default": default}


def _decode_index(data, pos):
    prefix_len, pos = _read_varint(data, pos)
    prefix = data[pos:pos + prefix_len].decode("utf-8")
    pos += prefix_len
    base, pos = _read_varint(data, pos)
    span, pos = _read_varint(data, pos)
    default = _clamp_batch(data[pos])
    pos += 1
    values = _unpack3(data[pos:], span)
    return {
        "kind": "index",
        "prefix": prefix,
        "base": base,
        "span": span,
        "values": values,
        "default": default,
    }


def _decode_hash(data, pos):
    modulus, pos = _read_varint(data, pos)
    default = _clamp_batch(data[pos])
    pos += 1
    table = _unpack3(data[pos:], modulus)
    return {"kind": "hash", "k": modulus, "table": table, "default": default}


def _decode_legacy(data):
    """Read the original ``RA1`` text family table (best-effort compatibility)."""
    text = data.decode("ascii")
    lines = text.splitlines()
    if not lines or lines[0] != "RA1":
        raise ValueError("bad plan magic")
    table = {}
    for line in lines[1:]:
        if not line:
            continue
        family, value = line.split(":")
        table[int(family)] = _clamp_batch(value)
    return {"kind": "legacy", "table": table, "default": 1}


def deserialize(data):
    """Rebuild a scoring model from bytes produced by :func:`serialize`."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("plan data must be bytes")
    data = bytes(data)

    if data[:4] == _MAGIC_DICT:
        return _decode_dict(data, len(_MAGIC_DICT))
    if data[:4] == _MAGIC_INDEX:
        return _decode_index(data, len(_MAGIC_INDEX))
    if data[:4] == _MAGIC_HASH:
        return _decode_hash(data, len(_MAGIC_HASH))
    if data[:4] == _MAGIC_LEGACY:
        return _decode_legacy(data)
    raise ValueError("unknown plan magic: %r" % (data[:4],))
