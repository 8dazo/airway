"""Validate the released experimental design before any resampling."""

import math
import re
from collections import Counter

STUDIES = {
    "5C": ("L", 15, "front phase5b tract16 source16 source48"),
    "6A": ("I", 40, "input front geometry phase5b phase5c"),
    "6B": ("I", 40, "B C T16 T48 E16 E48s opus speex"),
    "6C": ("II", 30, "B R4 A1 H16 H48 C"),
    "6D": ("V", 60, "B R4"),
    "6E": ("V", 30, "input front full geometry B R4"),
    "7": ("V", 60, "B_gate R4_gate B_bypass R4_bypass"),
}
NOISE = ("white10", "white5", "pink10", "modulated10", "hum10")
PASSES = (1, 2, 3, 4, 6, 8, 12)
TRIAL = ("study", "subject", "group")
OUTPUT = (*TRIAL, "method")


def index(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        if key in result:
            raise ValueError(f"Duplicate {key}")
        result[key] = row
    return result


def check(ok, key):
    if not ok:
        raise ValueError(f"Invalid record or assignment: {key}")


def count(value):
    check(isinstance(value, str) and re.fullmatch("0|[1-9][0-9]*", value), value)
    return int(value)


def metrics(row):
    for field in ("w2v", "vosk"):
        count(row[field])  # Insertions can push edits above the word count.
    for k in ("stoi", "estoi", "dns"):
        absent = row["study"] == "6E" or (
            k == "dns" and row.get("method") in ("T16", "E16", "T48", "E48s")
        )
        if absent:
            check(row[k] == "", k)
        else:
            x = float(row[k])
            check(math.isfinite(x) and (k == "dns" or -1 <= x <= 1), k)


def byte_limits(study, method):
    if study == "6E" or method in ("input", "front"):
        return None
    sizes = {
        "geometry": (2492, 2496),
        "T48": (6096, 6100),
        "H48": (3698, 3700),
        "opus": (3624, 3624),
        "speex": (3700, 3700),
    }
    if method in ("source48", "C", "phase5c"):
        return 3604, 3604
    if method in ("source16", "E16", "E48s"):
        return 1204, 1204
    return sizes.get(method, (3696, 3700))


def validate(scores, trials, digests):
    sc = index(scores, OUTPUT)
    tr = index(trials, TRIAL)
    hashes = index(digests, OUTPUT)
    check(sc.keys() == hashes.keys(), "digest coverage")
    targets = {}
    shared = {}
    seen = 0
    for s, (panel, n, methods) in STUDIES.items():
        for i in range(n):
            j = 2 * i if s == "6E" else i
            target = f"{panel}-{j:02}"
            assigned = (
                "mixture" if s == "5C" else ("voice" if j % 2 == 0 else "synthetic")
            )
            for g in ("original", assigned):
                key = (s, str(i), g)
                check(key in tr, key)
                t = tr[key]
                cond = NOISE[(j // 2) % 5] if g == "synthetic" else g
                mask = ""
                if g == "voice":
                    mask = f"{panel}-M{j // 2:02}"
                if g == "mixture":
                    mask = f"L-M{i % 3:02}"
                check(
                    (t["target"], t["condition"], t["masker"]) == (target, cond, mask),
                    key,
                )
                allowed = {
                    "L": ["dev-other"],
                    "I": ["train"],
                    "II": ["train"],
                    "V": ["test", "validation"],
                }
                check(t["split"] in allowed[panel] and t["gate"] in ("0", "1"), key)
                samples = count(t["samples"])
                check(
                    24000 <= samples <= 48000
                    and count(t["pad"]) == (48000 - samples) // 2,
                    key,
                )
                check(shared.setdefault((target, g), t["gate"]) == t["gate"], key)
                for method in methods.split():
                    k = (*key, method)
                    check(k in sc, k)
                    r = sc[k]
                    h = hashes[k]
                    seen += 1
                    meta = (t["split"], samples, count(r["words"]))
                    check(
                        meta[2] >= (2 if s == "5C" else 3)
                        and targets.setdefault(target, meta) == meta,
                        k,
                    )
                    metrics(r)
                    limits = byte_limits(s, method)
                    check(
                        r["bytes"] == ""
                        if limits is None
                        else limits[0] <= count(r["bytes"]) <= limits[1],
                        k,
                    )
                    src = s
                    if (
                        s == "7"
                        and g != "voice"
                        and (method.endswith("_gate") or t["gate"] == "0")
                    ):
                        src = "6D"
                    check(h["source"] == src, k)
                    for col in ("packet_sha256", "pcm_sha256"):
                        blank = method in ("input", "front") or (
                            method == "full" and col == "packet_sha256"
                        )
                        check(
                            h[col] == ""
                            if blank
                            else re.fullmatch("[0-9a-f]{64}", h[col]),
                            k,
                        )
                    if method.startswith("R4") or method == "A1":
                        twin = (*key, "H16" if method == "A1" else "B" + method[2:])
                        check(
                            twin in sc
                            and h["packet_sha256"] == hashes[twin]["packet_sha256"]
                            and r["bytes"] == sc[twin]["bytes"],
                            k,
                        )
                    if (
                        s == "6E"
                        and method in ("B", "R4")
                        or s == "7"
                        and (src == "6D" or method.endswith("_gate"))
                    ):
                        orig = ("6D", str(j), g, method.split("_")[0])
                        for col in ("pcm_sha256", "packet_sha256"):
                            check(h[col] == hashes[orig][col], k)
                        check(r["w2v"] == sc[orig]["w2v"], k)
                        if src == "6D":
                            check(r["vosk"] == sc[orig]["vosk"], k)
    check(
        seen == len(sc) and len(tr) == 2 * sum(n for _, n, _ in STUDIES.values()),
        "unexpected rows",
    )
    check(
        Counter(v[0] for v in targets.values() if v[0] in ("test", "validation"))
        == {"test": 39, "validation": 21},
        "VoxPopuli splits",
    )
