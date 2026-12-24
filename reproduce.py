"""Recalculate matched estimates and the LaTeX plots in Figures 2 and 3."""

import argparse
import csv
import hashlib
import json
from validation import check, index, validate
from supplement import summarize, sensitivity
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = {
    "5C": 95301,
    "6A": 96001,
    "6B": 96002,
    "6C": 96003,
    "6D": 96004,
    "6E": 96005,
    "7": 97001,
}
DRAWS = 10000


def read(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if (
            not rows
            or len(set(reader.fieldnames)) != len(reader.fieldnames)
            or any(None in r or None in r.values() for r in rows)
        ):
            raise ValueError(f"Malformed table: {name}")
        return rows


def fingerprint(rows):
    """Check published values independently of CSV ordering or line endings."""
    records = sorted(
        json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows
    )
    return hashlib.sha256("\n".join(records).encode()).hexdigest()


def draws(study, group, records):
    """Keep matched subjects and resample within voice and pooled synthetic strata."""
    rng = np.random.default_rng(SEEDS[study])
    n = len(records)
    if study in ("5C", "6E"):
        return rng.integers(n, size=(DRAWS, n))
    if study == "7":
        # This design draws both strata once, even for subgroup estimates.
        voice, noise = [rng.integers(30, size=(DRAWS, 30)) for _ in range(2)]
        if group == "voice":
            return voice
        if group == "synthetic":
            return noise
        return np.column_stack((2 * voice, 2 * noise + 1))
    samples = []
    for parity in (0, 1):
        ids = [i for i, r in enumerate(records) if int(r["subject"]) % 2 == parity]
        if ids:
            samples.append(rng.choice(ids, (DRAWS, len(ids))))
    return np.column_stack(samples)


def estimate(rows, spec):
    study, group, k = spec["study"], spec["group"], spec["metric"]
    direction = spec.get("direction", "gain")

    def collect(method, condition):
        selected = [
            r
            for r in rows
            if r["study"] == study
            and r["method"] == method
            and (
                r["group"] == condition
                or (condition == "challenge" and r["group"] in ("voice", "synthetic"))
            )
        ]
        return sorted(selected, key=lambda r: int(r["subject"]))

    a = collect(spec["control"], group)
    ids = [r["subject"] for r in a]
    check(len(set(ids)) == len(a) == int(spec["n"]) and len(a) > 0, spec)
    w = np.array([int(r["words"]) for r in a])
    check(min(w) > 0 and w.sum() == int(spec["words"]), spec)

    def values(method, condition):
        b = collect(method, condition)
        check(
            [(r["subject"], r["words"]) for r in a]
            == [(r["subject"], r["words"]) for r in b],
            spec,
        )
        if condition == group:
            check([r["group"] for r in a] == [r["group"] for r in b], spec)
        v = np.array([float(r[k]) for r in b])
        check(np.isfinite(v).all(), spec)
        return v

    def reduction(condition):
        return values(spec["control"], condition) - values(spec["candidate"], condition)

    if direction == "absolute_wer":
        delta = values(spec["control"], group)
    elif direction == "challenge_minus_original_gain":
        delta = reduction(group) - reduction("original")
    elif direction == "later_minus_earlier":
        delta = -reduction(group)
    elif direction == "gain":
        delta = reduction(group)
    else:
        raise ValueError(f"Unknown direction: {direction}")
    ix = draws(study, group, a)
    if k in ("w2v", "vosk"):
        point = 100 * delta.sum() / w.sum()
        distribution = 100 * delta[ix].sum(axis=1) / w[ix].sum(axis=1)
    else:
        point = -delta.mean()
        distribution = -delta[ix].mean(axis=1)
    tail = (100 - float(spec["level"])) / 2
    check(0 < tail < 50, spec)
    low, high = np.percentile(distribution, [tail, 100 - tail])
    return point, low, high


def forest(series, ticks):
    H = 20 * len(series) + 34

    def X(v):
        return 145 + 167 * (v - ticks[0]) / (ticks[-1] - ticks[0])

    lines = [
        r"\begingroup\setlength{\unitlength}{1pt}\sffamily\small",
        rf"\begin{{picture}}(455,{H})",
    ]

    def add(x, y, t):
        lines.append(rf"\put({x:.3f},{y:.3f}){{{t}}}")

    def label(x, y, s, align="l"):
        add(x, y, rf"\makebox(0,0)[{align}]{{{s}}}")

    label(0, H - 7, r"\bfseries Comparison")
    label(229, H - 7, r"\bfseries WER reduction (pp)", "c")
    label(454, H - 7, r"\bfseries Estimate [95\% CI]", "r")
    for t in ticks:
        col = "gray" if t == 0 else "grid"
        add(X(t), 14, rf"\color{{{col}}}\rule{{0.55pt}}{{{H - 30}pt}}")
        label(X(t), 6, "$" + str(t) + "$", "c")
    for i, (name, (pt, lo, hi), col) in enumerate(series):
        check(ticks[0] <= lo <= pt <= hi <= ticks[-1], name)
        y = H - 26 - 20 * i
        label(0, y, name)
        label(454, y, "$" + rf"{pt:.2f}\;[{lo:.2f},\,{hi:.2f}]$", "r")
        add(X(lo), y - 0.65, rf"\color{{{col}}}\rule{{{X(hi) - X(lo):.3f}pt}}{{1.3pt}}")
        for end in [lo, hi]:
            add(X(end) - 0.55, y - 3, rf"\color{{{col}}}\rule{{1.1pt}}{{6pt}}")
        add(X(pt) - 3, y - 3, rf"\color{{{col}}}\rule{{6pt}}{{6pt}}")
    return "\n".join(lines + [r"\end{picture}\endgroup"])


models = [("w2v", "wav2vec", "teal"), ("vosk", "Vosk", "rust")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="Write regenerated CSV and LaTeX figure fragments into a new folder",
    )
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="Also run one million paired bootstrap draws for 6D and the 7 voice diagnostic",
    )
    args = parser.parse_args()
    locked = json.loads((ROOT / "data/checksums.json").read_text())
    expected = {
        name + ".csv"
        for name in (
            "scores",
            "trials",
            "digests",
            "contrasts",
            "additional",
            "passes",
            "clipping",
        )
    }
    check(set(locked) == expected, "checksum manifest")
    tables = {name: read(name) for name in locked}
    scores = tables["scores.csv"]
    specs = tables["contrasts.csv"]
    extra = tables["additional.csv"]
    validate(scores, tables["trials.csv"], tables["digests.csv"])
    for name, rows in tables.items():
        check(
            fingerprint(rows) == locked[name], name + " differs from the released data"
        )
    check(len(specs) == 35 and len(extra) == 5, "result coverage")
    fields = ("study", "group", "control", "candidate", "metric")
    estimates = {}
    for key, r in list(index(specs, fields).items()) + list(
        index(extra, fields + ("direction",)).items()
    ):
        values = estimate(scores, r)
        columns = ("estimate" if "direction" in r else "gain", "low", "high")
        np.testing.assert_allclose(
            values,
            [float(r[f]) for f in columns],
            atol=1e-9,
            rtol=1e-10,
            err_msg=str(key),
            equal_nan=False,
        )
        estimates[key] = values
        r.update(zip(columns, values))
    outputs = summarize(tables)
    if args.sensitivity:
        outputs["sensitivity.csv"] = sensitivity(scores)
        for r in outputs["sensitivity.csv"]:
            print(
                f"{r['study']} {r['metric']} 1M draws: {r['gain']:+.2f} pp [{r['low']:+.2f}, {r['high']:+.2f}]"
            )
    outputs.update({"contrasts.csv": specs, "additional.csv": extra})
    four = [
        (label + " / " + rec, estimates[s, "challenge", "B", "R4", k], col)
        for s, label in [("6C", "VCTK II"), ("6D", "VoxPopuli")]
        for k, rec, col in models
    ]
    bypass = [
        (label + " / " + rec, estimates["7", g, "B_gate", "B_bypass", k], col)
        for g, label in [
            ("voice", "Competing voice"),
            ("synthetic", "Synthetic noise"),
            ("challenge", "Both challenges"),
            ("original", "Original"),
        ]
        for k, rec, col in models
    ]
    figures = [forest(four, range(-10, 16, 5)), forest(bypass, range(-30, 41, 10))]
    paper = (ROOT / "paper/Airway.tex").read_text(encoding="utf-8")
    if any(fig not in paper for fig in figures):
        raise ValueError("Figure mismatch")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for i, fig in enumerate(figures, 2):
            (args.out / f"figure-{i}.tex").write_text(fig + "\n", encoding="utf-8")
        for name, records in outputs.items():
            with (args.out / name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(records[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(records)
    print(
        "Verified 2,630 scores, 35 paired estimates, five additional intervals and both forest plots."
    )
    print("Checked 1,260 pass-sweep outputs and 360 matched baseline/R4 audio hashes.")
    for name, (point, lo, hi), _ in four:
        print(f"{name:<24} {point:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
