"""Recalculate matched estimates and the LaTeX plots in Figures 2 and 3."""

import argparse
import csv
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
DRAWS = 100000


def read(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def draws(study, group, records):
    """Resample matched subjects within voice / pooled-synthetic strata.

    Even subject indices received a competing voice and odd indices one of
    five synthetic disturbances; the synthetic subtypes are pooled into one
    stratum (scores.csv has no subtype column). Original-condition rows are
    stratified by the same assigned parity. Studies 5C and 6E contain a
    single condition and are resampled unstratified.
    """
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

    def collect(method):
        return [
            r
            for r in rows
            if r["study"] == study
            and r["method"] == method
            and (
                r["group"] == group
                or (group == "challenge" and r["group"] in ("voice", "synthetic"))
            )
        ]

    a, b = collect(spec["control"]), collect(spec["candidate"])

    def keys(rs):
        return [(r["subject"], r["words"]) for r in rs]

    if (
        keys(a) != keys(b)
        or len(a) != int(spec["n"])
        or len({r["subject"] for r in a}) != len(a)
    ):
        raise ValueError(f"Unpaired records for {spec}")
    w = np.array([int(r["words"]) for r in a])
    if min(w) < 1 or w.sum() != int(spec["words"]):
        raise ValueError("Invalid reference count")
    ix = draws(study, group, a)
    delta = np.array(
        [float(control[k]) - float(candidate[k]) for control, candidate in zip(a, b)]
    )
    if k in ("w2v", "vosk"):
        point = 100 * delta.sum() / w.sum()
        distribution = 100 * delta[ix].sum(axis=1) / w[ix].sum(axis=1)
    else:
        point = -delta.mean()
        distribution = -delta[ix].mean(axis=1)
    tail = (100 - float(spec["level"])) / 2
    low, high = np.percentile(distribution, [tail, 100 - tail])
    return point, low, high


def collect(rows, study, group, method):
    return [
        r
        for r in rows
        if r["study"] == study
        and r["method"] == method
        and (
            r["group"] == group
            or (group == "challenge" and r["group"] in ("voice", "synthetic"))
        )
    ]


def _paired_wer(rows, study, group, control, candidate, ix):
    """Pooled WER reduction (pp) and its bootstrap distribution for given draws."""
    a, b = collect(rows, study, group, control), collect(rows, study, group, candidate)
    if [(r["subject"], r["words"]) for r in a] != [
        (r["subject"], r["words"]) for r in b
    ]:
        raise ValueError(f"Unpaired records for {study} {group} {control} {candidate}")
    w = np.array([int(r["words"]) for r in a])
    delta = np.array([float(x["w2v"]) - float(y["w2v"]) for x, y in zip(a, b)])
    point = 100 * delta.sum() / w.sum()
    distribution = 100 * delta[ix].sum(axis=1) / w[ix].sum(axis=1)
    return point, distribution, a


def _interval(point, distribution):
    low, high = np.percentile(distribution, [2.5, 97.5])
    return point, low, high


def derived_checks(rows):
    """Three intervals printed in the paper that are not single contrasts.

    Each uses the study seed and the same stratified draws as the paired
    contrasts. The interactions reuse one set of subject draws for the
    challenged and original conditions, so the difference is paired.
    """
    checks = {}
    records = collect(rows, "6A", "challenge", "phase5b")
    w = np.array([int(r["words"]) for r in records])
    edits = np.array([float(r["w2v"]) for r in records])
    ix = draws("6A", "challenge", records)
    checks["VCTK I 5B WER (single arm)"] = _interval(
        100 * edits.sum() / w.sum(),
        100 * edits[ix].sum(axis=1) / w[ix].sum(axis=1),
    )
    for label, study, control, candidate in [
        ("VoxPopuli challenge-minus-original R4 gain", "6D", "B", "R4"),
        ("VCTK I challenge-minus-original T16 gain", "6B", "B", "T16"),
    ]:
        challenge_records = collect(rows, study, "challenge", control)
        ix = draws(study, "challenge", challenge_records)
        point_c, dist_c, _ = _paired_wer(rows, study, "challenge", control, candidate, ix)
        point_o, dist_o, _ = _paired_wer(rows, study, "original", control, candidate, ix)
        checks[label] = _interval(point_c - point_o, dist_c - dist_o)
    return checks


# Expected values for derived_checks(), at DRAWS=100000 with the study seeds.
DERIVED_EXPECTED = {
    "VCTK I 5B WER (single arm)": (
        53.87931034482759,
        45.18828451882845,
        62.869198312236286,
    ),
    "VoxPopuli challenge-minus-original R4 gain": (
        0.24937655860349128,
        -5.445544554455447,
        6.117021276595745,
    ),
    "VCTK I challenge-minus-original T16 gain": (
        9.482758620689655,
        2.2123893805309733,
        17.105263157894736,
    ),
}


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
        assert ticks[0] <= lo <= pt <= hi <= ticks[-1]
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
    args = parser.parse_args()
    scores = read("scores.csv")
    specs = read("contrasts.csv")
    if len(scores) != 2630 or len(specs) != 37:
        raise ValueError("Unexpected number of records")
    if len(
        {(r["study"], r["subject"], r["group"], r["method"]) for r in scores}
    ) != len(scores):
        raise ValueError("Repeated record")
    estimates = {}
    for r in specs:
        key = tuple(
            r[field] for field in ["study", "group", "control", "candidate", "metric"]
        )
        values = estimate(scores, r)
        np.testing.assert_allclose(
            values,
            [float(r[f]) for f in ["gain", "low", "high"]],
            atol=1e-9,
            rtol=1e-10,
            err_msg=str(key),
        )
        estimates[key] = values
        r.update(zip(["gain", "low", "high"], values))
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
    derived = derived_checks(scores)
    for label, values in derived.items():
        np.testing.assert_allclose(
            values,
            DERIVED_EXPECTED[label],
            atol=1e-9,
            rtol=1e-10,
            err_msg=label,
        )
    figures = [forest(four, range(-10, 16, 5)), forest(bypass, range(-30, 41, 10))]
    paper = (ROOT / "paper/Airway.tex").read_text(encoding="utf-8")
    if any(fig not in paper for fig in figures):
        raise ValueError("Figure mismatch")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for i, fig in enumerate(figures, 2):
            (args.out / f"figure-{i}.tex").write_text(fig + "\n", encoding="utf-8")
        with (args.out / "contrasts.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=specs[0].keys())
            writer.writeheader()
            writer.writerows(specs)
    print(
        "Verified 2,630 score rows, 37 paired estimates with intervals, "
        "3 derived checks, and both forest plots."
    )
    for name, (point, lo, hi), _ in four:
        print(f"{name:<24} {point:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]")
    for label, (point, lo, hi) in derived.items():
        print(f"{label}: {point:.2f}  [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()
