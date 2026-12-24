"""Regenerate the vector components of Figures 1, 4, 5 and 6 from the release."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from reproduce import ROOT, fingerprint, read
from spectral import _weights
from supplement import summarize
from validation import check, validate, PASSES

INK, TEAL, RUST, BLUE = "#162B3E", "#006960", "#9C421C", "#315A91"
GRID, PALE = "#D5E0E6", "#F2F6F8"
STYLE = {
    "pdf.fonttype": 42,
    "font.size": 9,
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
}


def release():
    locked = json.loads((ROOT / "data/checksums.json").read_text())
    tables = {name: read(name) for name in locked}
    for name, rows in tables.items():
        check(fingerprint(rows) == locked[name], name)
    validate(tables["scores.csv"], tables["trials.csv"], tables["digests.csv"])
    summary = summarize(tables)["pass_summary.csv"]
    return tables["scores.csv"], {
        (r["study"], r["group"], r["passes"]): r for r in summary
    }


def model():
    """Illustrative tube and source, with the actual analysis filter weights."""
    f = Figure(figsize=(2.82, 4.05))
    for y, label in [
        (0.947, "B   Excitation model"),
        (0.665, "C   Acoustic tube"),
        (0.321, "D   Band weights"),
    ]:
        f.text(0.02, y, label, size=10.2, weight="bold")
    a = f.add_axes([0.025, 0.79, 0.94, 0.112])
    t = np.linspace(0, 5, 1001)
    u = t % 1
    pulse = np.where(u < 0.68, np.sin(np.pi * (u / 0.68) ** 1.55) ** 2, 0)
    a.fill_between(t, 0, pulse, color="#F7DED0")
    a.plot(t, pulse, color=RUST, lw=1.35)
    a.margins(x=0)
    a.axis("off")
    f.text(0.02, 0.738, "Illustrative pulses for voiced speech", size=8)
    a = f.add_axes([0.025, 0.452, 0.94, 0.18])
    # Artificial profile, chosen only to show the 32 connected sections.
    r = np.interp(
        np.arange(32),
        [0, 3, 9, 14, 18, 21, 25, 29, 31],
        [0.24, 0.42, 0.95, 0.73, 0.31, 0.28, 0.85, 0.65, 0.46],
    )
    for i, radius in enumerate(r):
        a.add_patch(
            Rectangle((i, -radius), 1, 2 * radius, ec=TEAL, facecolor="#C6E5E0", lw=0.6)
        )
    a.annotate("", (31.9, 0), (0, 0), arrowprops={"color": INK, "arrowstyle": "->"})
    a.set(xlim=(-0.2, 32.2), ylim=(-1, 1))
    a.axis("off")
    f.text(0.02, 0.408, "Glottis", size=8)
    f.text(0.51, 0.408, "32 sections", ha="center", size=8, weight="bold")
    f.text(0.975, 0.408, "Lips", ha="right", size=8)
    a = f.add_axes([0.115, 0.114, 0.85, 0.161])
    w = _weights(16)
    hz = np.fft.rfftfreq(640, 1 / 16000)
    check(w.shape == (len(hz), 16) and np.allclose(w.sum(axis=1), 1), "weights")
    for i, v in enumerate(w.T):
        col = [BLUE, TEAL, RUST][i % 3]
        a.fill_between(hz / 1000, 0, v, color=col, alpha=0.08)
        a.plot(hz / 1000, v, color=col, lw=0.8)
    a.set(xticks=[0, 2, 4, 6, 8], xlim=(0, 8), ylim=(0, 1.04), yticks=[0, 1])
    a.spines[["top", "right"]].set_visible(False)
    a.set_xlabel("Frequency (kHz)", labelpad=2, size=8)
    return f


def sweep(rows):
    f = Figure(figsize=(6.4, 4.34))
    for k, (study, title) in enumerate([("6D", "VoxPopuli"), ("6C", "VCTK II")]):
        x = 0.076 + 0.493 * k
        f.text(x, 0.952, "AB"[k] + "   " + title, weight="bold", size=10)
        a = f.add_axes([x, 0.594, 0.404, 0.258])
        a.set(xlim=(0.7, 12.3), ylim=(0, 3), xticks=PASSES, yticks=[0, 1, 2, 3])
        a.grid(axis="y", lw=0.6, color=GRID)
        a.spines[["top", "right"]].set_visible(False)
        for field, color, shape, name in [
            ("waveform_db", TEAL, "o-", "Reanalyzed waveform"),
            ("internal_db", RUST, "s--", "Before synthesis"),
        ]:
            y = [rows[study, "challenge", n][field] for n in PASSES]
            a.plot(PASSES, y, shape, color=color, lw=1.45, ms=4, label=name)
        if k == 0:
            a.set_ylabel("RMS error (dB)", size=8)
            f.legend(
                *a.get_legend_handles_labels(),
                loc="center",
                bbox_to_anchor=(0.50, 0.909),
                ncol=2,
                fontsize=8,
                frameon=False,
            )
        a.set_xlabel("Passes", labelpad=1, size=8)
    f.text(
        0.016,
        0.446,
        "C   WER reduction from one pass (percentage points)",
        weight="bold",
        size=9.7,
    )
    a = f.add_axes([0.32, 0.129, 0.65, 0.258])
    labels, shifts = [], []
    for study, name in [("6D", "VoxPopuli"), ("6C", "VCTK II")]:
        for metric, rec in [("w2v_wer", "wav2vec"), ("vosk_wer", "Vosk")]:
            base = rows[study, "challenge", 1][metric]
            shifts.append(
                [base - rows[study, "challenge", n][metric] for n in PASSES[1:]]
            )
            labels.append(name + " / " + rec)
    cmap = LinearSegmentedColormap.from_list("gain", [RUST, "#FAF9F6", TEAL])
    norm = TwoSlopeNorm(0, -12, 12)
    a.pcolormesh(shifts, cmap=cmap, norm=norm, edgecolors="white", linewidth=1)
    for i, row in enumerate(shifts):
        for j, v in enumerate(row):
            a.text(
                j + 0.5,
                i + 0.5,
                f"{v:+.2f}" if v else "0.00",
                ha="center",
                va="center",
                color="white" if abs(v) > 7.4 else INK,
                size=8.5,
            )
    a.set_xticks(np.arange(6) + 0.5, PASSES[1:])
    a.set_yticks(np.arange(4) + 0.5, labels)
    a.invert_yaxis()
    a.spines[:].set_visible(False)
    a.set_xlabel("Passes", size=8, labelpad=1)
    f.text(0.022, 0.029, "Fewer errors (+)", size=8.3, weight="bold", color=TEAL)
    f.text(0.79, 0.029, "More errors (−)", size=8.3, weight="bold", color=RUST)
    return f


def changes(scores):
    pairs = {
        (int(r["subject"]), r["method"]): r
        for r in scores
        if r["study"] == "6D" and r["group"] != "original"
    }
    d = np.array(
        [
            [int(pairs[i, "B"][k]) - int(pairs[i, "R4"][k]) for k in ("w2v", "vosk")]
            for i in range(60)
        ]
    )
    voice = np.array([pairs[i, "B"]["group"] == "voice" for i in range(60)])
    check(tuple(d.sum(axis=0)) == (22, 14) and voice.sum() == 30, "paired changes")
    joint = np.zeros((3, 3), dtype=int)
    np.add.at(joint, tuple((1 - np.sign(d)).T), 1)
    check(joint.sum() == 60 and joint[0, 0] == 6 and joint[1, 1] == 19, "joint counts")
    return d[:, 0], voice, joint


def speakers(scores):
    delta, voice, joint = changes(scores)
    f = Figure(figsize=(6.4, 2.53))
    f.text(0.014, 0.936, "A   Edits saved with wav2vec", weight="bold", size=9.6)
    f.text(0.532, 0.936, "B   Direction by recognizer", weight="bold", size=9.6)
    a = f.add_axes([0.078, 0.21, 0.39, 0.535])
    bins = np.arange(delta.min(), delta.max() + 1)
    for mask, off, color, label in [
        (voice, -0.2, BLUE, "Voice"),
        (~voice, 0.2, TEAL, "Synthetic"),
    ]:
        counts = [(delta[mask] == v).sum() for v in bins]
        bars = a.bar(bins + off, counts, 0.38, color=color, label=label, zorder=2)
        a.bar_label(
            bars, labels=[str(x) if x else "" for x in counts], fontsize=8, padding=1
        )
    a.set(xticks=bins, yticks=[0, 5, 10, 15], ylim=(0, 20))
    a.set_ylabel("Targets", size=8)
    a.set_xlabel("5B edits − R4 edits", size=8, labelpad=2)
    a.grid(axis="y", color=GRID, lw=0.55)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(
        frameon=False,
        loc="lower center",
        ncol=2,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.98),
    )
    b = f.add_axes([0.681, 0.21, 0.295, 0.535])
    cmap = LinearSegmentedColormap.from_list("counts", [PALE, "#87C6BC", "#004C50"])
    b.pcolormesh(joint, cmap=cmap, vmin=0, vmax=20, edgecolors="white", linewidth=1.3)
    for i, j in np.ndindex(3, 3):
        n = joint[i, j]
        b.text(
            j + 0.5,
            i + 0.5,
            str(n),
            fontsize=11,
            ha="center",
            va="center",
            weight="bold",
            color="white" if n >= 14 else INK,
        )
    for ticks in (b.set_xticks, b.set_yticks):
        ticks([0.5, 1.5, 2.5], ["Fewer", "Same", "More"])
    b.set_xlabel("Vosk edits", size=8, labelpad=2)
    b.set_ylabel("wav2vec edits", size=8, labelpad=3)
    b.invert_yaxis()
    b.spines[:].set_visible(False)
    f.text(0.829, 0.815, "Number of targets", ha="center", size=8.5)
    return f


def components(scores):
    """Four-pass controls use 20 ms updates on the same VCTK I challenges."""
    f = Figure(figsize=(6.4, 2.18))
    a = f.add_axes([0.21, 0.235, 0.756, 0.53])

    def estimate(method):
        block = [
            r
            for r in scores
            if r["study"] == "6B" and r["group"] != "original" and r["method"] == method
        ]
        words = sum(int(r["words"]) for r in block)
        check(len(block) == 40 and words == 232, method)
        return 100 * sum(int(r["w2v"]) for r in block) / words

    base = estimate("B")
    a.axvline(base, color=INK, ls="--", lw=1)
    a.text(
        base, 1.78, "5B  %.2f%%" % base, ha="center", va="bottom", size=8, weight="bold"
    )
    for y, low, high in [(1, "T16", "T48"), (0, "E16", "C")]:
        wer16, wer48 = estimate(low), estimate(high)
        a.plot([wer16, wer48], [y, y], lw=1.6, color="#92A7AE", zorder=2)
        a.scatter([wer16], [y], s=54, color=BLUE, zorder=3, marker="s")
        a.scatter(
            [wer48],
            [y],
            s=58,
            edgecolors=TEAL,
            facecolors="white" if y else TEAL,
            linewidth=1.6,
            zorder=3,
        )
        for x, name in [(wer16, low), (wer48, high)]:
            label = {"C": "5C", "T48": "T48*"}.get(name, name)
            a.text(x, y + 0.24, f"{label}  {x:.2f}", va="bottom", ha="center", size=8)
    a.set(
        yticks=[0, 1],
        yticklabels=["Excitation", "Tube"],
        xticks=[40, 45, 50, 55, 60],
        xlim=(38.4, 60.6),
        ylim=(-0.37, 1.76),
    )
    a.spines[["left", "right", "top"]].set_visible(False)
    a.grid(axis="x", color=GRID, lw=0.62)
    a.set_xlabel("wav2vec 2.0 word error rate (%)", size=8, labelpad=2)
    f.text(
        0.014, 0.919, "VCTK I   /   40 challenged recordings", size=9.6, weight="bold"
    )
    f.text(0.62, 0.92, "■  16 bands", size=8.7, color=BLUE)
    f.text(0.807, 0.92, "●  48 bands", size=8.7, color=TEAL)
    return f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, required=True, help="New directory for vector PDFs"
    )
    out = p.parse_args().out
    scores, rows = release()
    out.mkdir(parents=True, exist_ok=False)
    with mpl.rc_context(STYLE):
        for name, fig in [
            ("model", model()),
            ("sweep", sweep(rows)),
            ("components", components(scores)),
            ("speakers", speakers(scores)),
        ]:
            fig.savefig(
                out / (name + ".pdf"),
                metadata={"CreationDate": None, "Creator": "Airway"},
            )


if __name__ == "__main__":
    main()
