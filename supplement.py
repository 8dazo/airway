"""Descriptive pass sweep and paired recognition checks on the released scores."""

from collections import Counter
import numpy as np
from validation import check, index, metrics, count, OUTPUT, TRIAL, PASSES


def flip(differences):
    """Exact two-sided probability under independent exchanges within pairs."""
    ways = {0: 1}
    for v in differences:
        if v == 0:
            continue
        nxt = Counter()
        for total, n in ways.items():
            nxt[total + int(v)] += n
            nxt[total - int(v)] += n
        ways = nxt
    observed = abs(sum(differences))
    return sum(n for x, n in ways.items() if abs(x) >= observed) / sum(ways.values())


def summarize(tables):
    sc = index(tables["scores.csv"], OUTPUT)
    hashes = index(tables["digests.csv"], OUTPUT)
    sweep = index(tables["passes.csv"], (*TRIAL, "passes"))
    clips = index(tables["clipping.csv"], TRIAL)
    trials = [k for k in index(tables["trials.csv"], TRIAL) if k[0] in ("6C", "6D")]
    check(
        set(trials) == set(clips) and len(sweep) == len(trials) * len(PASSES),
        "supplement coverage",
    )
    for key in trials:
        r = clips[key]
        check(
            count(r["codes"]) == 2400
            and count(r["low"]) <= count(r["endpoint_low"])
            and count(r["high"]) <= count(r["endpoint_high"])
            and int(r["endpoint_low"]) + int(r["endpoint_high"]) <= 2400,
            key,
        )
        for k in PASSES:
            idx = (*key, str(k))
            check(idx in sweep, idx)
            a = sweep[idx]
            metrics(a)
            check(a["words"] == sc[(*key, "B")]["words"], idx)
            for m in ["internal_db", "waveform_db", "spectral_ms", "render_ms"]:
                check(0 < float(a[m]) < float("inf"), idx)
            if k in (1, 4):
                old = (*key, "B" if k == 1 else "R4")
                check(
                    a["pcm_sha256"] == hashes[old]["pcm_sha256"]
                    and a["w2v"] == sc[old]["w2v"]
                    and a["w2v_changed"] == "0",
                    idx,
                )
                check(
                    a["vosk_changed"] in ("0", "1")
                    and (a["vosk_changed"] == "1" or a["vosk"] == sc[old]["vosk"]),
                    idx,
                )
    clipping = []
    results = []
    comparisons = []
    stability = []
    for s in ("6C", "6D"):
        for group in ("challenge", "original", "voice", "synthetic"):
            keys = sorted(
                [
                    i
                    for i in trials
                    if i[0] == s
                    and (i[2] == group or (group == "challenge" and i[2] != "original"))
                ],
                key=lambda t: int(t[1]),
            )
            words = sum(int(sc[(*key, "B")]["words"]) for key in keys)

            totals = {
                m: sum(int(clips[key][m]) for key in keys)
                for m in ("codes", "low", "high", "endpoint_low", "endpoint_high")
            }
            clipping.append(
                dict(
                    study=s,
                    group=group,
                    **totals,
                    clipped_percent=100
                    * (totals["low"] + totals["high"])
                    / totals["codes"],
                )
            )

            def values(k, m):
                return [int(sweep[(*key, str(k))][m]) for key in keys]

            for k in PASSES:
                rows = [sweep[(*key, str(k))] for key in keys]
                r = dict(study=s, group=group, passes=k, n=len(keys), words=words)
                for m in ("w2v", "vosk"):
                    edits = values(k, m)
                    r[m + "_wer"] = 100 * sum(edits) / words
                    if group == "challenge" and k not in (1, 4):
                        diffs = [x - y for x, y in zip(values(4, m), edits)]
                        comparisons.append(
                            dict(
                                study=s,
                                passes=k,
                                metric=m,
                                gain_vs_R4=100 * sum(diffs) / words,
                                p=flip(diffs),
                            )
                        )
                for m in (
                    "internal_db",
                    "waveform_db",
                    "stoi",
                    "estoi",
                    "dns",
                    "spectral_ms",
                    "render_ms",
                ):
                    fn = np.median if m.endswith("_ms") else np.mean
                    r[m] = fn([float(row[m]) for row in rows])
                results.append(r)
            for m in ("w2v", "vosk"):
                changes = sum(sum(values(k, m + "_changed")) for k in (1, 4))
                old = [
                    [int(sc[(*key, name)][m]) for key in keys] for name in ("B", "R4")
                ]
                now = [values(k, m) for k in (1, 4)]
                changed = sum(a != b for x, y in zip(old, now) for a, b in zip(x, y))
                delta = [x - y for x, y in zip(*old)]
                stability.append(
                    dict(
                        study=s,
                        group=group,
                        metric=m,
                        outputs=2 * len(keys),
                        transcript_changes=changes,
                        edit_count_changes=changed,
                        original_gain=100 * sum(delta) / words,
                        replay_gain=100 * (sum(now[0]) - sum(now[1])) / words,
                        original_flip_p=flip(delta),
                    )
                )
    running = 0
    for i, r in enumerate(sorted(comparisons, key=lambda x: x["p"])):
        running = min(1, max(running, (len(comparisons) - i) * r["p"]))
        r["holm_p"] = running
    return {
        "pass_summary.csv": results,
        "pass_comparisons.csv": comparisons,
        "replay.csv": stability,
        "clipping_summary.csv": clipping,
    }


def sensitivity(scores):
    """Paired VoxPopuli sensitivity analysis. Each draw keeps both methods together."""
    import math

    rows = index(scores, OUTPUT)
    output = []
    for study, seed, base, candidate in [
        ("6D", 96004, "B", "R4"),
        ("7", 97001, "B_gate", "B_bypass"),
    ]:
        ids = [
            (study, str(i), "voice" if i % 2 == 0 else "synthetic")
            for i in range(0, 60, 1 if study == "6D" else 2)
        ]
        w = np.array([int(rows[(*i, base)]["words"]) for i in ids])
        strata = (
            [np.arange(30)]
            if study == "7"
            else [np.arange(0, 60, 2), np.arange(1, 60, 2)]
        )
        for metric in ("w2v", "vosk"):
            rng = np.random.default_rng(seed)
            d = np.array(
                [
                    int(rows[(*i, base)][metric]) - int(rows[(*i, candidate)][metric])
                    for i in ids
                ]
            )
            pooled = []
            equal = []
            for _ in range(100):
                ix = np.column_stack([rng.choice(g, (10000, len(g))) for g in strata])
                pooled.append(100 * d[ix].sum(1) / w[ix].sum(1))
                equal.append(100 * (d / w)[ix].mean(1))
            lo, hi = np.percentile(np.concatenate(pooled), [2.5, 97.5])
            el, eh = np.percentile(np.concatenate(equal), [2.5, 97.5])
            wins = int((d > 0).sum())
            losses = int((d < 0).sum())
            n = wins + losses
            p = min(
                1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
            )
            i, j = np.triu_indices(len(d), 1)
            leave_two = 100 * (d.sum() - d[i] - d[j]) / (w.sum() - w[i] - w[j])
            output.append(
                dict(
                    study=study,
                    group="challenge" if study == "6D" else "voice",
                    metric=metric,
                    control=base,
                    candidate=candidate,
                    draws=1000000,
                    gain=100 * d.sum() / w.sum(),
                    low=lo,
                    high=hi,
                    equal_gain=100 * (d / w).mean(),
                    equal_low=el,
                    equal_high=eh,
                    improved=wins,
                    tied=len(w) - n,
                    worse=losses,
                    flip_p=flip(d),
                    sign_p=p,
                    omit_two_min=leave_two.min(),
                    omit_two_max=leave_two.max(),
                )
            )
    return output
