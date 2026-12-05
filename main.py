#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games likeliest to break out.

Reads one snapshot (JSON) and writes {"ranked": [...]} with at most 10
eligible game ids (visits < 25,000), likeliest breakout first. A breakout
reaches 100,000 visits within 30 days after the snapshot.

Model: an ensemble of two linear models fitted on the kit's 12 practice
snapshots (2,325 eligible games, 68 breakouts) -- a logistic regression for
P(breakout) and a ridge regression for log future-30-day visits -- blended
after within-snapshot z-scoring. Features describe recent level, growth
slope and acceleration, spike-vs-baseline shape, favorites share, session
length, age, and how the current run-rate covers the visits still needed.
The week type is inferred from the median growth slope of established
games (>= 25,000 visits): strongly negative means a week where nothing
breaks out, answered with an empty list; strongly positive is a viral week.
Deterministic, standard library only, no network.
"""
import json
import math
import os
import statistics
import sys

# Fitted on the 12 practice snapshots; features are standardized with MU/SD.
MU = [4.7275, 4.7122, 4.6248, 7.053, 8.0603, 0.4007, 0.5714, 0.2993, 0.3828,
      0.6967, 0.5247, 1.3899, 3.6517, 0.2563, 0.3751, 0.0999, 8.0458, 1.197,
      1.3704, 0.6773, 0.8523, 4.5497, 2.7901, 2.8755, 5.9942, 9.3702, 0.212,
      0.5464, 0.8678, -0.0237, 0.251, 0.0174, 2.457]
SD = [1.571, 1.5461, 1.5022, 1.4715, 1.315, 0.6691, 1.3811, 1.7625, 1.1333,
      1.2121, 0.2985, 0.7748, 1.4809, 0.4366, 0.4841, 0.1673, 0.0715, 1.1299,
      1.169, 0.2695, 0.2877, 1.5545, 2.5335, 2.8132, 20.69, 30.2077, 0.4317,
      1.1016, 0.8429, 0.3473, 0.2562, 0.2749, 4.2812]
# Ridge weights for log future visits; logistic weights for P(breakout).
WF = [0.5123, 0.6084, 0.5384, 0.3647, 0.0605, -0.1248, 0.4087, -0.4549,
      0.0703, 0.2898, 0.0952, 0.092, -0.1087, -0.111, -0.046, 0.0487, 0.0394,
      -0.0182, -0.5289, 0.2473, -0.5826, -0.3121, -0.2993, -0.1219, -0.0059,
      -0.2274, 0.0014, 0.1095, -0.0776, 0.112, -0.0097, 0.0771, 0.0336]
WL = [0.4952, 0.3803, 0.2228, 0.1998, 0.4809, -0.3574, 0.4926, -0.4348,
      0.1906, 0.3764, 0.6478, 0.4748, 0.1044, -0.2131, -1.4351, 0.1487,
      0.1737, 0.3484, -0.9049, 0.6493, -0.3507, 0.2601, 0.4253, 0.1331,
      -0.0325, -0.8655, 0.1521, 0.1397, -0.4164, 0.7519, 0.4791, -0.0188,
      -0.0662]
YF = 8.0095
BL = -3.5895
ALPHA = 0.25         # weight on the logistic model in the blend
# Pick counts by week type. Leave-one-snapshot-out validation showed the
# hits concentrate near the top, so shorter quiet/normal lists score
# better: extra picks past the breakout count only grow the denominator.
PICKS = (4, 6, 10)   # quiet, normal, viral week pick counts


def slope_of(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    return sum((x - mx) * (y - my) for x, y in enumerate(ys)) / den if den else 0.0


def features(g, ctx):
    d = g["daily_visits"]
    n = len(d)
    ly = [math.log(x + 10) for x in d]
    last = d[-1]
    last3 = sum(d[-3:]) / 3
    last7 = sum(d[-7:]) / 7
    prev7 = sum(d[-14:-7]) / 7 if n >= 14 else last7
    prev3 = sum(d[-6:-3]) / 3 if n >= 6 else last3
    sl = slope_of(ly)
    sl7 = slope_of(ly[-7:])
    slp = slope_of(ly[-14:-7]) if n >= 14 else sl7
    favr = g.get("favorites", 0) / max(1, g["visits"])
    sess = g.get("avg_session_min", 0)
    age = g.get("days_since_release", 14)
    need = (100000 - g["visits"]) / 30
    med_prev = statistics.median(d[-8:-1]) if n >= 8 else last3
    spike = last / max(1.0, med_prev)
    diffs = [ly[i + 1] - ly[i] for i in range(n - 1)]
    vol = statistics.pstdev(diffs) if len(diffs) > 1 else 0.0
    active = sum(1 for x in d if x > 0)
    firstnz = next((x for x in d if x > 0), 0)

    def proj(s, base):
        s = max(-0.05, min(0.35, s))
        tot = 0.0
        cur = base
        for t in range(30):
            cur *= math.exp(s * (0.97 ** t))
            tot += cur
        return tot

    p1 = proj(sl, last3)
    p2 = proj(sl7, last3)
    return [
        math.log1p(last), math.log1p(last3), math.log1p(last7),
        math.log1p(sum(d)), math.log1p(g["visits"]),
        sl * 5, sl7 * 5, (sl7 - slp) * 5,
        math.log((last3 + 10) / (prev3 + 10)),
        math.log((last7 + 10) / (prev7 + 10)),
        favr * 10, sess / 10, math.log1p(age),
        1.0 if age < 14 else 0.0, 1.0 if age >= 60 else 0.0,
        last3 / need, math.log(need), math.log1p(min(spike, 50)), vol * 3,
        last / max(1, max(d)), active / 14, math.log1p(firstnz),
        math.log1p(p1 / 1000), math.log1p(p2 / 1000),
        (g["visits"] + p1) / 100000, (g["visits"] + p2) / 100000,
        sl * 5 * favr * 10, sl * 5 * sess / 10, favr * 10 * sess / 10,
        ctx[0] * 20, ctx[1] * 10, sl * 5 * ctx[0] * 20,
        math.log1p(last3) * sl * 5,
    ]


def rank(snapshot):
    games = snapshot.get("games", [])
    big = [g for g in games if g["visits"] >= 25000]
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    big_slope = statistics.median(
        [slope_of([math.log(x + 10) for x in g["daily_visits"]]) for g in big]
    ) if big else 0.0
    elig_slope = statistics.median(
        [slope_of([math.log(x + 10) for x in g["daily_visits"]]) for g in elig]
    )
    # A week where nothing breaks out: the whole platform drifts down hard.
    if big_slope < -0.016:
        return []
    ctx = (big_slope, elig_slope)
    s_log, s_fut = [], []
    for g in elig:
        x = features(g, ctx)
        z = [(x[j] - MU[j]) / SD[j] for j in range(len(x))]
        s_log.append(BL + sum(w * v for w, v in zip(WL, z)))
        s_fut.append(YF + sum(w * v for w, v in zip(WF, z)))

    def zz(s):
        m = sum(s) / len(s)
        sd = statistics.pstdev(s) or 1.0
        return [(v - m) / sd for v in s]

    a, b = zz(s_log), zz(s_fut)
    score = [ALPHA * x + (1 - ALPHA) * y for x, y in zip(a, b)]
    order = sorted(range(len(elig)), key=lambda i: (-score[i], elig[i]["id"]))
    if big_slope > 0.015:
        k = PICKS[2]
    elif big_slope > -0.0015:
        k = PICKS[1]
    else:
        k = PICKS[0]
    return [elig[i]["id"] for i in order[:k]]


def main(argv):
    # Contract: read /input/<id>.in, write /output/<id>.out. Also accept
    # explicit input/output paths, or stdin/stdout when neither applies.
    if len(argv) >= 3:
        with open(argv[1], encoding="utf-8") as fh:
            snapshot = json.load(fh)
        answer = json.dumps({"ranked": rank(snapshot)})
        with open(argv[2], "w", encoding="utf-8") as fh:
            fh.write(answer + "\n")
        return 0
    if os.path.isdir("/input"):
        os.makedirs("/output", exist_ok=True)
        for name in sorted(os.listdir("/input")):
            if not name.endswith(".in"):
                continue
            with open(os.path.join("/input", name), encoding="utf-8") as fh:
                snapshot = json.load(fh)
            answer = json.dumps({"ranked": rank(snapshot)})
            out_name = name[:-3] + ".out"
            with open(os.path.join("/output", out_name), "w", encoding="utf-8") as fh:
                fh.write(answer + "\n")
        return 0
    snapshot = json.load(sys.stdin)
    sys.stdout.write(json.dumps({"ranked": rank(snapshot)}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
