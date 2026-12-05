#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]}
to /output/<id>.out. A game is eligible under 25,000 visits and breaks
out if it reaches 100,000 visits within 30 days after the snapshot.

Approach, fitted on the kit's 12 practice snapshots (2,325 eligible
games, 68 breakouts) and validated leave-one-snapshot-out:
  * Week kind is inferred from the median log-slope of established games
    (visits >= 25,000): viral weeks drift up (~+0.027/day), quiet weeks
    drift down, and weeks where nothing breaks out drift down hardest
    (~-0.023/day). Below -0.017/day with no strong candidate, the answer
    is an empty list.
  * Each eligible game gets 30 features: recent level (means/medians,
    spike-trimmed), growth slopes (raw, recent, winsorized, relative to
    the week), an exponential 30-day projection vs the visits still
    needed, spike shape (top-2-day share, peak age, post-peak slope),
    favorites share, session length, age, and interactions (young-game
    level, level x week drift, slope x staying power).
  * Two linear models score every game: logistic regression for
    P(breakout) and ridge regression for log(future visits / needed).
    Ranking uses the average of their within-snapshot z-scores.
  * How many picks to list maximizes the expected score under the
    1/log2(rank+1) formula, given the pick probabilities and a prior
    over the week's breakout count implied by the week drift (viral
    weeks always list 10; quiet weeks list only strong candidates).

Deterministic, standard library only, no network.
"""

import json
import math
import os
import statistics as st
import sys

# Fitted on the 12 practice snapshots. Feature order matches features().
MU = [4.712229, 4.727516, 4.624823, 4.084461, 4.388164, 0.015264, 0.013634,
      0.01216, 0.01634, 0.007337, -2.825924, -3.362928, 0.052467, 13.89871,
      3.651685, 8.060291, 1.620731, 0.343549, 0.420215, -0.075144, 0.175598,
      0.979082, 0.256344, -0.001076, -0.051728, 0.881729, 0.008518,
      0.023321, 0.867821, 0.464385]
SD = [1.546112, 1.571009, 1.50224, 1.926898, 1.578901, 0.086749, 0.128244,
      0.066781, 0.083101, 0.13466, 2.445748, 1.620323, 0.029847, 7.748136,
      1.480906, 1.31499, 2.09033, 0.231972, 0.362476, 0.132301, 1.01543,
      1.879475, 0.436614, 0.01875, 0.929793, 2.087451, 0.051872, 0.135048,
      0.8429, 0.187558]
W_LOGIT = [-6.158094, 0.369359, 0.292568, 0.157429, 0.170755, -0.106135,
           0.137152, -0.157663, 0.403001, 0.053633, -0.424476, 0.442725,
           0.348993, 0.570258, 0.412552, -0.555214, 0.187649, -0.119095,
           -0.369905, -0.045023, 0.485942, 0.309908, -0.330696, -0.142817,
           0.396855, 0.296238, 0.703064, 0.064729, 0.125038, -0.205458,
           0.453371]
W_RIDGE = [-3.437512, 0.3698, 0.275712, 0.156152, 0.032945, -0.105468,
           0.032098, -0.079136, 0.197655, 0.039436, -0.21426, 0.195813,
           0.485658, 0.08261, 0.085673, -0.296016, 0.152343, -0.721809,
           -0.007765, -0.037455, 0.171873, 0.103643, -0.170615, 0.022666,
           -0.026276, 0.12683, 0.721326, 0.099204, 0.067758, -0.043136,
           0.129917]


def cap(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def slope_of(daily):
    """Least-squares slope of log daily visits over days with visits > 0."""
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if not den:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def week_drift(games):
    """Median log-slope of established games: the week's platform drift."""
    est = [slope_of(g["daily_visits"]) for g in games if g["visits"] >= 25000]
    if not est:
        est = [slope_of(g["daily_visits"]) for g in games]
    return st.median(est) if est else 0.0


def features(g, est):
    d = g["daily_visits"]
    n = len(d)
    need = 100000 - g["visits"]
    last3 = sum(d[-3:]) / min(3, n)
    last7 = sum(d[-7:]) / min(7, n)
    prev3 = sum(d[-4:-1]) / 3 if n >= 4 else last3
    sl = cap(slope_of(d), -0.35, 0.4)
    sl7 = cap(slope_of(d[-7:]), -0.35, 0.4)
    sl_first = cap(slope_of(d[:7]), -0.35, 0.4) if n >= 10 else sl
    gg = math.exp(cap(sl, -0.05, 0.22))
    proj = last3 * sum(gg ** t for t in range(1, 31))
    med = st.median(d) if d else 0
    med7 = st.median(d[-7:])
    srt = sorted(d, reverse=True)
    top2_share = (srt[0] + (srt[1] if n > 1 else 0)) / max(sum(d), 1)
    peak_i = max(range(n), key=lambda i: d[i])
    peak_age = (n - 1) - peak_i
    post_peak = cap(slope_of(d[peak_i:]), -0.6, 0.6) if peak_age >= 2 else 0.0
    last7_ex = (sum(d[-7:]) - max(d[-7:])) / max(min(7, n) - 1, 1)
    first7_ex = ((sum(d[:7]) - max(d[:7])) / max(min(7, n) - 1, 1)
                 if n >= 10 else last7_ex)
    wcap = max(med * 4, 10)
    sl_w = cap(slope_of([min(v, wcap) for v in d]), -0.35, 0.4)
    fav = g["favorites"] / max(g["visits"], 1)
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    ups = [1 if d[i] > d[i - 1] else 0
           for i in range(max(1, n - 10), n) if d[i - 1] > 0]
    consist = sum(ups) / len(ups) if ups else 0.5
    return [
        math.log1p(last3), math.log1p(d[-1]), math.log1p(last7),
        math.log1p(med7), math.log1p(last7_ex),
        sl, sl7, sl_w, sl - est, sl7 - sl_first,
        math.log((proj + 1) / need), math.log((last3 * 30 + 1) / need),
        fav, sess, math.log1p(age), math.log1p(g["visits"]),
        math.log(max(max(d), 1) / max(med, 1)), top2_share,
        peak_age / 13.0, post_peak,
        math.log((d[-1] + 1) / (prev3 + 1)),
        math.log((last7_ex + 1) / (first7_ex + 1)),
        1.0 if age < 14 else 0.0, est,
        math.log1p(last3) * est * 10,
        math.log1p(last3) if age < 7 else 0.0,
        sl * fav * 10, sl * sess / 10, fav * sess,
        consist,
    ]


def linear(weights, x):
    return weights[0] + sum(
        weights[j + 1] * (x[j] - MU[j]) / SD[j] for j in range(len(x)))


def breakout_prior(est):
    """Prior over the week's breakout count, from the platform drift."""
    if est > 0.015:
        return [(14, 1.0)]                      # viral: more than 10
    if est > -0.003:
        return [(4, 0.25), (6, 0.5), (8, 0.25)]  # normal
    return [(2, 0.3), (3, 0.4), (4, 0.3)]        # quiet


def rank(games):
    est = week_drift(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        x = features(g, est)
        s_log = linear(W_LOGIT, x)
        s_rid = linear(W_RIDGE, x)
        p = 1.0 / (1.0 + math.exp(-cap(s_log, -30, 30)))
        scored.append([g["id"], p, s_log, s_rid])
    if not scored:
        return []
    # Ensemble rank: average of within-snapshot z-scores.
    for col in (2, 3):
        vals = [s[col] for s in scored]
        mu = st.mean(vals)
        sd = st.pstdev(vals) or 1.0
        for s in scored:
            s[col] = (s[col] - mu) / sd
    scored.sort(key=lambda s: (-(s[2] + s[3]), s[0]))
    # A week drifting down this hard with no strong candidate is a week
    # where nothing breaks out: an empty list is the only passing answer.
    if est < -0.017 and max(s[1] for s in scored) < 0.30:
        return []
    # Pick count maximizing expected score: extra picks earn their
    # probability-weighted rank value but grow the denominator once the
    # list is longer than the week's breakout count.
    weights = [1.0 / math.log2(i + 2) for i in range(10)]
    idcg = [sum(weights[:k]) for k in range(11)]
    prior = breakout_prior(est)
    best_k, best_v = 0, 0.0
    for k in range(1, min(10, len(scored)) + 1):
        num = sum(scored[i][1] * weights[i] for i in range(k))
        v = sum(pr * num / idcg[max(k, min(t, 10))] for t, pr in prior)
        if v > best_v:
            best_v, best_k = v, k
    return [s[0] for s in scored[:best_k]]


def solve(snapshot):
    return {"ranked": rank(snapshot["games"])}


def main(argv):
    if len(argv) >= 3:
        jobs = [(argv[1], argv[2])]
    elif len(argv) == 2 and os.path.isfile(argv[1]):
        jobs = [(argv[1], None)]
    elif os.path.isdir("/input"):
        jobs = [(os.path.join("/input", f),
                 os.path.join("/output", f[:-3] + ".out"))
                for f in sorted(os.listdir("/input")) if f.endswith(".in")]
    else:
        jobs = [(None, None)]
    for src, dst in jobs:
        if src is None:
            snapshot = json.load(sys.stdin)
        else:
            with open(src, "r", encoding="utf-8-sig") as fh:
                snapshot = json.load(fh)
        answer = json.dumps(solve(snapshot), separators=(",", ":")) + "\n"
        if dst is None:
            sys.stdout.write(answer)
        else:
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            with open(dst, "w", encoding="utf-8") as fh:
                fh.write(answer)


if __name__ == "__main__":
    main(sys.argv)
