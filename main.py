"""Undervisited Radar entry: rank small games likeliest to pass 100,000 visits in 30 days.

Model: ensemble of (a) logistic regression for P(breakout) and (b) ridge regression
for log future-30-day visits, both fitted on the 12 public practice snapshots.
Features capture recent level, growth slope, spike-vs-baseline, favorites share,
session length, age, and snapshot context (established games' drift reveals the
kind of week: viral / normal / quiet / nothing-breaks-out). When established
games drift down hard, the week is a no-breakout week and the answer is empty.
Deterministic, standard library only.
"""
import json
import math
import os
import statistics as st

def slope(vals):
    n = len(vals)
    if n < 2: return 0.0
    xs = list(range(n)); ys = [math.log(v + 1) for v in vals]
    mx = sum(xs) / n; my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
def clamp(x, lo, hi): return max(lo, min(hi, x))

def snapshot_context(games):
    big = [g for g in games if g['visits'] >= 25000]
    L = len(games[0]['daily_visits'])
    if big:
        big_slope = st.median([slope(g['daily_visits']) for g in big])
        tot = [sum(g['daily_visits'][d] for g in big) for d in range(L)]
        h = L // 2
        big_ratio = sum(tot[h:]) / max(1, sum(tot[:h]))
    else:
        big_slope, big_ratio = 0.0, 1.0
    gr = []
    for g in games:
        d = g['daily_visits']
        if len(d) >= 11:
            a, b = sum(d[-3:]) / 3, sum(d[-7:-3]) / 4
            if b >= 20: gr.append(a / b)
    med_growth = st.median(gr) if gr else 1.0
    elig = [g for g in games if g['visits'] < 25000]
    cand = sum(1 for g in elig if sum(g['daily_visits'][-3:]) / 3 > 400 and slope([x for x in g['daily_visits'] if x > 0][-7:]) > 0.05)
    return big_slope, big_ratio, med_growth, cand

def features(g, ctx):
    d = g['daily_visits']; v = g['visits']; age = g['days_since_release']
    nz = [x for x in d if x > 0] or [0]
    last3 = sum(d[-3:]) / min(3, len(d)); last1 = d[-1]
    last7 = sum(d[-7:]) / min(7, len(d))
    prev3 = sum(d[-6:-3]) / 3 if len(d) >= 6 else last3
    need = max(1, 100000 - v)
    s_recent = clamp(slope(nz[-7:]), -0.5, 0.6); s_all = clamp(slope(nz), -0.5, 0.6)
    base = st.median(d[:11]) if age >= 14 and len(d) >= 14 else None
    spike = math.log(max(d[-3:]) / max(20.0, base)) if base is not None else 0.0
    favr = g['favorites'] / max(1, v); sess = g['avg_session_min']
    big_slope, big_ratio, med_growth, cand = ctx
    diffs = [math.log(nz[i] + 1) - math.log(nz[i-1] + 1) for i in range(1, len(nz))]
    vol = st.pstdev(diffs) if len(diffs) > 1 else 0.0
    return [
        math.log1p(last3), math.log1p(last1), math.log1p(last7), math.log1p(v),
        s_recent, s_all, s_recent - s_all,
        clamp(math.log((last3 + 1) / (prev3 + 1)), -2, 2),
        clamp(spike, -1, 4), 1.0 if spike > math.log(8) else 0.0,
        favr * 10, sess / 10.0, math.log(age),
        1.0 if age >= 90 else 0.0, 1.0 if age <= 2 else 0.0, 1.0 if age < 14 else 0.0,
        clamp(math.log(last3 * 30 / need + 1e-9), -6, 2),
        s_recent * favr * 10, s_recent * sess / 10.0,
        big_slope * 10, math.log(big_ratio), math.log(med_growth),
        s_recent * math.log(med_growth) * 10,
        clamp(math.log((last1 + 1) / (last3 + 1)), -2, 2),
        clamp(math.log((max(d) + 1) / (last3 + 1)), -1, 4),
        vol, len(nz) / 14.0, v / 25000.0,
        math.log1p(nz[0]), favr * sess,
        s_recent * s_recent, math.log1p(last3) ** 2 / 10,
        cand / 10.0,
    ]


LOGREG_W = [-7.009652, 0.518795, 0.631253, 0.088234, 0.244854, 0.026047, 0.856457, -0.770982, 0.348545, 0.253656, -0.15546, 0.936223, 0.7876, -0.372181, -0.795564, -0.282841, -0.280398, 0.532109, -0.201548, 0.023436, 0.882065, -0.128649, -0.060197, 0.261663, 0.621647, -0.249396, -0.751086, 0.122729, -0.023339, -0.209564, -0.720214, -0.69243, 0.164234, 0.03807]
LOGREG_MU = [4.712229, 4.727516, 4.624823, 8.060291, 0.015653, 0.01609, -0.000437, 0.261912, 0.205559, 0.053333, 0.524672, 1.389871, 3.572775, 0.322151, 0.056344, 0.256344, -3.321528, 0.010074, 0.027298, -0.01043, 0.071777, -0.006847, 0.018749, 0.015287, 0.531269, 0.295145, 0.852258, 0.246005, 4.549704, 0.867821, 0.022361, 2.459556, 2.152086]
LOGREG_SD = [1.546112, 1.571009, 1.50224, 1.31499, 0.148716, 0.09917, 0.10514, 0.798431, 0.848366, 0.224697, 0.29847, 0.774814, 1.581743, 0.4673, 0.230585, 0.436614, 1.540707, 0.08914, 0.246527, 0.184698, 0.14264, 0.072157, 0.108374, 0.304978, 0.51621, 0.22693, 0.287697, 0.255202, 1.554526, 0.8429, 0.053992, 1.428359, 0.631163]
RIDGE_W = [8.00947, 1.21135, 1.179761, 0.036088, -0.111296, -0.065428, 0.180663, -0.262949, 0.158478, -0.01628, -0.213426, 0.112864, 0.096196, 0.033392, -0.052643, 0.089979, -0.039423, 0.201306, 0.006401, 0.121736, 0.154763, -0.01886, -0.03985, 0.07214, -0.063835, -0.058478, -0.22576, 0.124204, 0.045624, -0.395069, -0.085333, -0.176533, -0.633367, -0.007608]
RIDGE_MU = [4.712229, 4.727516, 4.624823, 8.060291, 0.015653, 0.01609, -0.000437, 0.261912, 0.205559, 0.053333, 0.524672, 1.389871, 3.572775, 0.322151, 0.056344, 0.256344, -3.321528, 0.010074, 0.027298, -0.01043, 0.071777, -0.006847, 0.018749, 0.015287, 0.531269, 0.295145, 0.852258, 0.246005, 4.549704, 0.867821, 0.022361, 2.459556, 2.152086]
RIDGE_SD = [1.546112, 1.571009, 1.50224, 1.31499, 0.148716, 0.09917, 0.10514, 0.798431, 0.848366, 0.224697, 0.29847, 0.774814, 1.581743, 0.4673, 0.230585, 0.436614, 1.540707, 0.08914, 0.246527, 0.184698, 0.14264, 0.072157, 0.108374, 0.304978, 0.51621, 0.22693, 0.287697, 0.255202, 1.554526, 0.8429, 0.053992, 1.428359, 0.631163]

ALPHA = 0.25  # weight on logistic score; rest on ridge score (z-scored within snapshot)


def lin(w, mu, sd, feats):
    return w[0] + sum(w[j + 1] * (feats[j] - mu[j]) / sd[j] for j in range(len(feats)))


def zscores(vals):
    if not vals:
        return []
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    s = math.sqrt(var) or 1.0
    return [(v - m) / s for v in vals]


def rank_snapshot(snap):
    games = snap.get("games", [])
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    if not eligible:
        return []
    ctx = snapshot_context(games)
    big_slope = ctx[0]
    # No-breakout weeks: established games drift down hard (practice: <= -0.0218,
    # vs >= -0.0118 for quiet weeks). Empty list is the only passing answer there.
    if big_slope < -0.017 and len(games) >= 50:
        return []
    feats = [features(g, ctx) for g in eligible]
    logit = [lin(LOGREG_W, LOGREG_MU, LOGREG_SD, f) for f in feats]
    ridge = [lin(RIDGE_W, RIDGE_MU, RIDGE_SD, f) for f in feats]
    zl, zr = zscores(logit), zscores(ridge)
    scored = sorted(
        ((ALPHA * zl[i] + (1 - ALPHA) * zr[i], eligible[i]["id"]) for i in range(len(eligible))),
        key=lambda t: (-t[0], t[1]),
    )
    # Picks by week kind inferred from established-game drift:
    # viral weeks have 11-18 breakouts (take 10), normal 4-8, quiet 2-4.
    if big_slope > 0.015:
        k = 10
    elif big_slope > -0.002:
        k = 8
    else:
        k = 7
    return [gid for _, gid in scored[:k]]


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(inp, name), encoding="utf-8") as fh:
            snap = json.load(fh)
        answer = {"ranked": rank_snapshot(snap)}
        with open(os.path.join(out, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
