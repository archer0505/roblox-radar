# Undervisited Radar

Rank the Roblox games most likely to break out: from one snapshot of game
records, pick the eligible games (under 25,000 total visits) likeliest to
pass 100,000 visits within the next 30 days, strongest first.

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". Python 3.13, standard library only, no network, deterministic.
Reads `/input/<id>.in`, writes `{"ranked": [...]}` to `/output/<id>.out`.

## How it works

The snapshots are simulated, and the week kind (quiet / normal / viral /
nothing breaks out) shows in the data: the whole platform's daily visits
drift down, stay flat, or drift up. The program measures that drift as the
median log-slope of established games (25,000+ visits). In practice data,
viral weeks sit near +0.027/day, quiet weeks below zero, and no-breakout
weeks near −0.023/day; below −0.017/day with no strong candidate, the
program answers with an empty list, the only passing answer that week.

Each eligible game is described by 30 features: recent visit level (means,
medians, and spike-trimmed means), growth slopes (raw, last-7-days,
winsorized so one spike day cannot dominate, and relative to the week
drift), an exponential 30-day projection against the visits still needed
to reach 100,000, spike shape (share of visits from the top two days, peak
age, slope since the peak — one-day spikes fade), favorites share and
session length (staying power), age, and interactions such as young-game
launch level and level × week drift.

Two linear models fitted on the kit's 12 practice snapshots score every
game: logistic regression for P(breakout) and ridge regression for
log(future 30-day visits / visits needed). Games are ranked by the average
of the two scores' within-snapshot z-scores.

Finally, the number of picks maximizes the expected score under the
1/log2(rank+1) formula, using the pick probabilities and a prior over the
week's breakout count implied by the drift: viral weeks list 10, quiet
weeks list only strong candidates, since extra picks dilute the score
once the list outgrows the number of breakouts.

Leave-one-snapshot-out validation on the practice snapshots gives a mean
score of about 0.67 across the 12 weeks (all three no-breakout weeks
answered empty), versus about 0.54 for always listing a fixed top 10 from
a simpler model.
