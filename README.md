# Undervisited Radar

Rank the Roblox games most likely to break out next: from one snapshot of
game records, pick the eligible games (under 25,000 visits) likeliest to
pass 100,000 visits within 30 days, likeliest first, at most 10 picks.
Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout".

## How it works

`main.py` (Python 3.13, standard library only, no network, deterministic)
reads the snapshot from `/input/<id>.in` and writes `{"ranked": [...]}`
to `/output/<id>.out`. It also accepts explicit input/output paths, or
stdin/stdout.

The model is an ensemble of two linear models fitted on the kit's 12
practice snapshots (2,325 eligible games, 68 breakouts), with weights
embedded in the source:

- a logistic regression for the probability that a game breaks out, and
- a ridge regression for its log future-30-day visits,

blended 25/75 after within-snapshot z-scoring. Each game is described by
33 features: recent visit level (last day / 3 / 7 days), growth slope and
acceleration over the 14-day history, spike-vs-baseline shape, favorites
share, average session length, age, volatility, a damped exponential
30-day projection, and how the current run-rate covers the visits still
needed to reach 100,000. Staying power shows up in favorites share and
session length; one-day spikes and old flat games rarely break out.

The week type is inferred from the median growth slope of established
games (25,000+ visits), which cleanly separates the practice weeks:
strongly negative is a week where nothing breaks out, answered with an
empty list; strongly positive is a viral week (10 picks); in between are
quiet (4 picks) and normal (6 picks) weeks. Pick counts and the blend
weight were chosen by leave-one-snapshot-out validation, which estimates
about 72 of 100 hidden points.

## License

MIT, see `LICENSE`.
