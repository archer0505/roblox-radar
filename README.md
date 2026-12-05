# Undervisited Radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/archer0505/roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/archer0505/roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks the small games (under 25,000 visits) likeliest to pass 100,000 visits
within 30 days, for the make.fun Undervisited Radar bounty.

## How it works

`main.py` (Python 3.13, standard library only, deterministic) reads each
snapshot from `$MAKEFUN_INPUT_DIR` (default `/input`) and writes
`{"ranked": [...]}` to the matching file in `$MAKEFUN_OUTPUT_DIR`
(default `/output`).

The score is an ensemble of two models fitted on the 12 public practice
snapshots: a logistic regression for breakout probability and a ridge
regression for log future-30-day visits. Features capture recent visit
level, growth slope, spike-versus-baseline (one-day spikes fade), favorites
share and session length (staying power), game age, and snapshot context.
Established games' drift reveals the kind of week: in a no-breakout week
they drift down hard and the answer is an empty list; viral weeks get
10 picks, normal weeks 8, quiet weeks 7.

MIT licensed. Built for the [make.fun Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
