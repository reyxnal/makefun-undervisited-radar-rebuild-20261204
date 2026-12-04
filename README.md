# Undervisited Radar — Breakout Forecaster

![competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/competition) ![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank) ![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

`main.py` reads one snapshot from `/input/<id>.in` and writes a ranked JSON answer to `/output/<id>.out`. It ranks eligible games (under 25,000 visits) by a fitted breakout model built from spike-robust level, growth, persistence, staying-power percentiles, platform drift, and 30-day projections, then chooses the list length that maximises expected discounted score. Deterministic, standard library only.
