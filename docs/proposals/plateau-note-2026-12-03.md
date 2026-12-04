# What fgself-281 to 295 say about the plateau (2026-12-03)

**The base.** 269's EMA (10 layers, d 192) has stood at ~1,915-1,925 pooled since 2026-11-28. Every fork from it trains
27M steps (~2.5 h), then an evaluation burst (~750 games) judges it against the base. One change has lifted the base
since: the first-hero rule.

## The record

| run | change | kind | pooled vs base | verdict |
|---|---|---|---|---|
| 281 | none (null fork) | control | level | (noise: ±20) |
| 284 | feed-forward 1,536 | size | level | not kept |
| 285 | d 384 | size | level | not kept |
| 286 | 14 layers | size | level | not kept |
| 287 | fortress drills (reverse curriculum) | curriculum | level | not kept |
| 288 | game-long exploration bias | exploration | level | not kept |
| 290 | belief head (privileged labels) | auxiliary loss | -30 | not kept |
| hero rule at play time (burst-levers) | the first hero per matchup | rule (action space) | **+27, h2h 0.553** | **kept** |
| race router (burst-levers) | best checkpoint per race | ensemble | -17 | not kept |
| 291 | hero rule in training | rule | +10 (level with the rule at play time) | kept: the base |
| 292 | GAE λ 0.98 | hyperparameter | h2h 0.438 | not kept |
| 293 | γ 0.9999 | hyperparameter | level | not kept |
| 294 | value-loss weight 1.0 | hyperparameter | level | not kept |
| 295 | act-EMA half-life 1.75M | hyperparameter | -42 | not kept |
| 296 | lr 4.5e-5 | hyperparameter | level | not kept |
| Defend bias (burst-mined) | +2 Rhde, human | rule (mined) | level (human +54, ~1.1 SE) | not kept |
| altar-first (burst-mined) | human altar before barracks | rule (mined) | level | not kept |

## Reading

1. **The training setup is not the bottleneck at 27M.** Size, curriculum, exploration, auxiliary losses and five
   hyperparameters all land within the ±20-30 of a burst. A fork from a strong EMA moves the policy little in 27M (KL
   per update ~0.0008, the EMA's distance ~0.004), and every change seen so far shifts it sideways, not up. Forks also
   drift race by race: 288 and 290 gained ~+130 as undead and lost ~-180 as orc. The pooled rating averages those
   drifts away.
2. **The one gain was a choice made into a rule.** The first hero is sampled before anything happens, so its effect
   could be measured from residuals across ~20,000 games: Far Seer +101, Tauren Chieftain -189, Blademaster -240. The
   rule that forces the best one held in a direct probe (+27, h2h 0.553). It changes what the policy *can* do, not how
   it learns.
3. **The levers analysis's other predictions failed or are open.** The race router (a maximum over noisy cells) failed.
   The research nudge (P4) is unresolved: its games researched *less*, so the spec bias's path is being checked before
   P4 is read.

## Next

* **Mine more early choices.** Since 7a76f1f every episode row records, for both sides (`prod`, `opp_prod`):
  * each type's first completion in game seconds (`first`);
  * the first 16 completions in order (`order`).

  A fork's ~1,000 self-play mirror games are a clean source: the same network on both sides, so an early choice that
  differs between the sides is close to randomized. `scripts/levers/residuals.py` extends to them:

  * the first building after the hall;
  * the timing of the second hero, the first tier and the first research;
  * whether the race's shop is built early;
  * the first army unit type.

  Each choice with a large residual becomes a rule, probed in a burst like the hero rule, then trained with.
* **The forks keep running meanwhile.** The queue's remaining ideas (lr 4.5e-5, act-EMA 7M, the entropy bonus, hero
  development) run as forks from the base, and each fork's rows feed the mining.
* **Judge by race too.** Race drift is large, and a race-specific rule (as the hero rule is) can add where the pooled
  rating sees nothing.

## First mining results (fgself-296, 4,644 sides from game starts, 21:55)

`scripts/levers/firsts.py` gives the broad table. Its "never" and late bins are dominated by game length: a game won by
minute 10 never reaches a second hero or a tier. `scripts/levers/firsts_check.py` keeps only games past the decision's
window. In games of 10 minutes or more:

| candidate | against the AI | against agents (self-play both sides, past/exploiter/fixed) |
|---|---|---|
| **human: first research before minute 6** (mostly Defend `Rhde`, 308; Long Rifles `Rhri`, 72) | **+143 ±26** (215) | **+164 ±35** (116) |
| human: first research at 6-10 min | -25 ±20 | +1 ±22 |
| human: first research at 10 min or later (or never) | -174 ±38 | -113 to -184 |
| **human: altar before barracks** (games of 3 min or more) | +63 ±30 (235) | +59 ±31 (132) |
| orc: barracks before altar | -76 ±46 | +58 ±34 (inconsistent) |
| night elf, undead: the first building | level | level |

**Reading.**

* The human research signal is consistent across opponent kinds (~5 se each), but it may be partly state: a side that
  can afford Defend by minute 6 is ahead.
* Altar-first is smaller (~2 se each) and is the human counterpart of the hero rule's logic: the hero sooner.

**Probes to build (as specs, burst-tested like the hero rule).**

* A class-level bias, e.g. `{"classes": {"Rhde": 2.0}}` for human. The group bias (P4) raised research overall, not
  Defend's timing.
* A build-order rule for human: no barracks before the altar is started.

**Mining to repeat** on the next forks' rows: undead tier timing (the broad table's strongest agent-game signal, -333
for never) is confounded with length and needs the same window control.

**The probes' outcome** (burst-mined, 1,722 games):

* **Defend:** 1,943 ±21 pooled, h2h 0.510. Its human cell is 2,031 ±49 against the null's 1,953 ±44.
* **Altar-first:** 1,938 ±20, h2h 0.507, human +45.
* **The null:** 1,932, h2h 0.514.

Both rules acted as built and both came back to level from an early +30. Defend's human lean (+78, ~1.2 SE) is the
one worth a longer look.

**Settled** (an hour more, 2,809 rows): Defend 1,930 ±16 pooled, human +54 over the null (~1.1 SE, shrinking);
altar-first 1,925 ±16, human +33; the null 1,931 ±12. **Neither kept.** The mined residuals were mostly state (a side
that can afford early Defend is already ahead), not cause: unlike the first hero, these choices are made after the game
has started to diverge. Mining rules from residuals works best for choices made before anything happens.

**Undead tier timing, window-controlled** (fgself-296 + 297's rows, 2026-12-04; games of 12 minutes or more, residuals
within own race x opponent race x kind):

| undead's tier 2 started | against agents | against the AI |
|---|---|---|
| before minute 7 | +99 ±27 (104) | -10 ±43 |
| 7-9 min | +44 ±12 (650) | -8 ±14 |
| 9-12 min | -76 ±23 (189) | +26 ±23 |
| not by minute 12 | **-310 ±46 (63)** | +2 ±23 |

The broad table's -333 for "never" survives the window control in agent games, but only ~6% of undead sides fall there,
and against the AI timing does not matter at all. It reads as the Defend signal did: a side that cannot afford its tier
is already behind. A rule forcing the tier would move about 6% of undead agent-game sides: not worth a probe. Human, orc
and night elf tier timings are within ±2 SE apart from a late (10-14 min) tier.
