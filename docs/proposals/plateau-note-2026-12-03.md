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
| 294 | value-loss weight 1.0 | hyperparameter | level (+11); sharp re-judge **-14 ±10** (1,125 h2h) | not kept |
| 295 | act-EMA half-life 1.75M | hyperparameter | -42 | not kept |
| 296 | lr 4.5e-5 | hyperparameter | level (+17 ±28); sharp re-judge **-15 ±10** (1,069 h2h) | not kept |
| Defend bias (burst-mined) | +2 Rhde, human | rule (mined) | level (human +54, ~1.1 SE) | not kept |
| altar-first (burst-mined) | human altar before barracks | rule (mined) | level | not kept |
| 297, 298 | entropy bonus 1e-4, 1e-3 | hyperparameter | entropy unchanged (nulls), stopped at 10M | closed |
| 299 | act-EMA half-life 7M | hyperparameter | **0 ±10** (sharp: 1,074 h2h, 0.500) | not kept |
| order temperature T 0.85 / 0.7 (burst-temp) | play-time sampling | rule (play time) | +6 ±12 / **-15 ±11** (sharp: 822 / 966 h2h) | not kept, closed |
| 300 | AI share 0.5 (AI games 43% -> 31.5%) | training mix | **-12 ±10** (sharp: 1,057 h2h, 0.483) | not kept |
| 301 | target share 0.25 (target games 58% -> 19%) | training mix | **-14 ±10** (sharp: 1,116 h2h, 0.480) | not kept |
| 302 | none (null fork, sharp) | control | **-21 ±10** (1,057 h2h, 0.470) | the baseline every fork is read against |
| A/A, 269ema+rule, research bias (burst-aa) | method / base / play-time bias | A/A 0.508 ±0.014; 269 0.499; research 0.505 (each ~1,000-1,100 h2h) | A/A ok; base unchanged; research not kept |
| late second mine R1, unfixed (burst-aa) | rule (play time) | 0.485 ±0.014 (1,163 h2h): built few halls, moved no workers | fixed (086028a), to re-test |
| late second mine R1, fixed (burst-r1s) | rule (play time) | **-6 ±10** (0.491 ±0.014, 1,173 h2h): asked on 68 of 1,462 sides, 7 halls done, workers moved 4, 2,530 gold (medians) | not kept: fires too rarely to matter |
| 299 continued to 54M (burst-299b) | act-EMA half-life 7M, longer horizon | **-6 ±15** vs the control (0.492 ±0.021, 526 h2h); -14 ±15 vs the null's EMA (0.480, 525 h2h) | not kept: holds the start's level at 27M and 54M, no climb; act-EMA line closed |
| 303 (R4) | no balance tax between agents (`--win-balance 0 --balance-step 0`) | **-34 ±15** vs the control (0.451 ±0.021, 524 h2h); -13 ±14 vs the null's EMA (0.481, 558 h2h) | not kept: the weak cells did not move (human vs undead 0.08, orc vs night elf 0.11-0.19, orc vs undead 0.16-0.21, ±0.05-0.08) |
| 304 (R6) | orc specialist (`--learner-races orc:1`), judged as a router with the current orc only | orc gain **−0.03 ±0.04** (pair score 0.484 ±0.018, 756 h2h; burst stopped at 55 min) | not kept: no specialist gain at 27M |
| soup of the 291 line's 8 EMAs (burst-r1s) | weight average (R8) | **+3 ±9** (0.504 ±0.013, 1,254 h2h) | level: the mean of drifting forks cancels their drift (-10 to -21 each) but does not climb |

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

## Methodology audit (2026-12-04): the verdicts were weaker than they read

The user asked whether a dozen level results means the setup is optimal, or the testing is flawed. Partly the testing:

* **Few direct games.** A fork's verdict is its EMA against the control, but a 0.75 h burst spread ~430 head-to-head
  games over 5-6 policies (the SWA, the control, 269's EMA with and without the rule, the soup): the fork met the
  control in only 54-94 games (burst-292 88, 293 94, 294 54, 295 77, 296 89; ±0.05-0.07 in score at 1 SE, ~±36-45
  Elo; `ops.py burst`'s h2h ± is a 95% interval, 1.96 SE).
  The rest of the evidence came through games against the insane AI, which the policies win ~93% of the time (each
  such game carries about a quarter of an even game's information).
* **The difference's error was ~±30, not ±20.** Each pooled rating was ±20-27, and a fork-minus-control difference
  carries both. "Level" ruled out only effects beyond ~±60 at 2 SE. A +15 or +25 gain read as level.
* **What still holds.** The method is not biased: the null fork (281) and the null spec (h2h ~0.5 in burst-mined)
  came back level. It also saw the large effects: harm (act-EMA 1.75M -42, shaping 0.25 -99, 1.0 -74) and the gains
  before the plateau (269 +74, league history +41). The runs taken to 54-81M (260, 261, 267) did not climb either, so
  the plateau is not only a 27M artefact.

**The fix: sharp verdict bursts** (4086a34). `ops.py budget ... --current ema --no-swa-eval --vs-share 0.6 --hours 1.5
--eval <control spec>`: only the fork's EMA and the control. ~75% of the games are head to head (~1,100 in 1.5 h,
±0.015 in score at 1 SE, ~±10 Elo; burst-299 had 592 of 820 rows head to head after 50 min, ±0.020). The rest are AI matchups played by both policies in turn (paired), with the handicap rungs.
Extend a burst that leans ≥+10 by another hour before deciding.

**Re-judging what leaned up.** The old forks' 27M EMAs still exist. Sharp bursts against the control re-judge them
without training: 296 (lr 4.5e-5, +17 ±28 in burst-296), 294 (vf-coef 1.0, +11), then 293 (γ 0.9999, -4). If two or
more hold at ~+15, they stack in one fork (small gains compound: that is how the plateau would move).
