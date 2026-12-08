# Outside review: the attempts, the games, and what to try next (2026-12-05)

An outside read of the record and of the games, asked for by the user. Read-only: nothing was launched, no GPU used.
Three parts: an audit of the attempts (1), the games with numbers (2), ranked proposals (3).

**Data used.**

* The record: `experiment-log.md`, the memory's full-game track, the plateau notes of 12-03 and 12-04, the weakness, loss
  and rating-levers analyses, both literature notes.
* **Burst rows**, bursts 269 to 300 (28,682 rows). Most tables use the six bursts under the current recipe and hero
  rule with many direct games (`burst-299`, `296s`, `temp`, `294s`, `300`, `mined`): **7,634 head-to-head games**
  (15,268 sides, both sides' `prod` in each row), 2,036 games against the untaxed insane AI, 1,235 on the rungs.
* **Traces** of bursts 291 to 300: 497 games, 371 head to head (329 decided). They hold material, resources, heroes and
  both sides' value each step, no positions.
* **Training rows** of `fgself-293` to `300` (~10,000 games a fork).
* **People**: `runs/fullgame/human-replays-129/stats.jsonl`, 2,478 1v1 games of 1.29 (338 on Echo Isles), click times.
* The bursts' `.w3g` files hold **no actions** (both slots are computer slots; `w3g.read_replay` returns 0 actions for
  each one tried), so they add nothing without playing them back. The analysis rests on rows and traces.

Errors are ±1 SE. Near an even score, 0.01 of score is ~7 Elo.

## Summary

1. **The plateau is real at the sharp bursts' resolution, and the forks sit below their start.** The four sharp forks
   score 0.4855 ±0.006 against the control (4,325 games): −10 ±4 Elo on average, whatever was changed. The 13 older
   forks from 269's EMA scored 0.482 ±0.012 against it. The deficit is in the short games (under 15 minutes: 0.466
   ±0.014; longer: 0.494 ±0.009). The queued null fork is the right next run. Until it reads, "−12 ±10" and "0 ±10"
   should both be read against about −10, not against 0.
2. **Head-to-head games are decided at minutes 4-8 and then played out on one mine.** The lead is taken for good at a
   median 7.7 minutes, the game ends at 19.4. 34% of the games reach minute 22, 25.5% minute 25. By then the only mine
   is empty: in games of 25 minutes or more 62-75% of the sides have gathered 12,000 or more of its ~13,500 gold. No side
   expands (24 of 15,268). The 8.9% ties are these games: both sides alive (median 4 army units, 6 workers, ~800 gold
   banked), no income.
3. **Training is far from the judged game in three measured ways.** Of a fork's training steps, 8-10% are in the
   judged mode (real start, no target) and 3.4-4.3% are in the mode the sharp verdict is decided in (that, against
   agents). 63-67% of the steps carry a target, 51-61% start from a scenario, and self-play games are taxed toward even
   outcomes (human against undead: the undead's income cut by ~21%, the human then scores 0.42; judged, 0.045).
4. **The matchup table is frozen and lopsided**, and each race plays one composition: human 100% footmen, night elf
   100% archers, undead 90% ghouls, orc headhunters in 52-72% of its games against every race.

**Top five** (details in part 3): R1 a late second mine as a play-time rule; R2 the sharp re-judge of the
research-and-tech bias, then randomized bias draws; R3 an A/A burst and a check of the base before more forks; R4/R5
training on the judged game (no tax between agents, more real starts); R6 one specialist per race, orc first.

## 1. Audit of the attempts

### 1.1 What the record establishes

* **No tested recipe change is worth more than ~+20 at 27M.** Sharp results: act-EMA 7M 0.500, lr 4.5e-5 0.479,
  vf-coef 1.0 0.480, AI share 0.5 0.483 (each ±0.012-0.013 stratified, ~1,070 games).
* **The gains that held were discrete changes to what plays**, not to how it learns. A head-to-head-only Bradley-Terry
  fit over bursts 291-300 (10,046 games, relative to the control `291ema-heropick2`):

  | policy | Elo vs the control | games |
  |---|---|---|
  | 269's EMA with the rule at play time (`269ema-heropick2`) | +17 ±20 | 519 |
  | the control (291's EMA, trained 27M under the rule) | 0 | 8,945 |
  | plain 269's EMA (no rule) | −16 ±20 | 482 |
  | soup of 2026-11-26 | −89 ±22 | 379 |

  So 10 layers with act-EMA and the lesson fixes (269 over the soup) is worth ~+73 ±30 on this scale, the hero rule
  ~+33 ±28, and **27M of training under the rule (291) added nothing measurable** (−17 ±20 against 269's EMA with the
  rule).
* **Peer games are decided early.** 329 decided head-to-head traces: the loser last had as much material as the winner
  at a median 7.7 min (quartiles 4.5, 7.7, 12.2); 37% before minute 6, 52% before minute 8. In the 101 mirror games the
  winner is predicted from the material difference with AUC 0.55 at minute 4, 0.71 at 6, 0.87 at 10; from the two
  sides' value difference 0.66 at minute 4 and 0.78 at 8. The games then run to a median 19.4 min.
* **The strategy table does not move.** Part 2.1's table matches the one of 11-28 except human against orc (the
  gold-mine mask) and orc against night elf (worse).

### 1.2 What is guessed, not established

| claim in the record | why it is not settled |
|---|---|
| "The training setup is not the bottleneck" | A 27M fork moves the policy little (KL per update ~0.0008), and the burst resolves ~20 at 2 SE. A change worth +5 per 27M cannot be seen (the best line gained +33 ±10 over the ~25 forks from 236's average to the soup). The method can only confirm jumps. |
| "Shaping 0.5 is a narrow peak" (263: −99, 264: −74) | Both arms were 27M forks of a policy and a critic fitted at 0.5. The critic must re-fit first (262's value loss fell ×6 over its first 11M while the policy slid). The transient cost and the long-run effect are confounded. `--value-warmup` is 10 updates. |
| "The anchor holds macro up" (171) | 171 was judged on 10-31 against insane at ±30. 258 and 265 changed the anchor's form, not its presence. |
| "Mid-game choices are state, not cause" | Shown for two mined rules (Defend, altar-first). 288's randomized draws gave research +13 ±9 and tech buildings +16.5 ±9 Elo per logit; their probe (P4) was read at ±42 and never re-judged sharply. |
| "act-EMA 7M: no effect" | A slower EMA keeps 7% of the start's weight at 27M (3.5M half-life: 0.5%). If forks lose ~10 by drifting from the start, 0.500 is +10 against a null, by staying closer. Open until the null reads. |
| "Ties are hidden buildings / tower stand-offs" | True as far as it goes; part 2.3 adds that both mines are empty in 62% of the ties and nearly empty in the rest. |

### 1.3 Where the method can still mislead

| # | issue | evidence | size | fix |
|---|---|---|---|---|
| a | **The forks' common deficit.** A fork is judged against its own start. | 4 sharp forks 0.4855 ±0.006; 13 forks from 269's EMA 0.482 ±0.012; lost in games under 15 min (0.466 ±0.014, n=1,279) | ~−10 Elo on every verdict | Judge against the null fork's EMA as well (both as evals in one burst). Keep one null per base. |
| b | **A/A never run sharply.** The one same-network pairing (burst-mined: 291's EMA as the current against its own spec, both under the rule) | 0.471 ±0.018 (502 games), 1.6 SE under 0.5 | unknown, up to ~0.02 | One sharp A/A burst (R3). If it is not 0.5, alternate which policy is the current. Sides are random and show nothing (0.503 vs 0.496 over 17,054 rows). |
| c | **Re-basing on a level result.** 291 became the base on +10 ±30. | 269's EMA with the rule is +17 ±20 over it | ~−10 to −17 a re-base if (a) holds | Re-base only on a sharp +2 SE, confirmed by a second burst. |
| d | **The error bar is conservative.** Mirrored launches and lopsided cells cut the variance. | SE stratified by matchup 0.012-0.013 against 0.015 naive | −15% | Report the stratified SE (`ops.py burst`). |
| e | **Burst time goes where the information is not.** | Undead against orc, night elf and itself: 29% of games, 41% of game minutes, 23% of the outcome variance. Human-undead: 13% of games, 3% of the variance. The −50% rung: 4.8% of games, score 0.036 | ±10 could be ±8.5 | Drop the −50% rung in sharp bursts; draw cells in proportion to variance per minute and reweigh (R11). |
| f | **A fixed control as the only opponent.** | 300 beat insane more (0.916 vs 0.852, ±0.05 each) and lost the direct games | a fork can gain by fitting the control's habits, or lose by drifting from them | Keep the paired AI games; add the null as a second opponent (a). |
| g | **Uniform races hide where a change acts.** | One cell is 1/16 of the games: lifting orc against night elf from 0.147 to 0.25 is +0.006 pooled (+4 Elo) | per-cell rules are invisible pooled | In-cell bursts for per-matchup rules (the probe bursts restrict cells for plans; a `--cells` option for direct games is a small addition), then sum. |
| h | **The 27M horizon and the EMA.** | 260, 261, 267 at 54-81M did not climb, so it is not only the horizon; but only recipe variants were run long | recipe changes ≤ +10/27M unseen | For a recipe change worth testing at all, an 81M twin against a null twin (R10). |
| i | **Ties count 0.5 and take 40 minutes.** | 8.9% of games, 98% of games past 39.5 min | half a point each, the longest games | See R1; and (e). |
| j | **Extending only the bursts that lean up.** | the audit's rule ("extend at ≥+10") | a small upward bias | Fix the length before, or extend on either lean. |

## 2. The games

### 2.1 Head to head between near-equal policies (7,634 games)

Score of the row's race against the column's (both seats pooled, ~940-980 games a cell, ties half):

| | human | orc | undead | night elf | non-mirror |
|---|---|---|---|---|---|
| human | | 0.647 | **0.045** | 0.496 | 0.396 |
| orc | 0.353 | | 0.225 | **0.147** | 0.242 |
| undead | 0.955 | 0.775 | | 0.737 | 0.828 |
| night elf | 0.504 | 0.853 | 0.263 | | 0.557 |

Since 11-28: human against orc flipped (0.353 then, with the gold-mine mask since), orc against night elf fell (0.333
then). Orc is now the weakest race, and it gets 15% of the learner's sides (`--learner-races`).

**Length and ties.**

| pairing | median min | ≥25 min | ties |
|---|---|---|---|
| human-orc, human-night elf, orc-night elf | 14.0-14.3 | 2-7% | 0.1-0.4% |
| human-undead | 17.7 | 5% | 0.1% |
| human, orc mirrors | 16.5-17.4 | 11-13% | 0.4-3.6% |
| night elf mirror | 24.0 | 45% | 7.6% |
| undead mirror | 25.2 | 51% | 27.7% |
| undead-night elf | 28.4 | 66% | 19.6% |
| undead-orc | 30.5 | 67% | 34.3% |

**How each race plays** (all head-to-head sides):

| race | tier 2 | tier 3 | 2+ heroes | army's top unit | research levels | creeps | expanded | gold / lumber a min | first hero done | tier 2 done (median) |
|---|---|---|---|---|---|---|---|---|---|---|
| human | 18% | 1% | 0% | footmen, 100% of the army | 1.0 | 0.4 | 0 | 455 / 58 | 149 s | 14.0 min |
| orc | 81% | 26% | 4% | headhunters (79% of sides), 86% | 5.0 | 0.3 | 0 | 407 / 108 | 156 s | 8.1 min |
| undead | 97% | 91% | 76% | ghouls, 90% | 3.0 | 1.75 | 0.6% | 427 / 105 | 168 s | 7.8 min |
| night elf | 94% | 53% | 12% | archers, 100% | 1.35 | 0.8 | 0 | 511 / 130 | 151 s | 9.7 min |

Against peers three races do reach tier 2, but the army stays the tier-1 unit: the tier buys upgrades. "Tier-1
one-hero rush" fits the human and the games against insane; against peers it is "one unit type, one mine".

**Won against lost, mirrors** (decided games; the same race and near-equal weights, so race explains nothing):

| mirror | n | tier 2 W / L | research W / L | creeps W / L | workers trained W / L | gold a min W / L |
|---|---|---|---|---|---|---|
| human | 495 | 0.45 / 0.06 | 1.6 / 0.8 | 0.8 / 0.2 | 5.2 / 5.9 | 522 / 376 |
| orc | 513 | 0.91 / 0.81 | 6.1 / 3.6 | 0.3 / 0.1 | 8.1 / 10.8 | 523 / 367 |
| undead | 353 | 0.95 / 0.89 (2+ heroes 0.79 / 0.47) | 3.4 / 2.7 | 2.8 / 0.7 | 5.6 / 6.9 | 462 / 429 |
| night elf | 463 | 0.99 / 0.97 (2+ heroes 0.27 / 0.12) | 1.5 / 1.4 | 1.6 / 0.5 | 10.4 / 10.8 | 508 / 529 |

These are what winning buys (the side that won the fights of minutes 4-8 has the money and the safety), as the loss
analysis found. The rows cannot say what wins those fights, and the traces hold no positions. That is the largest gap
in what can be analysed (R12).

**The value head.** Its two sides' difference predicts the winner with AUC 0.68 at minute 4, 0.84 at 6 and 0.88 at 8
(all matchups; it knows the matchup table), then falls to 0.72 at minute 12 and 0.61 at 15, where the plain material
difference gives 0.92. That is the shaping, not a broken critic: the value's target is the outcome less the potential
already paid (returns within −5.2..+4.9 at shaping 0.5), so late in a game it mostly books material. Adding the
potential back restores 0.88-0.93 (mirrors and the balanced cells).

### 2.2 Against the insane AI (2,036 untaxed games, the control and the four forks)

Score 0.924; the −25% rung 0.515 (653), the −50% rung 0.036 (582).

| own race | all | under 15 min | 15-20 | 20-25 | 25+ |
|---|---|---|---|---|---|
| human | 0.939 (525) | 1.00 (467) | 0.78 (27) | 0.36 (14) | 0.00 (17) |
| orc | 0.946 (522) | 1.00 (361) | 0.93 (119) | 0.69 (32) | 0.10 (10) |
| undead | 0.821 (475) | 1.00 (297) | 0.79 (103) | 0.17 (41) | 0.15 (34) |
| night elf | 0.982 (514) | 1.00 (422) | 0.95 (79) | 1.00 (7) | 0.17 (6) |

Undead is the weak race here (against the night elf AI 0.69 of 130). In the 153 losses (24.0 min mean; wins 12.4) the
AI ends with 18.6 research levels to 2.9, 2.8 heroes to 1.2, 17.3 creeps to 1.3, max food 81 to 52, 937 gold a minute
to 478, and 0.61 expansions a game (the policy none). Unchanged from the notes of 11-28.

### 2.3 Long games: the mine runs dry

| game length | sides | gold gathered (mean) | ≥12,000 gathered | expanded | bank at the end |
|---|---|---|---|---|---|
| under 15 min | 4,554 | 5,812 | 0% | 0 | 396 |
| 15-20 | 4,274 | 8,263 | 0% | 0.2% | 511 |
| 20-25 | 2,544 | 10,766 | 24% | 0.3% | 657 |
| 25-30 | 1,502 | 12,212 | 63% | 0.3% | 830 |
| 30-39.5 | 1,002 | 12,666 | 75% | 0.1% | 1,066 |
| ties (40) | 1,392 | 12,396 | 62% | 0.1% | 1,029 |

* Gathered gold stops at ~13,500 (95th percentile 13,490, maximum 13,650). At the races' rates in 15-24 minute games
  (444-551 a minute) the mine is empty between minutes ~24 and ~30, night elf first and orc last.
* **After that neither side has an income.** A quarter of all head-to-head games (25.5%) are played partly in that
  state, and a third (34.4%) reach minute 22.
* **The ties** (683): 99% have undead, or are night elf or orc mirrors. Per side at the end: 4 army units, 6 workers,
  ~800 gold banked (medians); both sides had gathered 11,500 or more in 62%. One side sees enemy buildings in 69%,
  neither in 30%. With one undead side the undead is ahead in material in 84%. They are stand-offs between two sides
  that can no longer produce.
* The policy holds 500-1,000 gold unspent in these games, and 23% of undead sides build a second necropolis at home
  (median minute 16.6): gold for a hall is there.
* **Associations, not causes.** The 12 sides with a real expansion in judged games of 22+ minutes scored 0.83. In
  training games of 22+ minutes from real starts against agents, target sides that completed an expansion scored 0.81
  ±0.03 (233) against 0.50 ±0.015 without (1,135); but they are selected (a side that can expand late is ahead) and the
  balance tax favours sides with an expansion target. Only a randomized probe settles it (R1).
* A caution for anyone repeating this: the rows' `first` time of a hall type mixes real expansions with halls at
  home (`halls_home`); use `expansions`.

### 2.4 People (1.29 replays; click times, so ~55-140 s before completion)

| | people, Echo Isles (338 games) | the policy, head to head |
|---|---|---|
| first hero | ordered at 1.1-1.2 min (done ~2.0) | done at 2.5-2.8 min |
| tier 2 | ordered at a median 2.4 (orc), 2.9 (undead), 3.1 (night elf), 5.8 min (human); 98-100% by minute 12 | done at 7.8-9.7 min (human 14.0, in 18%) |
| second hero by minute 12 | 88-99% | undead 76% over the whole game, the others 0-12% |
| expansion by minute 12 / 16 | human 72 / 82%, night elf 64 / 78%, orc 29 / 39%, undead 14 / 22% | 0.16% ever |
| army: unit kinds with 3+ trained; top unit's share | 2.6-4.1; 0.39-0.53 | 1.0-1.6; 0.86-1.00 |
| items bought | 10-27 a game | ~0.2 |
| games of 25+ minutes | 13% (all maps 9%) | 25.5% |

People's games are shorter although they develop far more: they end games the policy cannot end. The policy's long
games are long because nothing breaks a base and nothing pays for more army.

### 2.5 Training against judging

Share of a fork's training steps (fgself-299; 300 in brackets):

| | share of steps |
|---|---|
| with a target | 67% (63%) |
| from a real start | 48.5% (38.6%); the rest base2 24-27%, late 14-19%, natural 13-15% |
| against the AI | 40% (23%) |
| **judged mode: real start, no target** | **10.0% (8.0%)** |
| **of that, against agents** (what a sharp burst measures) | **3.4% (4.3%)**; with the natural starts ~5.5% (6.9%) |

`fgself-301` (`--z-share 0.25`) lifts the last row to roughly 11%. The start mix is the other half of it:

* base2 (24-27% of the steps) trains a two-base game that judged play reaches in 0.16% of sides;
* late (14-19%) starts at minutes 8-16, after the minutes that decide peer games;
* natural (13-15%) is a real start with the naturals' camps removed.

**The balance tax.** With `--win-balance 0.5` the self-play games (and ~47% of the past-snapshot games; the exploiter's
mostly not) cut the favoured side's income. Training rows of 296, 299 and 300, the row side's score:

| matchup (row vs opponent) | tax on the favoured side | taxed score | untaxed training score | judged score |
|---|---|---|---|---|
| human vs undead | undead −21% | 0.42 (854) | 0.18 (827) | 0.045 |
| human vs night elf | night elf −13% | 0.61 (962) | 0.43 (932) | 0.496 |
| orc vs night elf | night elf −11% | 0.51 (597) | 0.38 (344) | 0.147 |
| orc vs undead | undead −12% | 0.36 (378) | 0.35 (353) | 0.225 |
| undead vs orc | undead −15% | 0.65 (811) | 0.86 (871) | 0.775 |

In a fifth to a third of its training steps the learner plays a matchup that does not exist in judged games: its
human wins 42% against an undead on four fifths of its income, by the same attack that scores 0.045 untaxed. The tax
was built on 10-23 for another purpose (even games in target play) and has never been run off since (R4).

### 2.6 Smaller checks

* **Orc's army by matchup** (head-to-head games of 10+ minutes, bursts 291-300). Orc plays two lines: headhunters
  from minute 3-5 (52-72% of its games by opponent) or grunts only. Against night elf grunts only scores 0.221 ±0.020
  (418) and headhunters 0.111 ±0.011 (873); in the mirror it is the reverse (0.420 ±0.025 against 0.52-0.55). Against
  human grunts only is +0.05 (1.6 SE), against undead level. The choice is made at minute 3-5, mostly before contact.
  Pooled it is small (R7).
* **Shared noise: no effect.** Randomized per game. Training games against the real AI without a target: 0.901
  (1,640) without, 0.900 (1,624) with. Bursts against insane 0.920 / 0.903 (±0.006), the −25% rung 0.526 / 0.501
  (±0.017). Not a lever.
* **Forks by race.** The four sharp forks are below the control as every race (orc 0.296 vs 0.326, undead 0.718 vs
  0.766, night elf 0.530 vs 0.555, human 0.415 vs 0.426): no single race carries the deficit.

## 3. Proposals, ranked

| # | proposal | kind | cost | expected (Elo) |
|---|---|---|---|---|
| R1 | a late second mine as a play-time rule, then trained with | spec rule, then a fork | ~1.5-2 days of code, a burst, then a fork | +10 to +30 |
| R2 | sharp re-judge of the research and tech bias; then randomized bias draws in a burst | probe | a burst; ~100 lines for the draws | 0 to +30 |
| R3 | A/A burst and base check before more forks | probe, method | one 2.5 h burst | none directly; up to +17 from the base; removes ~10 of bias per verdict |
| R4 | no balance tax between agents | fork | a fork and a burst | −10 to +20 |
| R5 | more real starts in training (after 301 reads) | fork | a fork and a burst | 0 to +20 |
| R6 | one specialist per race, routed; orc first | fork, spec | a fork and an orc-only burst; then three more | +10 to +30 pooled |
| R7 | composition by matchup, probed in the cell; orc against night elf first | probe | small spec extension, 1 h a cell | +3 to +8 a cell found |
| R8 | soup of the 291 line's EMAs | probe | CPU, a burst | 0 to +20 |
| R9 | siege in numbers against the fortress (a count macro) | rule | ~1.5 days, cell bursts | +5 to +20 |
| R10 | 81M twin runs for recipe changes | method | two nights a change | makes ≤ +10/27M effects visible if they accumulate |
| R11 | burst efficiency (no −50% rung, cells by information, stratified SE) | method | small | ±10 becomes ~±8 |
| R12 | positions in the traces (the first fights) | logging | ~0.5 day | enabler |
| R13 | one clean shaping arm: decay by game minute after a critic warm-up | fork | a fork and a burst | −20 to +15 |

No input or size change is proposed: four input additions (summary, camps, belief, economy) and three sizes read
level, and nothing in the games points at what the policy sees.

### R1. A late second mine as a play-time rule

* **Mechanism.** After minute ~23-28 neither side has an income (2.3). A side that takes its natural before its main
  empties keeps ~450-550 gold a minute for the rest of the game, about 6,000 gold over a tie's last 12 minutes. The
  rule, on the spec's side only: once the main mine holds under ~30% (minute ~17-19), the base is safe and the bank
  covers the hall, the harness gives the existing `macros.EXPAND` order (the hall at people's spot; undead haunts the
  mine). If the natural's camp stands, the army is sent first under the checks `teacher._early_camp` already has
  (escort, hit points, strength margin). When the hall is done, the dry mine's gold workers are sent to the new mine
  (a rewrite of the kind bit 512 does). Once a game.
* **Evidence.** 34% of head-to-head games reach minute 22 and 8.9% tie, with both mines empty in 62% of the ties and
  ~800 gold banked. Expansions 0.16%. Long games with a late expansion score 0.81-0.83 (confounded). The policy
  has played two-base games in a quarter of its training steps (base2), so a second mine is not new to it.
* **Expected.** If the rule's side wins 55% of its 22+ minute games: +0.017, +12 Elo. At 60%: +24. Half the ties
  alone: +15. Nothing fires before minute ~17, so short games cannot pay for it.
* **Test.** A spec key (`"late_expand": {"below": 0.3}`) read in the side's own view, as `hero_picks` and
  `build_first` are. A sharp burst, the control as the current and the control with the rule as the eval. Read the
  direct score, the score in 22+ minute games, the tie share of undead-orc, undead-night elf and the undead mirror,
  the share of sides past 13,500 gold gathered, and games of 20+ minutes against insane (0.17-0.36 now for human and
  undead). Log `late_expand` (asked, hall done, workers moved, gold from the second mine). An optional pre-test with
  no code: a probe-burst plan whose only item is a hall due at ~1,050 s, in the three tie-heavy cells.
* **Risks.** The camp fight costs units; the hall is lost to a raid (−385 gold); workers die on the way; a night elf
  tree and an undead acolyte have their own paths. The threshold may want tuning by race.
* **Past, and how this avoids it.** 254 and 256 (a second base by minute 11-16) starved the army in the rush's
  minutes: this fires after them and only from a bank that covers it. 223 (the late capped lesson) expanded in 11% of
  17+ minute games and was not kept at −0.11 against insane, but ran 2.47 uncapped camp lessons a game, which the log
  names as the likely cost; it was judged at ±30 against insane, not on ties or peers. 195 (dry mains) and 173/190
  (base2) changed starts and brought no expansions in judged games. This is a rule: no labels, so no pull on other
  orders, nothing to fade, one firing a game. If it gains at play time, train with it on (as 291 did with the hero
  rule) and judge against the control with the rule.

### R2. The research and tech bias, judged sharply; then randomized draws

* **Mechanism.** A fixed logit bias on order groups at play time moves what the policy makes without training.
* **Evidence.** 288's per-game draws are the record's only randomized estimates of a mid-game lever: tech buildings
  +16.5 ±9.0, research +13.1 ±8.7 Elo per logit (3,164 games). The spec exists
  (`runs/fullgame/specs/291ema-heropick2-research.json`, +1 on both) and acted (+0.6 research a game). Its only test
  was 103 direct games: +15 ±42 here, "+10 ±42" in the log. In burst-295 the fork scored 0.413 against this spec and
  0.494 against the plain control.
* **Expected.** +30 ±13 if the two add; more likely +5 to +15. Two SE of a sharp burst is ~+17-20.
* **Test.** Step 1, no code: a sharp burst as burst-temp was run, the control as the current, the research spec as
  the eval, 1.5 h; extend if it leans either way by 1 SE. Step 2, ~100 lines: an eval spec whose bias vector is drawn
  per game (`"bias_draw": {"sigma": 1.0}`, logged in the row), so one 3-4 h burst gives all seven groups at ~±10 a
  logit, by race. Fix the best vector, confirm it in a clean burst.
* **Risks.** The draws were measured on raw training weights against mixed opponents; the bias may only move games
  that are already won.
* **Past.** Group biases as *training* exploration (288) were level; this is the play-time use. The temperature
  probes (closed) sharpened every order alike; this moves named groups with randomized support.

### R3. An A/A burst and a check of the base, before more forks

* **Mechanism.** Every verdict is "fork minus control". If the control's seat or the fork procedure carries a
  constant, each verdict carries it.
* **Evidence.** 1.3 a-c: forks −10 ±4 on average; the one A/A pairing 0.471 ±0.018; 269's EMA with the rule +17 ±20
  over the control.
* **Test.** One 2.5 h burst, the control as the current, two evals: its own spec (A/A, expected 0.500 ±0.013) and
  `269ema-heropick2` (the base check). Then read `fgself-302` (the null) against the control *and* keep its EMA as a
  second eval in every later fork's burst.
* **Decisions it feeds.** A/A off 0.5 by 2 SE: alternate the current's seat. The older base ahead by 2 SE: fork from
  it. The null at about −10: re-read 299 as +10 (a slower EMA, or a soup with the start, then earns a second look).
* **Risks.** None beyond 2.5 h of GPU.

### R4. No balance tax between agents

* **Mechanism.** The tax makes lopsided matchups even in self-play, so the weak side is rewarded for play that fails
  untaxed, and the strong side never trains at its real income (2.5). The h2h rating is paid in exactly those cells.
* **Evidence.** The table in 2.5. Human against undead: 0.42 taxed, 0.045 judged; the human's heroes die at the
  fortress (loss analysis). The value does not read the tax (`--value-tax 0`).
* **Expected.** Unknown sign at 27M: −10 to +20. The weak side's games become mostly lost, so its gradient there
  shrinks; what remains points at the real game.
* **Test.** A fork with `--win-balance 0 --balance-step 0` (or the tax kept for target sides only, a small change in
  `balance.py`'s features). Judge pooled, and by the cells human-undead, orc-night elf, orc-undead on both sides.
* **Risks.** PFSP records and `--pfsp-data` were tuned around the tax. The untaxed human may simply lose and learn
  nothing in 27M (then the cell needs R9, not this).
* **Past.** Never run off since `fgself-136`. 174 was the AI's curriculum tax (kept). 184 (`--value-tax`) was stopped
  at 0.41. `next-experiments.md` lists a *stronger* tax as a bold idea; the judged table argues the other way.

### R5. More real starts

* **Mechanism.** Peer games are decided at minutes 4-8; the forks lose the short games (1.3 a); 51-61% of the steps
  start elsewhere, 24-27% in two-base states judged play never reaches.
* **Expected.** 0 to +20. If 301 (targets) reads up, this is the same lever's other half; if 301 reads level, lower
  this.
* **Test.** `--scenarios natural,late,late,late --scenario-share 0.5` (base2 out, fewer scenario games), one change,
  against the control and the null. If R1 is kept and trained with, base2 comes back: with the rule, two-base states
  are reached.
* **Risks.** Late starts were kept twice for the long game (166, 197's line); base2 lifted undead (173). Read games of
  20+ minutes against insane and the tie share beside the pooled score.
* **Past.** 186 (no natural) and 190 (more base2) were not kept, 173 kept at "level": all at ±30 against insane.

### R6. One specialist per race, routed

* **Mechanism.** One network plays four races; forks trade them (true SD ±50-60 a race, pooled ±17). A fork whose
  learner plays one race gets 2.9× (human, undead) to 6.7× (orc, night elf) the data on it and no trade-off. At play
  time a `router` spec picks the network by own race.
* **Evidence.** Orc is weakest (non-mirror 0.242) on 15% of the learner's sides. 288 and 290: undead +130, orc −180
  in one fork. The router's one honest member (288's undead) carried over (+49).
* **Expected.** +10 to +30 pooled if each race gains +40 to +100.
* **Test.** One fork with `--learner-races orc:1` (27M), then a burst where the current plays orc only (a small flag
  in the launch's race draw): ~1,100 orc games in 1.5 h, ±0.013 for orc alone, where a pooled burst gives a quarter of
  that. Go on to the other three only if orc gains 2 SE. The cheap variant, one fork: `--learner-races
  human:0.25,undead:0.2,orc:0.35,nightelf:0.2`.
* **Risks.** A specialist's self-play opponent decays as the other races (pair it with the base as a fixed league
  member). Four networks in the inference.
* **Past.** The router of burst-levers (−17) picked the best of 29 policies on noisy cells; these are trained for
  the purpose. 237 (orc 0.30) was not kept on 11-20 against insane, where orc scored 0.93-1.00 and had nothing to
  gain; the peer table did not exist then.

### R7. Composition by matchup, probed in the cell

* **Mechanism.** As the hero rule: an early choice with a measured cost in a matchup becomes a rule there.
* **Evidence.** 2.6: orc against night elf, grunts only 0.221 against headhunters 0.111 (+0.11 ±0.023); the mirror
  reversed.
* **Expected.** +0.007 pooled (+5 Elo) for that cell; the table over 16 cells is what could reach the hero rule's
  size. Human, night elf and undead have no variation to mine (one unit in 90-100%), so their cells need draws (R2's
  step 2 with unit classes), and untrained units will read low at first.
* **Test.** `classes` keyed by opponent race and a `--cells` option for direct games (both small), then a cell-only
  burst (orc against night elf, ~1 h, ±0.015: the association is 7 SE). Keep a rule only on +2 SE in its cell.
* **Risks.** Partly state (a side that survives makes more grunts); the cell burst settles it. Many small rules
  invite selection on noise: one confirmation burst over the whole table at the end.
* **Past.** The second-hero and undead first-hero tables stopped at ~+5 pooled each for the same arithmetic; in-cell
  bursts are what makes such rules testable.

### R8. A soup of the 291 line's EMAs

* **Mechanism.** The forks from one start drift race by race in different directions; their mean cancels drift.
* **Evidence.** The soup of 11-26: +28 ±19 over 252's average, level with its best member. Race drift ±50-60.
* **Expected.** 0 to +20.
* **Test.** `scripts/soup.py` over the 27M EMAs of 291, 293, 294, 296, 299, 300 (301 and 302 when done), as a spec
  with the hero rule, in a sharp burst.
* **Risks.** Members further apart than the first soup's.
* **Past.** soup-269line scored 0.396 against 269's EMA (77 games), but its members were trained under three
  different mask sets. These share one rule set.

### R9. Siege in numbers against the fortress

* **Mechanism.** The three cells against undead hold the most room (0.045, 0.225, 0.263; +0.06 pooled if all reached
  0.5) and most ties.
* **Evidence.** The drill probe: 4-6 siege units on the field lift the attacker by +0.16 to +0.25 (3.4-5.5 SE). The
  plan probe: the policy makes the plan's buildings (99-100%) and ~1 siege unit of 5-8.
* **What is new.** The missing step is the count, not the chain. A macro on the spec's side, in these cells, once the
  siege building stands and 4+ towers were seen: keep N siege units queued (as the auto skills of `--macros 3`).
* **Expected.** +5 to +20 pooled: the drills placed the siege for free, a real game pays ~900 gold for five.
* **Test.** Cell bursts (human, orc, night elf against the control's undead), with the tier-2 plan as the target or
  with R2's tech bias to get the building.
* **Risks.** The line was worked hard already (probe, drills, 287); two steps (the building, then the count) must both
  hold.

### R10. Twin runs to 81M for recipe changes

* **Mechanism.** 1.2's first row. A change worth +5 per 27M is +15 at 81M if it accumulates.
* **Test.** The null twin first (302 continued to 81M, EMAs at 27, 54, 81M), then a change's twin, judged against the
  null at equal steps.
* **Past.** 260, 261, 267 at 54-81M did not climb; each was read against the start, not against a null of equal
  length.

### R11. Burst efficiency

Drop the −50% rung from sharp bursts (4.8% of games, score 0.036). Draw matchup cells in proportion to outcome
variance per game minute and reweigh to the uniform table (undead against orc, night elf and itself cost 41% of the
minutes for 23% of the variance). Report the stratified SE. Together about ±8 where it is ±10 now, or the same error
in an hour.

### R12. Positions in the traces

The games are decided in the fights of minutes 4-8, and nothing recorded says where they happen or who starts them.
Per step and side: the army's value and centroid, its distance to both halls, the hero's hit points; per unit lost:
the place. With ~50 traces a burst this answers, within a week of bursts, whether the side that attacks first into a
base loses (a defender's edge), which would be a rule of R1's kind for the half of the games decided before minute 8.

### R13. One clean shaping arm

* **Mechanism.** Late in a game the critic's target is mostly material bookkeeping (2.1). `--shaping-decay` (the
  shaping times d^(minutes/10)) leaves the first ten minutes as they are and lets the outcome dominate later.
* **Test.** `--shaping-decay 0.7` with a long critic warm-up (`--value-warmup` ~300, the policy held) so the critic's
  re-fit is not charged to the change (1.2's second row).
* **Expected.** −20 to +15; the value is in settling whether "0.5 is a narrow peak" is the reward or the transient.
* **Past.** Shaping decay was level in October (104) at ±30; 263 and 264 changed the weight with a 10-update warm-up.

## Suggested order

1. After burst-301: **R3** (2.5 h) and **R2 step 1** (1.5 h). No code.
2. `fgself-302` as queued; its EMA becomes the second eval of every fork's burst.
3. Meanwhile on the CPU: build **R1** and R2's draws; **R8**'s soup file.
4. Bursts: R1, R8. Forks, one change each, in this order: R4, R5 (or R5 first if 301 reads up), R6's orc fork.
5. R7 and R9 as cell bursts when a slot is free; R11 and R12 with the next harness change.

## Scripts

The tables come from short scripts (a compact cache of the bursts' rows, then one script a table), copied to
`scripts/levers/review-2026-12-05/` (`load.py`, `h2h.py`, `bt.py`, `games.py`, `sides.py`, `mine.py`, `ties2.py`, `mix.py`,
`tax.py`, `traces*.py`, `human.py`, `orc2.py`, `forkrace.py`, `info.py`, `noise.py`). Their row caches (`*.pkl`) were in
the session's scratchpad and are not kept: `load.py` rebuilds them; paths inside may need pointing.

## Follow-up (2026-12-05, after the review)

* R3 and R2 step 1 are queued as one burst, **burst-aa** (4 h, after the null fork `fgself-302` and its burst): the
  control spec as the current against `291ema-heropick2-aa` (the same policy under its own name: the A/A),
  `269ema-heropick2` (the base check) and `291ema-heropick2-research` (the research and tech bias), `--vs-share 0.6`,
  ~950 head-to-head games each (±0.016).
* The bug finder of the same evening (experiment log, "Bug finder 13") adds a training mismatch of 2.5's kind: 48% of
  the target games on a ruled side drew a target whose first hero the hero rule masks.

**burst-aa's results** (19:17-00:10, 4.8 h; eval scores against the control, 1 SE):

| eval | score | h2h games | reading |
|---|---|---|---|
| A/A copy of the control | 0.508 ±0.014 | 1,097 | the sharp burst reads even: no seat bias (R3) |
| 269's EMA with the rule | 0.499 ±0.014 | 1,120 | level with the control: the base stays (R3) |
| research and tech bias +1 | 0.505 ±0.015 | 993 | level: not kept (R2 step 1) |
| R1 as first built | 0.485 ±0.014 | 1,163 | 232 of 1,480 sides asked, 19 halls done, no worker moved: it held the army for little; fixed in 086028a, to re-test |

**burst-r1s's results** (2026-12-07 11:10-14:13, 3 h; eval scores against the control, 1 SE):

| eval | score | h2h games | reading |
|---|---|---|---|
| R1 fixed (086028a) | 0.491 ±0.014 | 1,173 | -6 ±10, level: asked on 68 of 1,462 sides (median minute 19), 84 camp tries of which 46 called off for enemies near, 7 halls done (median minute 22.7); with the hall done 4 workers moved and 2,530 gold from the second mine (medians). The mechanics work; the trigger (main under 30%, base safe, bank, free natural) is met too rarely to move the score. Not kept |
| soup of the 291 line (R8: 8 EMAs, 291 + its forks 293-302) | 0.504 ±0.013 | 1,254 | +3 ±9, level: each member sits -10 to -21 under the control, their mean at it. The drift cancels, no climb. Not kept |

**More results (2026-12-07):** the slower act-EMA continued to 54M (burst-299b) -6 ±15 against the control: the act-EMA line is closed. **R4, no balance tax between agents** (`fgself-303`, burst-303, 1.5 h): **0.451 ±0.021 against the control (524 h2h), -34 ±15; 0.481 ±0.020 against the null's EMA (558 h2h), -13 ±14. Not kept.** The cells it was meant to lift did not move (303's side, against the control / the null's EMA): human vs undead 0.081 / 0.086 (37 / 35 games; peer pool 0.038), orc vs night elf 0.105 / 0.192 (38 / 26; pool 0.142), orc vs undead 0.156 / 0.205 (32 / 39; pool 0.229). Long games vs insane 0.57 (23) against the control's 0.72 (18). The untaxed weak side lost its games and learned nothing that carried in 27M, the review's named risk. R6 (the orc specialist, `fgself-304`) runs next.

**R6, the orc specialist** (`fgself-304`, burst-304 stopped at 55 min for the shutdown, 1,031 rows): the router (orc: 304's EMA; the others: the control's) with the current orc in every launch scores **0.484 ±0.018 (756 h2h)** against the control: the orc gain is 2 × (0.484 − 0.5) = **−0.03 ±0.04**. Split: 304's orc against the control's other races 0.235 ±0.024 (311) against the control's own orc there 0.266 ±0.027 (276); the orc mirror 0.536 ±0.038 (169). Against insane 1.00 (82) vs the control's orc 0.95 (81). The +40 to +100 per race the review expected is ruled out at ~2.5 SE for orc at 27M. Not kept; the other three specialists not started.

