# Ideas for a large rating gain: what the games, the traces and the history say (2026-12-07)

An outside analysis. It follows `fable-review-2026-12-05.md` and does not repeat its R1-R13. All numbers come from
the scripts in `scripts/levers/ideas-2026-12-07/` (list at the end). Nothing was launched, nothing on the GPU.

Data used:

* **Rows:** 41,683 evaluation games of bursts 269 to 303. The **peer pool** is the 12 bursts whose sides are 291's
  EMA with the hero rule, its forks or its play-time variants: 17,713 head-to-head games, ~1,100 a cell.
* **Traces:** 1,322 replays with a trace and the orders' places (`.commands.json`); 920 are head to head.
* **People:** 95 Echo Isles 1.29 replays played back (190 sides).
* **Ratings cache** v11, read only.

"±" is 1 SE. Elo from a score near 0.5: 0.01 = 7 Elo.

## Summary

**The plain answer first.** The data shows no single lever that I can put at +50 Elo with confidence. It shows two
new ones of +10 to +45 each. Both are rules at play time, as the hero rule was (+27, the one gain kept since 12-01).
Both can be judged in one sharp burst without training. It also shows that the yardstick has a hole: the last ~100
Elo of head-to-head gain do not show against the insane AI.

### Ranked list

| # | idea | expected, pooled Elo | cheapest decisive test |
|---|---|---|---|
| I1 | **Opening book.** A rule plays the first ~75 s: no idle start, each race's best own opening | **+20 to +45** | step 0: a 10-line "hold" probe, one 1.5 h burst, measures what ~25 s are worth. Then the book, one 3 h burst |
| I2 | **Assault gate.** No new assault into undead's base, and none by undead into night elf or undead, unless the side is clearly stronger there | **+10 to +25** (up to +40 if a held base ties) | a spec key, one 3 h burst, read 5 cells |
| I3 | **A second yardstick.** The −25% rung, with twice the games; a gain counts when it shows on both | 0 (it changes which gains are believed) | one line in `burst_prep.py` |
| I4 | **One camp before the first fight.** A rule sends the hero and first units to the nearest easy camp once | −10 to +30 | a spec key on R1's camp code, one burst, after I1 |
| I5 | **The weak cells are the pool** (+66 Elo if five cells reach 0.5). Evidence for R4 (running) and R6 (queued); a follow-up if R4 reads up | +0 to +40, only with R4/R6 | none new: read burst-303 by cell |

I1 and I2 together: +30 to +70 if both hold. That is the only route to +50 I can back with numbers.

### The three most surprising statistics

1. **Head-to-head gains do not reach the AI.** 236's average is 103 ±15 Elo under the control head to head. At −25%
   income against the insane AI it scores 0.512 (346 games); the control scores 0.484 (462). Over 7 policies the
   slope is −0.030 ±0.014 per +100 head-to-head Elo. General strength would give +0.14. (`rungs.py`)
2. **The policy starts ~25 s late, in every mode.** Its altar is done at 89-93 s. People's is done at 69-71 s, the
   built-in AI's at 64 s (its undead 97). Those are the targets it is trained to follow. Its first order that spends
   money comes at a median of 12-25 s; people's first building stands at 5-10 s. (`people_opening.py`, `workers.py`,
   `targets_opening.py`)
3. **The side that walks into undead loses, and the critic says so.** Undead beats human at undead's own base in 99%
   of its wins (93 games). A new assault into undead costs −0.048 ±0.021 game score against not starting one in the
   same spot. With a material lead it costs most: −266 ±41 material, −0.073 ±0.027 score. 48% of the assaults in
   the losing cells start while the side's own value is under 0. (`decisive.py`, `assault_match.py`, `assault.py`)

## 1. Where the rating is lost

### 1.1 The 16 cells

Row side's score against the column side, ties as 0.5 (`cells.py`, 17,713 games, 1,023-1,189 a cell, SE 0.006-0.015).

| row vs column | human | orc | undead | night elf | row mean |
|---|---|---|---|---|---|
| human | 0.505 | 0.647 | **0.038** | 0.496 | 0.421 |
| orc | **0.320** | 0.504 | **0.229** | **0.142** | 0.299 |
| undead | 0.953 | 0.767 | 0.490 | 0.748 | 0.739 |
| night elf | 0.451 | 0.842 | **0.248** | 0.512 | 0.513 |

* Five cells are under 0.4 (bold). All five at 0.5 would be +0.095 pooled, **+66 Elo**. The largest is human against
  undead (+20 Elo alone).
* Ties are 8.9% of the games. They sit with undead: orc against undead 34%, the undead mirror 26%, undead against
  night elf 19-20%. Orc's 0.229 against undead is 5.8% wins and 34% ties.
* Every tie turned into a win of one policy would be +0.045 pooled, +31 Elo. That is the ceiling of any "finisher".
  It is not a +50 lever.

### 1.2 Game length

Head to head (`length.py`, 17,713 games): 10% end before minute 12, 38% in minutes 12-18, 26% in 18-25, 26% later.
All ties are in the last band (35% of it); 76% of those games have undead on a side.

Against the insane AI (`length.py`, the peer pool's bursts, every current):

| length, minutes | untaxed: share, score | agent at −25% income: share, score |
|---|---|---|
| under 12 | 47%, 1.00 (2,069 games) | 8%, 0.81 ±0.04 (90) |
| 12-18 | 40%, 0.986 ±0.003 (1,791) | 40%, 0.74 ±0.02 (477) |
| 18-25 | 10%, 0.58 ±0.02 (435) | 38%, 0.39 ±0.02 (454) |
| 25 or more | 3%, 0.10 ±0.02 (145) | 15%, 0.16 ±0.03 (181) |
| all | 0.924 ±0.004 (4,440) | 0.527 ±0.014 (1,203) |

Against the AI the rush wins by minute ~15 or the game is lost. At −25% income more than half the games pass minute
18. The −50% rung is at the floor: 0.036 ±0.005 (1,254 games).

### 1.3 What decides peer games: the first four minutes

**The critic knows early; the material count does not** (`value.py`, 806 decided head-to-head traces; AUC of telling
the winner):

| minute | critic's lead, all cells | material share, all cells | critic, mirrors (230) | material, mirrors |
|---|---|---|---|---|
| 2 | 0.52 | 0.59 | 0.49 | 0.47 |
| 3 | 0.62 | 0.49 | 0.64 | 0.44 |
| 4 | 0.72 | 0.45 | **0.72** | 0.52 |
| 6 | 0.86 | 0.59 | 0.77 | 0.70 |
| 8 | 0.89 | 0.79 | 0.80 | 0.79 |
| 10 | 0.85 | 0.88 | 0.79 | 0.87 |

In mirrors the race gives nothing away. At minute 4 the critic picks the winner with AUC 0.72 while the material
count is at chance. So the games are largely decided, in a way the network can see, before the armies have traded.
(After minute 12 the raw value is no use for this: it carries the shaping's potential, which is paid back at the
end. Its AUC falls to 0.43 at minute 20 while the material's is 0.94.)

**The first big fight** (`firstfight.py`, 920 traces; 300+ material lost by both in 20 s): minute 4.3 at the median
(quartiles 3.6, 5.2). Where it happens is fixed by the cell:

* Human attacks undead and night elf at their base in 100% of the games. Orc attacks undead in 89% and night elf in
  95%. Undead attacks night elf in 90%.
* The defender wins that fight: undead against human 0.74 (100 games), against orc 0.71 (126), in the mirror 0.79
  (52); night elf against human 0.86, against orc 0.81, against undead 0.96 (111).
* The side ahead after the first fight wins the game only 0.592 ±0.015 of the time (mirrors 0.602 ±0.028). The first
  fight alone does not decide; what follows it does.
* Mirrors, logistic fit: Elo per 10% of material lead before the fight +95 ±48; per 1.0 of the critic's lead +550
  ±92; defending −17 ±27 (nothing).

**The decisive fight** (`decisive.py`, 806 decided traces; the last time the later loser was not behind): minute 7.5
at the median (quartiles 4.2, 12.1).

| winner beats loser | games | fought at the winner's base | minute |
|---|---|---|---|
| undead beats human | 93 | **99%** | 5.0 |
| undead beats orc | 81 | 89% | 8.6 |
| undead beats night elf | 73 | 58% | 16.9 |
| undead beats undead | 49 | 57% (12% at the loser's) | — |
| night elf beats human | 38 | 95% | — |
| night elf beats orc | 79 | 87% | — |
| human beats orc or night elf | — | 3-4% (96-97% at the loser's) | — |

Undead and night elf win at home. Human wins by attacking, except against undead, where it attacks all the same.

### 1.4 The opening

**The policy against people and the built-in AI** (`people_opening.py`: 190 people's sides, 1,341 policy sides;
`opening.py`: 35,426 policy sides of the rows; `targets_opening.py`: the 5,305 targets of the pool). Seconds, medians.

| | human | orc | undead | night elf |
|---|---|---|---|---|
| people: altar placed | 6 | 5 | 10 | 6 |
| policy: altar's build order sent | 30 | 28 | 24 | 30 |
| people's targets: altar done | 69 | 69 | 71 | 69 |
| the AI's targets: altar done | 64 | 64 | 97 | 64 |
| policy: altar done (mean) | 92 | 93 | 89 | 91 |
| people: first hero alive | 122 | 123 | 134 | 122 |
| policy: first hero alive | 150 | 156 | 168 | 152 |
| people: workers alive at 60 s | 8.0 | 8.0 | 5.2 | 8.4 |
| policy: food used at 60 s (5 at the start) | 6.7 | 7.0 | 6.7 | 8.2 |
| people: gold banked at 60 s | 86 | 93 | 82 | 125 |
| policy: gold banked at 60 s | 249 | 366 | 276 | 386 |

The first half minute of the policy (`workers.py`, 593 head-to-head traces, 266-349 sides a race):

| | human | orc | undead | night elf |
|---|---|---|---|---|
| first order that spends money, s: median (10th-90th pct) | 20 (0-30) | 25 (11-34) | 12 (3-32) | 14 (7-19) |
| first worker ordered, s | 24 (11-36) | 29 (14-40) | 27 (10-46) | 14 (7-19) |
| gold banked at 30 s (500 at the start) | 451 | 547 | 423 | 541 |
| workers ordered by minute 1 / 2 / 4 | 1.7 / 2.9 / 3.1 | 2.4 / 4.8 / 5.6 | 2.0 / 3.7 / 4.5 | 3.8 / 9.9 / 10.5 |

* It is the policy's choice, not the harness: 10% of human sides spend at second 0.
* It is not taught: the targets say 64-71 s for the altar (the AI's undead 97). In the null fork's training games
  from a real start the altar is done at 89-107 s and the hero at 145-169 s, with a target and without
  (`targets_opening.py`, fgself-302, 53-980 games a group). With a target the human does make more workers (food
  8.9 at minute 1 against 6.6), so it can; the idle start stays.
* People are ahead in material by 21-32% at minute 1 and 10-25% at minute 2 (`people.py`). The policy's orc and night
  elf pass people by minute 4 (orc 3,527 against 3,319) because the policy buys only army. By minute 10 people's
  human has 6,533 against 3,598.

**What the opening is worth inside the policy's own range** (`opening.py`, 17,713 games; logistic fit with the cell
as a fixed effect; a side's opening is a draw of the same policy before any contact, so this is close to causal).
Elo per +1 SD, the significant terms:

| race | term | Elo per +1 SD | in plain units |
|---|---|---|---|
| human | food at minute 1 (SD 0.6) | +54 ±5 | +84 a worker |
| human | hero later (SD 12.6 s), alone | −20 ±5 | −16 per 10 s |
| orc | first grunt later (SD 41 s) | −34 ±5 | −8 per 10 s |
| orc | food at minute 1 (SD 0.7) | +20 ±5 | |
| undead | crypt later, given the first ghoul | +72 ±16 | (the two are collinear: ghouls |
| undead | first ghoul later, given the crypt | −57 ±14 | right when the crypt is done) |
| undead | hero later (SD 12.6 s), alone | +26 ±7 | later is better |
| night elf | altar later (SD 4.6 s) | −17 ±7 | |
| night elf | moon well later (SD 4.5 s) | +18 ±7 | later is better |

* One side's fitted opening effect has an SD of 54 (human), 40 (orc), 44 (undead), 20 (night elf) Elo.
* Dose (`opening_dose.py`, Elo against the cell's mean): human food at minute 1 under 6: −131 ±21 (3% of sides); 6:
  −27 ±7 (33%); 7: +25 ±6 (57%); 8: +32 ±19 (7%). Orc first grunt before 130 s: +74 ±18 (8%); after 220 s: −67 ±15
  (8%). Undead food under 6: −98 ±20 (5%). Human altar done after 110 s: −151 ±49 (1%).
* The start spot is no confounder: slot 0 scores 0.486-0.504 in the four mirrors (±0.02), and the timings do not
  differ by slot (`opening_side.py`).

**Held out** (`opening_side.py`: fit on half the games, read the other half; both ways). The fitted difference's
slope on held-out games is 0.88 ±0.09 and 0.66 ±0.08: mild overfit. The held-out result of the sides whose opening
the fit calls good:

| race | best quartile: held-out score over the cell's mean (two halves) | best decile | worst quartile |
|---|---|---|---|
| human | +0.023 ±0.016, +0.046 ±0.014 | +0.069 ±0.026, +0.069 ±0.023 | −0.076, −0.062 |
| orc | +0.031 ±0.018, +0.025 ±0.015 | +0.066 ±0.027, +0.047 ±0.024 | −0.033, −0.061 |
| undead | +0.012 ±0.017, +0.020 ±0.014 | +0.035 ±0.028, −0.014 ±0.022 | −0.027, −0.064 |
| night elf | +0.031 ±0.017, +0.047 ±0.017 | +0.028 ±0.029, +0.066 ±0.026 | +0.001, −0.014 |
| mean | **+0.030 (+20 Elo)** | **+0.046 (+32 Elo)** | −0.042 (−29 Elo) |

So a policy that always played its own best-decile opening would be about +32 Elo, held out. People's and the AI's
openings start 20-25 s earlier still, outside the policy's range.

**What does not show an effect inside the range:**

* A worker more by minute 2: human +1 ±32, orc −13 ±25, undead +24 ±20, night elf −38 ±30 Elo (`workers.py`, 593
  games). The human signal is about how early the first workers come, not how many.
* The first spending order 10 s later: human −51 ±25, orc −55 ±48, undead +1 ±10, night elf −10 ±26 (`workers.py`).
  Only human is at 2 SE. The idle start's cost is not proven for undead and night elf.
* Material at a fixed early minute: per +100 material −17 ±14 (minute 1), +12 ±13 (2), −9.5 ±3.9 (2.5), −1.8 ±5.8
  (3) Elo (`early_material.py`, 920 traces). What the money went into matters, not the sum.
* Material at the first fight does matter: per +1 SD orc +92 ±23, undead +89 ±25, night elf +44 ±25, human +17 ±27
  (`idle.py`, 920 traces; SD 384-617).

### 1.5 Assaults

An assault wave: 4+ units with a fresh attack-move within 2,200 of the enemy's start spot inside 10 s; a new wave
after 60 s without one (`assault.py`, 4,859 waves in 920 traces, 2.64 a side-game).

| attacker into defender | waves | 2-minute material swing above 0 | attacker wins the game |
|---|---|---|---|
| human into undead | 190 | **0.26** | 0.111 |
| orc into undead | 402 | 0.41 | 0.299 |
| night elf into undead | 283 | 0.38 | 0.300 |
| orc into night elf | 193 | 0.31 | 0.355 |
| undead into undead | 492 | 0.49 | 0.526 |
| undead into human | 156 | 0.92 | 1.000 |
| human into orc | 259 | 0.52 | 0.753 |
| night elf into orc | 146 | 0.81 | 0.846 |

Into undead, and orc into night elf: 1,560 waves, mean swing −162 material, above 0 in 40%. The other cells: 3,299
waves, +208, 55%.

**Matched** (`assault_match.py`). Every side, every 30 s from minute 3 to 14 when it is not already assaulting:
17,524 moments, 2,662 start a wave. Starting a wave less not starting one, inside the same cell, minute band, own
value band and material share band:

| cells | waves / moments without | material swing | game score |
|---|---|---|---|
| all | 2,425 / 9,347 | −31 ±15 | +0.008 ±0.009 |
| human, orc, night elf into undead | 397 / 806 | −99 ±37 | **−0.048 ±0.021** |
| undead into undead | 226 / 950 | −187 ±47 | **−0.071 ±0.029** |
| undead into night elf | 208 / 742 | −195 ±60 | **−0.075 ±0.031** |
| undead into orc | 163 / 1,529 | −47 ±62 | −0.030 ±0.021 |
| undead into human | 100 / 936 | −41 ±84 | 0.000 (undead wins them all) |
| orc into night elf | 122 / 532 | −48 ±55 | −0.021 ±0.036 |
| the rest (no undead; not orc into night elf) | 1,209 / 3,852 | +44 ±21 | **+0.059 ±0.015** |

Inside the cells into undead and orc into night elf:

| the side before the wave | waves | material swing | game score |
|---|---|---|---|
| own value under −0.1 | 113 | +17 ±80 | −0.112 ±0.025 |
| own value −0.1 to +0.1 | 358 | −120 ±39 | −0.068 ±0.024 |
| own value over +0.1 | 274 | −162 ±37 | −0.009 ±0.025 |
| material share over 0.52 | 292 | **−266 ±41** | −0.073 ±0.027 |
| material share 0.48-0.52 | 288 | −99 ±37 | −0.053 ±0.026 |

This is observational. A side that walks in may differ from one that does not in ways the bands miss. Read it as a
bound. But three things agree: against undead, and for undead against night elf and itself, the side that assaults
pays; it pays most when it is ahead (it throws the lead away); in the cells without undead, assaulting pays.

**First waves and the critic** (`assault.py`): a side's first wave started at an own value of −0.3 to 0: the game is
won 0.364 ±0.024 (305 waves), the swing is above 0 in 29%. At +0.3 to +0.6: 0.678 ±0.031 (214), 72%.

### 1.6 Macro, heroes, spells: what is not the gap

* **Supply.** Before the first fight night elf is at its food cap 25.7% of the time, orc 9.3%, undead 2.8%, human
  0.2% (`idle.py`). People in minutes 1.5-4.5: night elf 14.7%, orc 40.4%, human 13.7%, undead 15.6%
  (`people_supply.py`, 23-72 sides). Inside the policy the share has no effect (night elf −16 ±21 per SD, orc +24
  ±16). No gap, no lever.
* **Bank.** Before the first fight the policy banks 122-258 gold on average; people 181-292 in the same minutes.
  Level.
* **Food.** At the first fight the policy has 28.6-30.1 food. People at minute 4.5: 25.4-30.8. Level. In workers
  only human is behind: people's human has 11.5 at minute 3, the policy's ~8 (5 and 3.1 ordered); orc 12.1 against
  ~10.5; night elf 13.6 against ~15 (`people.py`, `workers.py`). People have the levels (next point).
* **Hero level.** People's first hero is level 2.0 (human) or 1.4 (the others) at minute 4 and 3.3-4.0 at minute 8.
  The policy's is 1.0 and 1.5-2.2 (`people.py`). Only 1-8% of the policy's sides are level 2 at the first fight; the
  median first level 2 is at minute 6.3-8.4 (`herolevel.py`). Sides that reach level 2 in minutes 4-6 sit +65 ±17
  Elo over their cell (492 sides), but that is partly the won fight itself. Level 2 before the first fight: +50 ±55
  (not established).
* **Hero deaths.** A hero dies in 900 of 920 games. The first death is late (median minute 14.3). The side whose
  hero dies first scores 0.157 ±0.011, but in mirrors 66% of these deaths come when it already holds under 45% of
  the material. Mostly a symptom (`herofirst.py`).
* **Spells.** Heroes cast: 29.1 spell orders a side-game, 1.36 a hero-minute (`spells.py`). No gap.

## 2. Is the yardstick sound?

**Inside the family, yes** (`transit.py`).

* No cycles: over 946 policy pairs with 60+ games the fit's chi² is 0.73 a pair (0.45 over the 238 pairs since
  11-28). One number per policy describes the head-to-head results.
* Checkpoints of one run differ little: 267's EMAs at 27/54/81M have a noise-free SD of ~5 Elo, window averages ~0,
  212's raw checkpoints 19.
* The A/A burst read 0.508 ±0.014. The start slot has no edge (1.4).

**Against the outside, no** (`rungs.py`, `rungs_time.py`).

| policy | head-to-head-only Elo against the control | vs insane, untaxed | agent at −25% | agent at −50% |
|---|---|---|---|---|
| 236's average | −103 ±15 | 0.924 (2,425) | 0.512 (346) | 0.021 (313) |
| 252's average | −91 ±14 | 0.910 (1,792) | 0.478 (276) | 0.021 (288) |
| 250's average | −90 ±18 | 0.877 (490) | 0.472 (124) | 0.030 (134) |
| 267's EMA, 54M | −72 ±16 | 0.909 (386) | 0.492 (127) | 0.046 (87) |
| soup 11-26 | −67 ±12 | 0.918 (2,778) | 0.538 (418) | 0.020 (464) |
| 269's EMA | +3 ±12 | 0.900 (1,948) | 0.457 (282) | 0.041 (341) |
| the control | 0 | 0.925 (1,727) | 0.484 (462) | 0.036 (507) |

* Slope at −25%: −0.030 ±0.014 score per +100 head-to-head Elo. If head-to-head Elo were general strength, +100
  would be +0.14.
* It is not the calendar. In the week of 11-30 the soup scored 0.614 ±0.042 (136) at −25%, the control 0.483 ±0.025
  (392), 269's EMA 0.464 ±0.036 (193). In the week of 11-23: 236's average 0.498 (292), 269's EMA 0.444 (89).
* Over 36 policies the ratings from head-to-head games alone and from AI games alone correlate at +0.27. Policies
  from −78 to +49 head to head all score 0.85-0.96 against insane.

**Reading.** Since 236's average (11-20) the family has learned to beat itself by ~100 Elo: the hero rule, 10 layers,
the fixes. Against the fixed outside opponent it has not moved. The two skills differ: against the AI the game is
won or lost by whether the rush ends it by minute ~15 (1.2); against kin by the first four minutes and where the
fight is (1.3, 1.5). A plan toward superhuman play needs the outside leg to move too. See I3.

**Two smaller points.**

* The rating pays 0.5 for a tie; training pays −0.5 (`--tie-value -0.5`). For the weak side of a lopsided cell a
  tie is the best result on offer (orc against undead: 34% ties, 5.8% wins).
* The −50% rung spends 1,254 games of the peer pool's bursts at a floor of 0.036. They measure nothing.

## 3. Ideas, ranked

### I1. Opening book: a rule plays the first ~75 seconds

* **Mechanism.** The policy idles at the start: its first spending order comes at 12-25 s, its altar is done 18-29 s
  after people's and the AI's (the AI's undead apart), its hero 28-34 s later, and it banks 250-390 gold at minute 1
  where people bank 80-125 (1.4). A rule of the harness plays the opening instead: workers from second 0, the first
  buildings at fixed times, in the order that the policy's own best openings show for that race. At ~75 s (the
  buildings placed, the hall's queue running) the policy takes over. If the burst says yes, train with the rule on,
  as with the hero rule.
* **Evidence.**
  * The opening varies between games of one policy and the result follows it: fitted SD of one side 20-54 Elo; held
    out, the best decile of own openings is +32 Elo, the best quartile +20, the worst quartile −29 (1.4).
  * Human: a worker more at minute 1 is +84 Elo (10 SE); the first spending order 10 s later is −51 ±25. Orc: the
    first grunt before 130 s is +74 ±18. Material at the first fight: +92 (orc), +89 (undead), +44 (night elf) Elo
    per SD.
  * The idle is not taught and training has not removed it: same times with targets that say otherwise (1.4).
  * The critic tells the winner of a mirror at minute 4 with AUC 0.72 (1.3): the early game is where peer games
    are decided.
* **Expected.** **+20 to +45.** The floor is the held-out best quartile (+20). +32 is the held-out best decile.
  The top assumes that the 20-25 s of idle are worth something on top; that is proven only for human, and step 0
  measures it. Not +50: undead shows no cost of a late start, and undead is the strongest race.
* **Test, step 0: what are 25 seconds worth?** A spec key `"hold_spending": 45`: the side's paid orders (train,
  build, research) are masked until second 45; harvest orders go through (one mask in `features.View.step`, ~10
  lines). The policy's own first spending order is at 12-25 s, so this is a forced delay of 20-33 s. The control
  against itself held:

  ```
  .venv/bin/python scripts/burst_prep.py burst-tempo fgself-302 runs/fullgame/specs/291ema-heropick2.json \
      runs/fullgame/specs/291ema-heropick2-hold45.json --vs-share 0.6
  setsid nohup .venv/bin/python -m warcraftsim.fullgame.evalworker --run burst-tempo --games 64 --processes 16 \
      --host tora-burst --hours 1.5 > runs/burst-tempo.log 2>&1 < /dev/null &
  .venv/bin/python scripts/ops.py burst burst-tempo
  ```

  (`fgself-302`: the run whose `run.json` and `vocab.json` the burst copies; any finished run of the recipe.)
  ~1,100 games, ±10 Elo, by race in `ops.py burst`'s table. This is causal, where my regression is not. If the
  delay costs under 10 Elo, drop the "no idle" half and build only the order by race. If it costs 30+, the book's
  upper range holds. (It assumes that 25 s lost and 25 s gained are worth about the same.)
* **Test, step 1: the book.** A spec key `"opening"` and a harness rule beside `lateexpand.py` (orders after the
  policy's; the policy's paid orders held until the book ends). `heuristic.HeuristicAgent` already has the parts:
  `_workers`, `_train`, `_supply`, `Placer`. Two books in one burst (3 h, ~1,100 games each):
  * `book-people`: people's median times (1.4's table).
  * `book-own`: no idle, then the race's own best pattern. Human: workers at once, altar first. Orc: barracks early.
    Undead: crypt and ghouls first, the hero later. Night elf: altar early, the moon well not before ~95 s.

  ```
  .venv/bin/python scripts/burst_prep.py burst-book fgself-302 runs/fullgame/specs/291ema-heropick2.json \
      runs/fullgame/specs/291ema-heropick2-book-people.json runs/fullgame/specs/291ema-heropick2-book-own.json \
      --vs-share 0.6
  ```

  Keep a book at +2 SE pooled (+20). Read it by race: a book may be kept for some races only (the spec per race, as
  `build_first`).
* **Test, step 2: train with it.** A flag `--opening` as `--hero-picks`, then:

  ```
  .venv/bin/python scripts/selfplay_fork.py PARENT fgself-30X --weights runs/fgself-291/averaged/ema-0000000026968463.pt \
      --set opening=book-own --title "opening book (I1)" --note "..."
  setsid nohup .venv/bin/python scripts/ops.py budget fgself-30X --at 26.9e6 --burst burst-30X --avg-from 17e6 \
      --current ema --no-swa-eval --vs-share 0.6 --hours 1.5 \
      --eval runs/fullgame/specs/291ema-heropick2-book-own.json > runs/budget-30X.log 2>&1 < /dev/null &
  ```

  (`--dry-run` first: the fork's EMA must play with the book in the burst.)
* **Risks.** The policy has rarely seen its hero at 122 s; minutes 2-4 may be played worse at first (the reason for
  step 2). The with-target games give some cover: there the human already has 8.9 food at minute 1. Against undead
  an earlier arrival may mean an earlier lost assault (I2). A book fixes what training could not; it also freezes
  it, so judge each race alone.
* **Past.** The altar-first probe (burst-mined) changed the order of two buildings, not the time: human +33 to +45,
  pooled level at ±16, because one race is a quarter of the games. The book moves all four races. Play-time
  temperature (T 0.85: +6, T 0.7: −15) sharpens toward the most likely order, which in the first seconds is "no
  order": it cannot remove the idle. I found no opening lesson in the log, and the lessons' history (collapse or
  fade) says not to try one; a rule has no loss to take the policy over.

### I2. Assault gate: no walking into the fortress

* **Mechanism.** With undead on either side, the side that starts an assault on the other's base loses material and
  games (1.5). The policy does it anyway: in training these matchups are taxed, so the same assault works there
  (the review's 2.5). A gate at play time masks attack-moves and moves of army units into the enemy base's radius
  unless the side's power there clearly exceeds what it has seen of the defender's, towers included. This is
  `--econ-masks` bit 2048 (`BCAgent._into_camp`, `teacher._power`: no lone hero into a stronger camp) with the
  enemy's base as the camp. On in five cells: human, orc and night elf against undead; undead against undead and
  against night elf. (Undead into human costs nothing, into orc −0.030 ±0.021: not gated.) Optional second
  condition: no new wave while the side's own value is under its cell's mean.
* **Evidence.**
  * Where games are lost: undead beats human at undead's base in 99% of its wins, orc in 89% (1.3).
  * Matched: a new wave into undead −0.048 ±0.021 game score; undead into undead −0.071 ±0.029; undead into night
    elf −0.075 ±0.031; when ahead in material −266 ±41 material and −0.073 ±0.027 (1.5).
  * Human into undead: the swing is above 0 in 26% of 190 waves.
  * 48% of the waves in the losing cells start at an own value under 0 (1.5): the network's own critic disagrees.
* **Expected.** **+10 to +25.** Five of 16 cells. The matched cost is 0.05-0.08 a wave; a side has 2-5 waves a
  game there; if the gate removes most of them and the effects do not simply add, +0.05 to +0.12 a cell: +0.016 to
  +0.037 pooled. **Upside to +40:** a tie pays 0.5. If the human only held its base against undead, the cell would
  go from 0.038 toward 0.5, +20 Elo from that cell alone. No game in the data shows a human that holds, so this is
  unknown.
* **Test.** A spec key `"assault_gate"` (per own race and opponent race; the margin as a number). One burst of 3 h:

  ```
  .venv/bin/python scripts/burst_prep.py burst-gate fgself-302 runs/fullgame/specs/291ema-heropick2.json \
      runs/fullgame/specs/291ema-heropick2-gate.json --vs-share 0.6
  ```

  Read the five cells (~140 games each in 3 h; the three cells into undead pooled ±0.02) and the pooled score.
  Keep at +2 SE pooled, or cell by cell where a cell gains 2 SE. Log the gate's refusals per side in the row (as
  `late_expand`'s report), so a "level" can be read: did it act?
* **Risks.** The gated side may stand idle while undead techs; ties rise (they pay 0.5 in the rating but are not
  wins). The gate may hold an army that would have won: set the margin from the logged power at the waves that did
  win. If R4 (fgself-303, no tax) is kept, the policy may learn this itself; then the gate is only a bridge.
* **Past.** `--hunt-press` and `--hunt-lesson` pushed the other way (press the enemy; neither kept). The fortress
  probes and drills (R9, 287) asked whether siege breaks the fortress; none asked what happens if the army stays
  home. Bit 2048 (no lone hero into a camp) is in the recipe's `--econ-masks` and is the template.

### I3. A second yardstick: the −25% rung

* **Mechanism.** Section 2: the family's head-to-head gains since 11-20 do not show against the AI. A verdict that
  reads only head to head can keep climbing a hill that leads nowhere outside the family.
* **Proposal.**
  1. Drop the −50% rung from the bursts and play its games at −25%: in `scripts/burst_prep.py`,
     `eval_handicap="0.25,0.5"` becomes `"0.25"`. A sharp burst then gets ~2× the −25% games at no cost.
  2. Print the −25% score beside the head-to-head verdict in `ops.py burst` (it has the rungs already) and pool it
     over a line's bursts: per policy ±0.025 after ~400 games.
  3. Call a gain "strength" only when the −25% score does not fall. Call it "family skill" otherwise.
* **Expected.** No Elo. It tells which of I1, I2, R4, R6 make the policy stronger and which only better at its kin.
  My guess from 1.2: I1 should show on both (tempo helps the rush end the game by minute 15); I2 should show only
  head to head.
* **Risks.** The AI is one opponent with one style. It is still the only one outside the family that the project
  allows (no games against people).
* **Past.** The handicap ladder was built on 11-20. I found no verdict in the log that rests on its −25% rung.

### I4. One camp before the first fight

* **Mechanism.** People's first hero is level 2 at minute 4 (human; 1.4 for the others); the policy's is level 1 in
  92-99% of sides at the first fight (1.6). People take a small camp with the hero and the first units on the way.
  A rule does it once: when the first hero is out, R1's camp code (`lateexpand.py`: the group held from the policy,
  the camp cleared only when the group is clearly stronger, called off when enemies are near) takes the nearest easy
  camp, then gives the army back.
* **Evidence.** Thin. Level 2 in minutes 4-6: +65 ±17 Elo over the cell (492 sides), partly the won fight itself.
  Level 2 before the first fight: +50 ±55. The defender wins the first fight (1.3), so arriving 40 s later is not
  clearly a cost.
* **Expected.** **−10 to +30.** A probe, not a bet.
* **Test.** A spec key `"first_camp"`, one sharp burst as above, after I1 (the book changes when the hero is out).
  Log level at the first fight and the camp's result in the row.
* **Risks.** The enemy's rush arrives while the army is at the camp. Units come home hurt.
* **Past.** Creep lessons collapsed or faded (245-248, 257); 276 (camp moves and inputs) was not kept; 277 (early
  creep starts) was level. All of them tried to make the policy want to creep, all game. This is one fixed errand
  that the harness runs, with nothing to learn and no loss.

### I5. The weak cells are the pool (evidence for R4 and R6; no new run)

* **The pool.** Five cells under 0.4 hold +66 Elo (1.1). Orc's three hold +35; human against undead +20.
* **The critic is wrong in exactly these cells** (`value.py`, the row side's mean value at minute 3 against its mean
  result; 95-154 games a cell):

  | cell | critic's value at minute 3 | result (+1 win, −1 loss) |
  |---|---|---|
  | human vs undead | +0.02 | −0.86 |
  | orc vs night elf | +0.19 | −0.57 |
  | orc vs undead | +0.15 | −0.50 |
  | night elf vs undead | +0.34 | −0.41 |
  | orc vs human | +0.25 | −0.37 |
  | undead vs human | +0.49 | +0.86 |

  In the mirrors, where the result is 0 by symmetry, the value reads +0.13 to +0.28: a constant optimism. With that
  taken off, the weak sides still read −0.2 to +0.1 where the truth is −0.4 to −0.9. The critic was trained on
  taxed games, where these matchups are near even. It cannot tell the weak side that its plan fails. This is R4's
  case from the value's side. fgself-303 tests it now.
* **What to read in burst-303.** Not only the pooled score: the five cells, and the critic's value at minute 3 in
  them (from the burst's traces, `value.py`). If the critic moves toward the truth and the cells do not move yet,
  the run is too short, not wrong: continue it to 54M before judging.
* **Follow-up if 303 reads up.** More of the learner's games in the weak cells: orc is 15% of the learner's sides
  today (`--learner-races human:0.35,undead:0.35,orc:0.15,nightelf:0.15`). R6's cheap variant
  (`--learner-races human:0.25,undead:0.2,orc:0.35,nightelf:0.2`) on top of the untaxed recipe.
* **Expected.** +0 to +40, and only through R4/R6. Listed so the statistics are in one place; not a new experiment.

## 4. Assumptions, questioned

* **Capacity.** Not the limit at 27M: 14 layers and wider were level (284-286). The critic already sees who wins at
  minute 4 (1.3). The loss is in what the policy does, not in what the network perceives.
* **Data.** The review's 2.5 stands: 3.4% of a fork's steps are in the judged mode. In the null fork (10,571
  training games) that is 312 games, ~20 a cell. A 27M fork cannot move a cell on 20 games.
* **Objective.** Three mismatches between training and the rating: the tax (critic wrong in the weak cells, I5);
  the tie (−0.5 in training, 0.5 in the rating); the shaping (the raw value is unreadable late, 1.3).
* **Exploration.** The opening shows that variation alone is not enough. The two sides' openings in a game differ
  by 56 Elo (SD of the fitted difference), and the mean has not moved. My reading, not measured: the result comes
  2,000+ steps after the choice, and the KL anchor prices every changed step. Where a choice is early, cheap to
  script and measurable in a burst, a rule beats waiting for the gradient. The hero rule was the first such case;
  I1 and I2 are the next two.
* **Bugs and harness limits.** None found in the yardstick (no slot bias, no cycles). The first orders are not held
  back by the harness (some sides spend at second 0).
* **Not done.** What the strongest past policies did differently in play: the older bursts' rows have no
  first-completion times (logged since 12-03), so 236's average and the control cannot be compared on the opening.
  Their food at minute 1 shows no trend (human 6.3 soup, 7.2 for 269's EMA, 6.8 the control; `opening_lineage.py`).

## 5. Considered and dropped

| idea | why dropped |
|---|---|
| supply rule for night elf and orc | people are at the cap as often; no effect inside the policy (1.6) |
| automatic spells | heroes cast 1.36 a hero-minute (1.6) |
| hero-safety rule | first deaths are late and follow a lost position (1.6) |
| more workers, as a bias | no effect of the count inside the range; only the timing (1.4) |
| a finisher for ties | ceiling +31 Elo with every tie won (1.1); siege drills (287) were level |
| a best response trained on the fixed control | the exploiters score 0.46-0.51 against the main (fgself-302, 2,651 games, `training_mix.py`); 243 (a fixed strong member) was −30 |
| focus fire for every unit | no gain in the heuristic bot's test (17/32 against 16/32) |

## Suggested order

1. I3's one line now (free; every later burst reads better).
2. I1 step 0 (the hold probe): ~10 lines and one 1.5 h burst. It sizes I1 before the book is built.
3. I2's gate and I1's book: each a spec key and a 3 h burst. Either order; the gate is less code.
4. Train with whichever rule is kept (one fork each, judged against the rule at play time alone).
5. I4 after I1. I5's readings with burst-303.

## Scripts

All in `scripts/levers/ideas-2026-12-07/`, run as `nice -n 10 .venv/bin/python scripts/levers/ideas-2026-12-07/X.py`.
Caches go to `$IDEAS_CACHE` (default: the session's scratchpad; set it to a lasting folder to keep them).

| script | what it gives |
|---|---|
| `load.py`, `common.py` | the row cache (bursts 269-303, streamed), helpers (logistic fit, AUC) |
| `traces_load.py`, `traces_orders.py` | the trace caches: material, bank, value, heroes, orders with places, by side |
| `cells.py`, `length.py` | 1.1, 1.2 |
| `value.py` | 1.3's AUC table; I5's critic table |
| `firstfight.py`, `fights.py`, `decisive.py` | 1.3: first push, first big fight, decisive fight, where |
| `opening.py`, `opening_dose.py`, `opening_side.py`, `opening_lineage.py` | 1.4: the regression, doses, held-out test, start slot, lineage |
| `people.py`, `people_opening.py`, `people_supply.py` | people's curves, opening times, supply |
| `workers.py`, `targets_opening.py`, `early_material.py`, `idle.py` | 1.4: the idle start, the targets' times, early material, macro before the fight |
| `assault.py`, `assault_match.py` | 1.5 |
| `herofirst.py`, `herolevel.py`, `spells.py` | 1.6 |
| `transit.py`, `rungs.py`, `rungs_time.py` | section 2 |
| `training_mix.py` | section 4: a fork's training games by opponent, the judged mode's share, the exploiters' score |
