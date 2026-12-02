# Rating levers: where the rating is lost, and what would win it back (2026-12-01)

The user asked: what would we need to improve to raise the rating, how much would each improvement be worth, and where
should exploration focus? The analysis has three parts:

* **A. Where the rated losses are.** The rated games of the base policy, 269's EMA, are split into cells, and each
  cell's losses are converted into rating points.
* **B. What predicts the winner.** A model fitted on ~35,000 mid-game snapshots (minute 9-15, both sides' full state,
  the eventual winner), set against people's states at the same minute on the same map.
* **C. Causal evidence.** `fgself-288`'s randomized exploration draws, as a check on B.

Scripts are in `scripts/levers/`. Run them from the repo root after copying the ratings cache:
`cp runs/.ratings-cache-v11.json runs/levers-cache.json`, then `table.py`, `cells.py`, `states.py`, `gaps.py`,
`draws.py`.

## The exchange rate

The rating is a Bradley-Terry fit. With the opponents' ratings held fixed, every loss turned into a win adds the same
amount, 173.7 / Σ p(1-p) Elo. For 269's EMA that sum runs over 6,587 rated games:

* **0.125 Elo per flipped game.**
* **About 8.2 Elo per point of overall score.**

Of its games, 77% are head to head against peers, 18% against the full-strength insane AI, and 5% against the AI with
the policy handicapped at -25% or -50%.

The bursts hold 2,601 of those games, and the cells below come from them. An improvement in a cell would flip the same
share of that cell's games in the rest of the pool, so the Elo figures below are for the whole pool.

## A. Where the rated losses are (269's EMA)

"Loss mass" counts losses plus half the ties. "Share" is the cell's part of all the loss mass; "Elo" is the gain if
every loss in the cell turned into a win.

| cell | games | score | loss mass | share | Elo if all fixed |
|---|---|---|---|---|---|
| peers, 15-25 min | 727 | 0.538 | 336 | 31% | +106 |
| peers, 10-15 min | 495 | 0.541 | 227 | 21% | +72 |
| peers, 25+ min (all 143 ties are here) | 422 | 0.520 | 203 | 19% | +64 |
| insane at -50%, all lengths | 175 | 0.046 | 167 | 15% | +53 |
| insane at -25%, all lengths | 167 | 0.467 | 89 | 8% | +28 |
| insane, 15+ min | 168 | 0.71 | 48 | 4% | +15 |
| insane, under 15 min | 393 | 0.99 | 3 | 0.3% | +1 |

Realistic partial fixes:

* **Ties into wins.** 143 ties hold 71.5 loss units: +22 Elo if all are won, +11 if half. The ties are the undead
  tower stand-offs at the time cap.
* **The four worst race cells head to head**, each halfway to an even score:

  | own race vs opponent | score |
  |---|---|
  | human vs undead | 0.054 |
  | orc vs night elf | 0.233 |
  | night elf vs undead | 0.279 |
  | orc vs undead | 0.320 |

  About 55 loss units, **+17 Elo**. Every one of these cells has an undead side or a night elf side the policy
  cannot beat.
* **Long games against insane**, all won: +15 Elo. Against insane past 25 minutes the score is 0.148; under 15 minutes
  it is 0.99.

**Reading.** The losses sit in long games: 15 minutes and more holds 68% of the loss mass against peers (49% of all of
it), and nearly all of it against insane. Short games are already won.

## B. What predicts the winner at minute 9-15

The model is a logistic regression of the eventual winner on the two sides' differences, with the matchup's races
included.

| data | snapshots | cross-validated AUC |
|---|---|---|
| agent against agent | 7,938 | 0.923 |
| learner against the AI | 16,728 | 0.966 |

**With the army in the model, agent against agent.** Elo-equivalent per unit of difference:

| feature | Elo per unit |
|---|---|
| army value (resources × hit points, per 1,000) | +326 |
| hall (expansion) | +118 |
| hero level (sum over heroes) | +84 |
| tier | +64 |
| hero | +53 |
| item on a hero | +42 |
| research level | +30 |
| unspent bank (per 1,000) | -25 |
| tower | +15 |
| worker | +10 |
| undead (race term) | +255 |

The army term dominates, and it is mostly the result of earlier fights.

**Decisions only, without the army terms.** These are the levers a policy chooses; "ours" and "people" are the minute-12
means.

| feature | Elo per unit | ±se | ours | people | gap × Elo |
|---|---|---|---|---|---|
| hero levels | +185 | 5.5 | 3.0 | 5.9 | (+529) |
| items on heroes | +39 | 8 | 1.0 | 5.9 | (+188) |
| halls | +112 | 16 | 1.08 | 1.33 | +27 |
| research levels | +40 | 3 | 1.6 | 2.3 | +27 |
| workers | +5.5 | 1 | 11.5 | 13.0 | +8 |
| tier | +3.5 | 8 | 1.89 | 2.47 | +2 |
| heroes, levels held | -101 | 10 | 1.43 | 2.18 | -76 |

Our heroes at minute 12 have half the levels people's have, in every race: about 3 against 5.3-6.5. They carry one
item against six.

**Caveats.**

* Snapshot coefficients are associations. Hero levels are the most confounded: our policy rarely creeps (about 1 camp a
  game), so its XP comes from winning fights.
* The gap × Elo figures in brackets extrapolate far beyond the data and are not estimates.
* The "with the army" coefficients are less confounded: hero levels +84 and items +42 there.
* Tier carries nothing once hero levels and research are in the model.
* An extra hero at the same total level is a cost: levels spread over more heroes are worth less.

## C. Causal check: fgself-288's randomized draws

In 288 each eligible game drew a logit bias per order group. That makes it a randomized experiment: 3,164 decisive
training games against a mix of opponents. The win model is fitted on all 7 draws at once.

| group | Elo per +1 logit | ±se | behaviour per +1 logit |
|---|---|---|---|
| tech buildings | +16.5 | 9.0 | +0.20 research, -0.17 workers |
| research | +13.1 | 8.7 | +0.66 research |
| expansion | +8.9 | 8.7 | +0.21 workers (expansions barely move) |
| shop | +8.2 | 9.1 | |
| tier | +0.3 | 8.5 | none (bug finder 17: the tier-up is open only when it can be paid for) |
| siege/air | -2.2 | 9.0 | |
| hero | -5.2 | 9.1 | |

Research works out to **+20 ±13 Elo per extra research a game**. The snapshot regression gave +30 to +40. Both point the
same way, and the randomized estimate is about half the regression's.

## Ranked levers for exploration

| lever | Elo if we closed a realistic share of the gap | confidence | what was tried |
|---|---|---|---|
| **Hero development**: levels and items by minute 12 (creep safely, keep the hero alive, buy and use items) | +40-80 if levels rose by 1 (a quarter of the with-army +84 to the full figure), items +20-40 | low-medium (confounded) | creep lessons 245-248 and 257 collapsed or faded, because the lessons pulled the army; shop items 179 kept, 183's forced 3 items -22 vs insane |
| **Long-game play** (15 min and more): 68% of the peer loss mass | +36 for +0.1 score in long peer games | high on where the losses are, nothing yet on how | late starts 166 kept; people's states 167 level; out-developed (loss analysis 11-28) |
| **Research and tech** | +20-40 for +1 research a game | medium (randomized + regression) | 213 research value: -11; 288's research draws: +13 per logit |
| **Ties into wins** (undead tower stand-offs) | +11-22 | high on size | hunt lesson and hunt press (255) did not cure it; fortress drills 287 level |
| **The worst race cells** (human/night elf/orc against undead, orc against night elf) | +17 halfway | high on size | drills 287 aimed at undead: level |
| A second hall by minute 12 | +27 by regression; randomized +9 per draw (expansions barely moved) | low | second-base lessons 254 and 256 lost (the bank starved the army) |
| Tier timing, siege/air, more heroes | ~0 or negative | medium | 288's draws, 262's net-worth shaping |

**Where to focus.**

1. **Hero development is the largest gap with a large coefficient.** Half of people's levels and a sixth of their
   items at minute 12. The past failures were how the lessons pulled the army, not the lever itself. The next test
   should be causal before any training: steer the hero's creeping and item buys at inference time in a paired burst,
   as the drill probe did for siege. That measures what the lever is worth without the training confound.
2. **Research is the one lever with randomized support.** It is cheap to test with a fixed research bias at evaluation
   time: a paired burst, with no training.
3. **Long games are where the rating is lost.** Any lever should be judged by its long-game score, not the pooled one.
4. **Stop exploring** tier timing, siege/air, more heroes and raw network size.

## Hyperparameters (the user's question, same day)

**Tested already, with the outcome:**

| parameter | values tried | outcome |
|---|---|---|
| gamma | 0.999 → 0.9997 (`fgself-62`) | gain; kept |
| learning rate | 6e-5 (42), 2e-5 (234) | both worse than 3e-5 |
| batch | 16,384 (44) | level |
| minibatch | 512 (189) | weaker, slower; 1,024 runs out of memory |
| epochs | 1 (106) | level, faster; kept |
| ref-kl | 0.05 (77) gain; 0.025 (142), 0.01 (176) kept; 0 (171) | 0 was worse |
| shaping | 0.25 (263), 1.0 (264) | -99 and -74: 0.5 is a narrow peak |
| float penalty | 0.2 (43), 0 (71) | level, worse |
| value head | HL-Gauss (270) | -107 |

**Never tested:**

* **GAE λ: the strongest candidate.**
  * It has been 0.95, the default, since the start.
  * At 2 decisions per game second, γλ ≈ 0.95 means an action's advantage rests on the actual rewards for only ~20
    steps, about 10 game seconds. After that it rests on the value's estimate.
  * Everything that pays off minutes later depends on the value seeing that worth: a creep camp's XP, a research, a
    second hall. Those are the levers above, and they sit in the long games where the rating is lost.
  * UPGO (1.0) bootstraps further only on steps that beat the value.
  * Test: `--lam 0.98` (~50 steps, 25 s) as a fork from 269's EMA, judged on the long-game score as well as the
    pooled rating.
  * Risk: more variance in a gradient that is already noisy (noise scale ~31,000 steps against 8,192 a batch).
* **gamma 0.9999.**
  * Today a win at minute 30 is worth 0.41 of itself to a decision at minute 5; it would be 0.74.
  * It aims at long games too, and the value's variance grows with it.
  * Second in line, after λ.
* **The entropy bonus** (0 since the early runs). The policy is narrow, but the action space is per unit and huge: an
  entropy bonus dominated the loss in the early PufferLib runs. Low priority; game-long exploration (288) covered the
  same need and was level.
* **Population-based training** of shaping and ref-kl (the robotics note's idea 6): both are narrow peaks. It costs half
  the data per member.

Each fork and burst resolves about ±20 Elo, so a hyperparameter has to be worth more than that to show. Only λ, and
perhaps γ, have a mechanism that points at where the losses are.

## Deeper breakdowns (the same evening, the user's request)

These use every burst game since burst-260: 29 policies and about 20,000 games.

* **`bygames.py`** turns them into one row per rated side.
* **`race_ratings.py`** fits Bradley-Terry with each policy split by the race it played (policy|race against
  opponent|race or the AI rung).
* **`residuals.py`** scores each game against the expectation from that fit, so any attribute's groups get an
  Elo-equivalent: 173.7 × the group's residual over its Σ p(1-p).

### 1. Policies trade races against each other: race experts are worth about +39

**How much policies differ by race.** Each policy's rating as a race, minus its own mean over the four races, varies
from policy to policy. Measured as a true SD, after removing noise of about 27-31:

| race | true SD |
|---|---|
| orc | 61 |
| undead | 58 |
| human | 50 |
| night elf | 26 |

The pooled ratings of the top 10 sit within 17 of each other, so the pooled rating hides trade-offs of ±50-60 a race.

**The best policy per race, shrunk:**

| race | best policy | its rating | 269's EMA |
|---|---|---|---|
| human | 269's EMA, about the best | | 1,880 |
| orc | 252's 17-27M average | | 1,812 |
| undead | 288's EMA | 2,142 | 2,064 |
| night elf | 261's 17-27M average | | 1,913 |

**A mixture picking each race's best**, weighted by race as 269's games are:

* +45 Elo in sample.
* **+39 held out** (`race_experts_cv.py`: choose on a random half of the games, score on the other half; 8 splits, SD
  25).

| race | held-out gain | stability across splits |
|---|---|---|
| undead | +78 | 7 of 8 splits |
| night elf | +45 | |
| orc | +30 | noisy |
| human | +4 | |

**What it means.** This is the race interference the robotics note's idea 5 asked about. It is measured here without a
gradient probe. The two ways to use it:

* **A race router:** the agent loads the race's best network at the game's start. Bursts and games need a composite
  policy for it.
* **Distillation into one network:** a KL to each race's expert on that race's steps.

### 2. The first hero is a large, almost randomized lever: about +37

The policy samples its first hero in the game's first minute, before anything has happened. The residuals by the only
hero trained (single-hero games are 97-99% of human, orc and night elf games) are consistent:

* within each matchup;
* in 269's lineage and in the policies before it.

| race | hero | Elo-equivalent | ±se |
|---|---|---|---|
| orc | Far Seer (74% of picks) | +101 | 7 |
| orc | Tauren Chieftain | -189 | 15 |
| orc | Blademaster | -240 | 17 |
| human | Archmage (70%) | +60 | 7 |
| human | Paladin | -72 | 15 |
| human | Mountain King | -87 | 15 |
| night elf | Priestess of the Moon | +56 | 10 |
| night elf | Demon Hunter | +19 | 11 |
| night elf | Keeper of the Grove | -70 | 10 |

**The worst cell:** orc against night elf scores 0.51 with the Far Seer, 0.10 with the Tauren Chieftain and 0.15 with
the Blademaster.

**Undead.** Undead single-hero games all sit low (-65 to -93), and 2-3 heroes do better (+26 and +93). But the hero
count is confounded with length.

**What the best hero per matchup would be worth**, each hero's residual shrunk toward 0:

| race | gain |
|---|---|
| orc | +52 |
| night elf | +48 |
| human | +28 |
| undead | +20 |
| **pooled** | **+37** |

**How the two levers overlap.** Partly, on orc: a policy's Far Seer share correlates +0.60 with its orc rating (+566
Elo per 1.0 of share). For human the link is weak (+0.24); for night elf there is none (-0.16).

`--first-hero-weights` (236: Far Seer and Archmage 4×) changed only the teacher's draws. The policy itself still picks a
losing hero in 26-30% of orc and human games.

### 3. How the games are lost (269's lineage, 8,810 burst games)

**Against peers.**

* **Losses under 15 minutes** come from being out-mined, by 10% or more of gold mined: 84-93% of them.
* **15-25 minutes:** 55% out-mined, 41% at level gold.
* **25+ minutes:** 448 of 1,260 games are ties (36%), and the losses there are mostly at level gold (66%).

Long games at their end, medians, ours | the opponent's:

| | unit kinds | research | expansions | creeps |
|---|---|---|---|---|
| long wins | 2 \| 1 | 2 \| 1 | 0 | 0 |
| long losses | 1 \| 2 | 1 \| 2 | 0 | 0 |

The winner of a long game is the side that teched one step further.

**Against insane (full).** Scored by the AI's race and the game's length:

| AI's race | under 15 min | 15-25 min | 25+ min |
|---|---|---|---|
| human | 0.97-0.99 | 0.81 | 0.05 |
| orc | 1.00 | 0.95 | 0.37 |
| undead | 0.99-1.00 | 0.56 | 0.17 |
| night elf | 0.98 | 0.66 | **0.00 of 46** |

Every loss to insane is out-mined. A long loss, at its end, ours | the AI's:

| gold mined | heroes | research levels | unit kinds | creeps | expansions |
|---|---|---|---|---|---|
| 11.9k \| 22.7k | 1 \| 3 | 2 \| 20 | 1 \| 9 | 0 \| 17 | 0 \| 1 |

The policy wins by minute 15 or not at all. Its late game is the early game prolonged: one hero, one unit kind, no
creeping, no expansion.

### What this changes in the plan

1. **The hero-pick rule** is the cheapest large lever. A mask at the altar allows only the matchup's best first hero,
   as a rule like the econ masks.
   * **First test, no training:** a paired burst of 269's EMA with and without the rule. Expected about +37; the
     probe resolves about ±20.
   * Then train with it, so the play after the pick adapts.
2. **A race router**, expected about +39 held out, with some overlap with 1 on orc.
   * **Test:** a composite policy in a burst (human 269's EMA, orc 252's 17-27M average, undead 288's EMA, night elf
     261's 17-27M average).
   * **If it holds:** distill it into one network, or train race-routed feed-forward experts (robotics idea 5).
3. **Judge every lever on the long games too.** The long game against insane night elf and human is lost outright.
   Hero development, research and λ (above) aim there.


## The probes' outcome (burst-levers, 2026-12-02, 2,341 games)

* **The hero rule (P1) holds.**
  * Head to head against plain 269's EMA: 0.553 ±0.046.
  * Pooled: +27. Against insane: 0.924, against 0.874.
  * By race: human +38, night elf +102, orc +72, undead -80. That matches the predicted +37 for the three races whose
    residuals were strong.
  * The undead table came from the weakest evidence and cost -80, so the rule now leaves undead free
    (`best-2026-12-02`).
* **The race router (P2) does not hold**: -17 pooled, head to head 0.489. The held-out +39 picked the best of 29
  policies on noisy race cells: the out-of-sample split still selected on noise shared across the halves (the same
  burst games' opponents and windows). Only the undead expert (288's EMA) carried over: undead 2,102 against 2,053.

**Lessons for the analysis tools.**

* A residual that is close to randomized (the first hero is drawn before anything happens) predicted its probe well.
* A max over policies, even cross-validated, did not.
