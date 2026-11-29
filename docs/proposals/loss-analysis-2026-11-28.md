# Loss analysis: head to head between the strongest policies (2026-11-28, evening)

The [weakness analysis](weakness-analysis-2026-11-28.md) of the same day looked at games against the insane AI. The rating climbs by beating near-equal peers, so this note looks at what decides the games between the strongest checkpoints, then at undead, then at `fgself-272`'s hero rules. Read-only: rows, traces and command logs of finished bursts and of the runs' remote evaluations.

**Data.**
- **6,090 head-to-head games** (5,531 decided, 559 tied) from 13 bursts: 260, 260b, 261, 261b, 265, 267, 267b, 267c, 268, 268b, 269, 271, soup. Players: 269's EMA at 27M, 271's EMA and 17-27M SWA, 260's SWAs (17-27, 27-36, 44-54), 261's (17-27, 44-54), 267's EMAs at 27/54/81M and SWAs, 268's EMAs and SWAs, the soup, 252's, 236's, 259's and 265's averages. All within ~±60 rating points. Left out: the weaker currents of bursts 264 and 270 (-74 and -107) and 263's games.
- **204 per-step traces** of those games (37 tied), 50 of them decided mirrors; **91 command logs** of non-mirror games with undead, decoded for build and upgrade orders.
- **Hero-death records** (`hero_deaths`, logged since 7c7b6f1) of 513 head-to-head games (bursts 269 and 271; the row's own side only).
- **3,579 games against the untaxed insane AI** in the same bursts, and the no-target AI games of `fgself-269`/`271`/`272`'s training.
- **Question 3**: `fgself-272`'s remote evaluation rows (276 against 269's EMA, 285 against the soup, 148 against the AI) and `fgself-271`'s against the same opponents (289, 291, 134). burst-272 had not started when this was written.

The rows hold end-of-game totals (trained, built, research levels, gathered, kills, creeps); the traces hold material (cost times hit points, units and buildings), resources, food, heroes and research each step, no positions and no unit counts. Scripts and outputs: the session's scratchpad `loss2/` folder (not kept).

## Summary

**One finding first: the head-to-head rating sits on a race-strategy table.** All plateau policies play each race the same way, and the races' strategies do not match up evenly: the undead fortress (ghouls behind 6-8 nerubian towers, tier 2-3) beats the three tier-1 one-unit armies, and no race ever builds anything that breaks towers. Against a near-equal peer, a policy's human scores 0.057 against undead, its orc 0.249, its night elf 0.279, in every one of the 13 bursts. The same fortress makes 96% of the ties.

| # | loss cause | key numbers | room in the h2h score (Elo) | confidence |
|---|---|---|---|---|
| 1 | **Nothing breaks the undead fortress** | human / orc / night elf vs undead 0.057 / 0.249 / 0.279 (714 / 837 / 709 games); undead ends with 4+ nerubian towers in 94% of those games, and the attacker scores 0.02 / 0.21 / 0.27 against 4+ (0.64 / 0.89 / 0.49 against 3 or fewer, n=41-54, short games); siege units: human 0 of 2,981 games, orc 0.8%, night elf 0.2%; attackers at tier 2 in 12-42% of games | 0.057 if the three cells reached 0.5 (~+40) | high on the gap (stable in all 13 bursts), medium on the cause |
| 2 | **Ties: the same fortress** | 9.2% of games; 535 of 559 have undead on a side (orc vs undead 27%, undead mirror 36%, night elf vs undead 22%); both sides with 3+ towers in 69% | ~0.028 if the undead side won its ties (~+19) | high on the count; the tie line rests (below) |
| 3 | **Human is the weakest race outside that cell** | non-mirror 0.291 (orc 0.401, night elf 0.501, undead 0.802); vs orc 0.353, vs night elf 0.460; 99% footmen, tier 2 in 17%, lumber 39 a minute (night elf 104) | 0.022 for the three non-undead cells below 0.5 (~+15) | medium: burst-271's gold-mine mask flipped human vs orc to 0.75 |
| 4 | **The first fights decide, the rest is a snowball** | the lead is taken for good at a median 7.2 min (mirrors 8.3), the game ends at 18.6 (19.7); the side ahead at 10 min wins 77% (mirrors 76%); in mirrors the winner has more research (60/50/44/51% of games vs 11/21/15/22% the loser) and creeps more | not separable from "who plays better" | medium-low (associations) |
| 5 | **Undead against the AI: air** (not h2h) | undead 0.878 vs the AI in the bursts, 0.83-0.85 in training (other races 0.91-0.96); in 15+ min games 4+ AI air units: 0.016 won (n=94) vs 0.929 without (n=141); army 94-100% ghouls, which can not hit air | vs the AI only | medium: air also marks the AI's development (every race ~0 against it) |
| 6 | **Hero deaths are mostly a symptom head to head** | the loser's hero dies first in 82% of games, but 77% of those first deaths come after the lead was lost (median 4.9 min after); the hero rules of 272 cut portal-held deaths (88% -> 40% of loss deaths) and not the deaths (1.89 -> 1.80 a lost game) | small | medium |

"Room" assumes the 16 race pairs are equally likely (they are: 700-840 games each) and the opponent's play unchanged; near 0.5, 0.01 of score is ~7 rating points.

## 1. Head to head between near-equal policies

### The matchup table

Score of the row's race against the column's (ties half), all 6,090 games pooled over both seats:

| | human | orc | undead | night elf | non-mirror |
|---|---|---|---|---|---|
| human | (0 ties in 406) | 0.353 | **0.057** | 0.460 | 0.291 |
| orc | 0.647 | (3 ties) | **0.249** (229 ties) | 0.333 | 0.401 |
| undead | 0.943 | 0.751 | (151 ties in 419) | 0.721 | **0.802** |
| night elf | 0.540 | 0.667 | **0.279** (154 ties) | (12 ties) | 0.501 |

By burst, human vs undead was 0.01-0.13 in all 13, orc vs undead 0.12-0.32, night elf vs undead 0.16-0.37. Human vs orc 0.23-0.43 in 12 bursts and **0.75 in burst-271** (64 games; see Confounds: that burst ran the gold-mine mask on both sides).

### What each race does against a peer

| race (h2h) | tier 2+ | tier 3 | 2+ heroes | army | towers a game | siege units | lumber / min | research levels |
|---|---|---|---|---|---|---|---|---|
| human | 17% | 1% | 1% | 99% footmen | 0.03 | 0 of 2,981 games | 39 | 0.76 |
| orc | 26% | 2% | 1% | 70% headhunters, 29% grunts | 4.4 burrows | 0.8% of games | 63 | 1.51 |
| undead | **85%** | **67%** | 38% | 94% ghouls (meat wagons 1.1, shades 0.7, frost wyrms 0.6 a game) | **6.4 nerubian** | 16% (meat wagons) | 85 | 1.97 |
| night elf | 65% | 22% | 3% | 99.7% archers | 0 | 0.2% (glaive throwers) | 104 | 0.87 |

Undead is the only race whose tier-1 army plus cheap towers (a ziggurat's upgrade, no requirement) holds while it techs. The others stay on one tier-1 unit.

### Against the fortress

By game length (the attacker's score; the undead's nerubian towers at the end):

| attacker vs undead | 0-15 min | 15-20 | 20-30 | 30-40 |
|---|---|---|---|---|
| human | 0.12 (246) | 0.01 (264) | 0.03 (184) | 0.18 (20) |
| orc | **0.72** (81) | 0.21 (96) | 0.04 (342) | 0.36 (318) |
| night elf | 0.30 (56) | 0.38 (99) | 0.15 (297) | 0.39 (257) |
| undead's nerubian towers | 3-5 | 5-7 | 6-8 | 6-8 |

- The orc wins only by an early rush (0.72 in games under 15 minutes, the undead at 3.2 towers); once the fortress stands, the game is lost or tied. Over all lengths the undead ended with 4+ nerubian towers in 94% of these games; against those the attacker scored 0.02 (human, 670 games), 0.21 (orc, 783), 0.27 (night elf, 668), against 3 or fewer 0.64, 0.89, 0.49 (44, 54, 41 games, a median 11-12 minutes long: the rush got there first). In games of 15-25 minutes: 0.01, 0.08, 0.25 against 4+ (n=268-401).
- **The fortress stands by minute ~7**: in the command logs the undead orders its hall's upgrade at a median 5.2-7.3 min and its fourth nerubian tower at 6.3-7.2 min (in the half of the logs that show four; the decode is approximate). The attacker orders a tier-2 hall in 20% (human), 12% (orc), 42% (night elf) of those 91 games, and **not one siege unit**. Mortar teams need a keep and a workshop, demolishers a stronghold and a war mill; night elf glaive throwers are tier 1 (an ancient of war and a hunter's hall) and are still never trained.
- **Teching helps inside the matchup and length** (associations): orc vs undead in 25-40 min games 0.36 at tier 2+ (135) vs 0.23 at tier 1 (308); night elf vs undead in 15-25 min 0.34 (219) vs 0.00 (57); human vs undead in 25-40 min 0.11 (31) vs 0.00 (32).
- **How the attacker loses**: in human losses to undead (673) the human kills 17 units a game and the undead 68; undead at tier 2.4 with 6.8 towers and 1.8 research levels, the human at 1.2 and 0.8. The human's heroes die more than 3,000 from their own hall in 42% of those deaths (night elf vs undead 43%; human vs orc 17%, vs night elf 16%), killed by ghouls (30 of 60) and liches (18): it attacks into the fortress and loses there. Against the other races the loser's hero mostly dies at home (71-98% near its hall; the night elf mirror 46%).

### The ties

559 ties (9.2%), all at 40 minutes. 535 have undead on a side; in 69% both sides have 3+ towers (`left`: e.g. orc 4-5 burrows and undead 5 nerubian towers, 2-14 army units each, neither side seeing the other's buildings). Same root as above: nobody breaks a tower base. The tie line rests: tie value -0.5 and tie break 0.1 are already in the recipe (`fgself-272` run.json), the hunt lesson and `--hunt-press` (255) did not help, and the log's 2026-11-24 reading (most ties are not hidden bases) stands.

### Between near-equal policies, the first fights decide

Traces of 167 decided games (50 mirrors, where race can not explain it):

- **When**: the loser last had as much material as the winner at a median **7.2 min** (quartiles 3.1, 7.2, 12.0; mirrors 8.3), the game ended at 18.6 (mirrors 19.7). The side ahead won 60% from minute 5, 66% from 7, **77% from 10**, 84% from 12 (mirrors 64 / 68 / 76% at 5 / 7 / 10). The biggest 60-second material loss of the loser comes 1 minute before the end (median 1,467 material, the winner losing nothing in that window): the base falling, not the decisive fight.
- **Heroes**: the loser's hero dies first in 137 of 167 games, 1.87 deaths a game against 0.34, dead 25% of its time against 2%. But 128 of those first deaths come after the lead was lost (median +4.9 min), 24 more than 30 s before it. The winner's hero is ahead by kills: level sum 3.0 vs 2.1 at 10 min (mirrors 2.9 vs 2.3; at 8 min in mirrors 2.1 vs 2.0, level).
- **Not a separator**: supply-blocked time (winner 10.5%, loser 8.7%), the bank (480 vs 421), the first hero (153 vs 150 s), the first research done (the winner first in 26 of 45 mirrors).
- **Mirror rows** (1,437 decided games; share of games with winner > loser / winner < loser): research 60/11% (human), 50/21% (orc), 44/15% (night elf), 51/22% (undead); creeps 21/4%, 18/5%, **57/10%**, 45/12%; a second hero (undead only) 37/10%. Losers train more workers (orc mirror 9.3 vs 6.5 at 12-18 min), mostly replacing dead ones. All associations: the side winning the fights has the money and the safety to research and creep.

So between two peers with the same strategy the game turns on the fights of minutes 5-10; this note can not see why one side wins them (positions and unit counts are not in the traces). What a new policy can change against the same peers is the strategy table above.

## 2. Undead

**Head to head it is the strongest race** (0.802 non-mirror) because of the fortress, and the most tied (686 of the 1,118 race seats in ties).

**Against the AI it is the weakest**: 0.878 in the bursts (orc 0.936, night elf 0.948, human 0.884) and 0.83-0.85 in the no-target AI games of 269, 271 and 272's training (others 0.91-0.96); losses take 22.7 min (median 21.2). Against the night elf AI 0.759 (243 games), 57 of its 100 losses.

| undead vs the AI | won (754) | lost (100) |
|---|---|---|
| length | 11.6 min | 22.7 min |
| tier (own / AI) | 1.03 / 1.39 | 1.66 / 2.96 |
| research levels | 0.95 / 0.90 | 1.4 / 19.3 |
| heroes | 1.0 / 1.05 | 1.1 / 2.9 |
| creeps killed | 0.6 / 2.4 | 0.7 / 18.5 |
| lumber / min (AI at double income) | 27 / 264 | 42 / 393 |
| nerubian towers | 2.9 | 6.8 |
| army | ghouls in all | ghouls in all |

- **Air**: in games of 15+ minutes the AI had 4+ air units in 94% of undead losses and none of the wins. Undead's score with 4+ AI air 0.016 (n=94), without 0.929 (n=141). Ghouls can not attack air; its crypt fiends are 0.04 a game head to head. Every race is near 0 against 4+ AI air in long games (human 0/54, orc 0/47, night elf 0.054 of 46, though archers hit air), so the air also marks a game the AI out-developed (the weakness analysis' section 4, now on 241 games instead of 38).
- **Ghoul lumber**: 27-42 a minute against the AI (0.8 ghouls chopping in the captured states); head to head 85 a minute in longer games, enough for tier 3 in 67%.
- **Ties**: 11 of 865 against the AI (1.3%, the other races 0.1-0.5%), 8.7 nerubian towers each.
- **Hero deaths**: undead's are not special (1.53 a game in 271's training, the lowest after night elf).

## 3. `fgself-272`'s games against 269's EMA (the hero rules)

Remote evaluation rows during training, against the same opponents as 271's (271: gold-mine mask, no hero rules; both from 269's EMA):

| | 272 vs 269's EMA | 271 vs 269's EMA | 272 vs soup | 271 vs soup |
|---|---|---|---|---|
| games, score | 276, 0.446 | 289, 0.464 | 285, 0.565 | 291, 0.548 |
| lost games: length | 19.4 min | 17.7 | 18.2 | 20.4 |
| hero deaths a lost game | 1.80 | 1.89 | 1.77 | 1.81 |
| of those: a portal held | **40%** | 88% | 35% | 89% |
| of those: near own hall | 70% | 72% | 76% | 67% |
| escapes a lost / won game | 0.72 / 0.63 | 0 | 0.75 / 0.57 | 0 |
| hero deaths a won game | **0.35** | 0.50 | **0.18** | 0.39 |
| by own race: human | 0.27 (67) | 0.48 (71) | 0.51 (81) | 0.52 (63) |

- **The losses go as before**: as many deaths a lost game (-1 to -5%), as many at home, no consistent change in length. The portal is used now, and the hero dies later at home against the army that won (the log's 17:53 reading, here on the evaluation games).
- **What the rules change is the won games**: hero deaths there fall by 30-55%. That keeps levels in games already won; it does not turn a lost fight.
- Score level against both opponents (0.446 vs 0.464 and 0.565 vs 0.548, SE ~0.03 each). 272's human against 269's EMA is the low cell (0.27 vs 0.48), on small and differently mixed samples (human vs orc 0.31 of 13 against 0.67 of 24, vs night elf 0.25 of 16 against 0.57 of 28); against the soup its human is level (0.51 vs 0.52).
- **Both sides play by the rules in these games** (see Confounds): 269's EMA escapes too. So these numbers measure what 272's weights learned under the rules, not the rules.

## Confounds and limits

- **A burst's harness rules apply to both sides.** Both agents of a game are `play.BCAgent`s in one process (selfplay.py's game loop builds one per agent slot) and the masks are process-wide flags (`features.py`, `WARCRAFTSIM_ECON_MASK`). burst-271 ran `--econ-masks 1023` (the gold-mine mask) for every policy in it; the other bursts 511. In burst-271 the orc teched (tier 2+ in 74% of its seats against 17% in burst-269, research 4.4 vs 1.3, lumber 2,085 vs 1,230 a game), the human gathered 1,085 lumber against 578, and **human beat orc 0.75** (64 games; 0.24-0.43 elsewhere). So the table above mixes rule sets in one burst, and a rule's own effect never shows head to head: only what the weights learn under it, and its effect against the AI. Judge rule changes (272's hero rules, bit 512) by the AI games and by fixed-rule bursts.
- **The matchup table is a population's strategy table**, not WC3's race balance: every plateau policy shares the same per-race plans.
- Winner/loser splits are associations; outcome-driven counters (gold gathered, max food, kills, workers trained) are not causes. Within-matchup and within-length splits are given where they exist; the tower and tier splits have small cells on one side (n=4-9 for "3 or fewer towers").
- Traces are ~1 in 30 games (204), 5-24 per matchup; hero-death records cover two bursts and only the row's side; the command decode stops at an unknown op and may miss orders (4+ nerubian orders in ~50% of undead logs against 6.4 towers a game in the rows).
- burst-272 is not in this note.

## Recommended order (one change a run)

The prior weakness note's list (gold-mine mask, economy inputs, camps as map knowledge, cheap reward tests) still holds against the AI. For the rating, the matchup table points at one thing: **a plan that beats the undead fortress** (and, for undead itself, one that answers air). Past failures to respect: lessons (labels) have pulled the policy off every time; targets taught variety that did not carry over to no-target games (88-92, 169/170, 180, the capped army lesson 226); research or shaping rewards made it develop more and lose more (213, 264).

1. **Probe, no training (~1-2 h of games): does a fixed plan beat the fortress?** The best policy as human, orc and night elf against its own undead, ~60 games a cell, each with one fixed target, against the same cells without a target; and undead against the night elf AI with an anti-air plan. Plans: the heuristic family's tier-2 ones where they fit (`human-knights`, `orc-raiders`, `nightelf-huntresses`, `undead-fiends`, `undead-gargoyles`; `--z-src heuristic` draws them as targets), plus one siege plan a race, which none of the 14 has (human keep, blacksmith, workshop, mortar teams and riflemen; orc stronghold, war mill, demolishers and grunts; night elf glaive throwers, tier 1 from an ancient of war and a hunter's hall). Needs a small addition: one fixed plan per cell, and the three siege variants. *Avoids the past*: it needs no carry-over to no-target play and trains nothing; it tells whether siege works against 6-8 nerubian towers in this engine and whether the policy can play the plan at all. Success: a cell above its no-target score by 2 SE (from 0.06 / 0.25 / 0.28 the bar is low).

   **How to run it** (built 2026-11-29: `fullgame/probe.py`, `scripts/burst_prep.py --probe-plans`, `scripts/ops.py probe`; tests in `tests/unit/test_probe.py`). One correction to the above: `--z-src heuristic` draws the pool's strategies of *recorded* heuristic games, and no pool holds any, so the probe converts the heuristic plans itself (their heroes, their army's main units, their build orders' due times as the pace). Every plan is a target in the training pool's form (narrow: heroes, main army and what they need, each item at the time the tech tree and the build times give, after what it needs; no research, which the pool's targets never list, so upgrades stay the policy's choice):

   | plan | heroes | army (the mix) | items and when (game seconds) |
   |---|---|---|---|
   | `human-siege` | Archmage, Mountain King | 8 footmen, 4 riflemen, 8 mortar teams | altar 65, barracks 85, footmen 105, Archmage 120, blacksmith 225, riflemen 251, keep 350, Mountain King 405, workshop 445, mortar teams 477 |
   | `orc-siege` | Far Seer, Tauren Chieftain | 6 grunts, 6 headhunters, 5 demolishers | altar 65, barracks 85, grunts 115, Far Seer 120, war mill 225, headhunters 245, stronghold 360, Tauren Chieftain 415, demolishers 420 |
   | `nightelf-glaives` | Demon Hunter, Keeper of the Grove | 6 archers, 4 huntresses, 6 glaive throwers | altar 65, ancient of war 85, archers 105, Demon Hunter 120, hunter's hall 185, huntresses 215, glaive throwers 348, tree of ages 390, Keeper 445 |
   | `undead-antiair` (vs the night elf AI) | Death Knight, Lich | 6 ghouls, 8 crypt fiends, 5 gargoyles | altar 65, crypt 85, ghouls 103, Death Knight 120, graveyard 205, crypt fiends 235, halls of the dead 340, gargoyles 375, Lich 395 |
   | e.g. `human-knights` (heuristic) | Paladin, Mountain King | footmen, knights | ..., keep 380, castle 620, knights 660 |

   A cell is `RACE:PLAN[:OPPONENT]`: the opponent undead by default (the burst's own policy, never a target) or `ai-RACE` (the insane AI, untaxed). Every game of the burst is a cell's, the current policy's side the plan's race; of a launch's two games one plays the plan as that side's target and the other none (the cell's control, the same matchup and start). No head-to-head, AI or handicap games; replays kept (`eval_replay_every`) to watch the siege. With the learner and the box stopped, as for any burst:

   ```
   .venv/bin/python scripts/burst_prep.py burst-probe fgself-276 runs/fgself-276/averaged/ema-0000000026968815.pt \
       --probe-plans human:human-siege,human:human-knights,orc:orc-siege,orc:orc-raiders,nightelf:nightelf-glaives,nightelf:nightelf-huntresses,undead:undead-antiair:ai-nightelf
   setsid nohup .venv/bin/python -m warcraftsim.fullgame.evalworker --run burst-probe --games 64 --processes 16 \
       --host tora-burst --hours 1.0 > runs/burst-probe.log 2>&1 < /dev/null &
   .venv/bin/python scripts/ops.py probe burst-probe
   ```

   Seven cells at ~120 games each (60 with the plan, 60 controls) are ~840 games, ~0.6-0.9 h (the fortress games run 20-40 minutes; read `ops.py probe` for n). `--probe-vs CHECKPOINT` hands the undead to another policy (default: the same checkpoint on both sides). burst_prep refuses a plan with an item outside the run's pool's item slots (the policy would not see it) and makes nothing; the worker refuses a policy without strategy inputs. The rows (`probe_cell`, `probe_plan`, "" in a control, `probe_vs`; eval_key `probe <cell>`) are never rated. The read-out per cell: its score with the plan and in its control (± 1.96 SE, n), the difference in SEs (the bar: +2), the matchup's controls pooled over its cells, and what was built: the plan side's siege units (and the share of games with any), tier and heroes, the opponent's towers built (spirit and nerubian; the AI's own kinds) and tier, minutes and ties, and the share of the plan's items made by the game's end (did the policy play it at all).
2. **If a cell gains: a matchup-to-target table as an input in rated games.** At the game's start, (own race, enemy race) in a weak cell -> that plan as the side's target, in training and evaluation alike; every other cell unchanged (no target). Then one fork trains with it. *Avoids*: conditioning only, no labels, no forced builds beyond what the target builder already does; limited to cells at 0.06-0.28, where with-target play (70-75% vs the AI) has little to lose. Judge by those cells head to head, the AI games of the same races, and the rating.
3. **Inputs: the fortress, the air and the economy on the global token.** Enemy towers seen (count and hit points, at its base), enemy air units seen, own units able to hit air, and the weakness note's economy inputs (gold workers / 5 by mine, workers by job, gathered in the last 60 s). Zero-initialised columns, as F 28 -> 29. *Avoids*: changes what it sees, pulls on nothing; input changes have been kept (`--inputs 3`, obs-full 197). Alone it will not find a plan; it lets 2's plan, or the policy, react to the fortress and to air.
4. **Late starts at the fortress** (the start distribution: kept twice, 166 and 173): captured states of minutes 10-16 where a human, orc or night elf faces an undead with 4+ nerubian towers (self-play states, both sides the policy), as part of the late starts. *Avoids*: 230 (lost positions in general) was level; this aims at the cells with the room and is judged on them. Weaker than 2 if no plan is found, since exploration still has to discover siege from a dead-end position.

Not recommended now: a mask on attacks into tower clusters (it applies to both sides, would lengthen the fortress games into ties, and the ties already cost -0.4 in training); more tie reward or hunt rules (the tie line rests, and ties are the fortress again); variants of the hero rules (head to head the deaths are mostly after the decisive fight).
