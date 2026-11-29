# Creeping analysis (2026-11-29)

The user: "creeping is also still bad right? Can we do something similar there?" Yes: the policy kills 0.7-0.9 creeps a game and its hero fights the decisive minutes at level 1-2, where people and the insane AI are at level 2.4-2.6 by minute 6 from the two small camps by their main. This note puts numbers on how it creeps, how people and the AI creep on Echo Isles, where it matters for the rating, and proposes changes of the kinds that have been kept (inputs, agent rules, the start distribution), each against the creep line's failures. Read-only: no game, no training.

**Data.**
- **Rows**: 39,164 episode rows of `fgself-269`, `273` and `274`'s training (`episodes.jsonl`) and remote evaluations (`episodes-remote.jsonl`), and of bursts 269-273. Used: `prod.creeps` / `opp_prod.creeps` (creep units killed, game totals), `hero_camp_masked` (bit 2048), `hero_deaths` (killer type, creeps near, distances), outcome, length, scenario, target. "No target, no scenario, untaxed" throughout unless said.
- **Traces**: 403 per-step traces (`replays/*.trace.json`) of those runs and of bursts 260-273 and burst-soup: each step's heroes (type, level, alive, items) per side, no positions. Used: 90 evaluation games against the untaxed insane AI (81 won, 9 lost) and 233 head-to-head games between plateau policies (190 decided).
- **Command logs** (`*.commands.json`) of the same evaluation games (278 agent sides): the agents' point orders with their coordinates; hero handles from their learn-skill commands.
- **Captured states** (`late-states.jsonl` of 269/273/274, 4,198 states at minutes 8-16, joined to their rows by time and minute): every creep alive, each side's units and heroes. 376 without a target or scenario against the real insane AI, 281 against agents.
- **People**: the 95 Echo Isles 1v1s of 1.29 played back in the game (`runs/fullgame/demos-human-129`, 190 player-games, every unit every 0.5 s). The playback has no killer ids: a creep's death is given to the side with a unit nearest it (within 1,500).
- **The insane AI unpressed**: 250 of the 1,500 built-in AI games on Echo Isles (`runs/fullgame/demos-echo-1`, insane and normal AIs; 241 insane player-games), killer ids recorded.
- The map's 70 creeps (16 camps) from those games' first step. Camp names relative to a player's own start (the map is mirrored about x ≈ -256; the turtle camps are not, matched within 1,200):

| name | place (east start's) | creeps | from own start |
|---|---|---|---|
| G | gnolls south of the main | 2 poachers, brute (880 hp) | 2,200 |
| T | trolls north-west of the main | 2 trappers, ogre warrior (1,200 hp) | 2,300 |
| K | kobolds at the mercenary camp | 6 incl. renegade wizard (2,030 hp) | 3,900 |
| M7 | murlocs toward the middle | 7 (2,120 hp) | 4,100 |
| MIDn | middle north, on the path between the bases | 2 trappers, 2 ogre warriors, ogre magi (2,200 hp) | 4,900 (both) |
| N | the natural's guard | 2 trappers, ogre magi (1,400 hp) | 5,900 |
| M4, TT | south murlocs; sea turtle camp | 4; 5 (1,240; 2,650 hp) | 7,000; 7,700 |
| MIDs | the goblin merchant's guard | 2 berserkers, ogre mauler (1,750 hp) | 7,800 (both) |
| eG, eT, ... | the same on the enemy's side | | |

Scripts and outputs: the session's scratchpad `creeps/` folder (not kept).

## Summary

| | the policy | people (95 games) | insane AI, unpressed |
|---|---|---|---|
| creeps killed a game | 0.71 vs insane (any in 27%), 0.88 head to head (29%) | 20.7 (median game 13.8 min) | 28.7 (22.9 min) |
| creeps a minute | 0.050 / 0.044 | 1.13-1.51 by race | 1.17-1.28 |
| creeps by minute 6 / 10 | ~0 (own camps touched in 1% of states at 8-11 min) | 7.6 / 17.4 (3.7 camps) | 10.7 / 22.1 (4.9 camps) |
| first camp | none; MIDn on the way to the enemy | T at 2.3 min (52%), K 2.5 (19%) | G at 3.0 (all), T 3.7, N 4.9 |
| hero level sum at 4 / 6 / 8 / 10 min | head to head 1.0 / 1.2-1.45 / 1.7-2.2 / 2.1-3.0 (loser-winner) | 1.6 / 2.6 / 3.6 / 4.8 | 1.5 / 2.4 / 3.4 / 4.4 |
| heroes at 10 min | 1.0-1.1 | 2.0 | 1.7 |
| creep drops held at 10 min | 0.00-0.05 | 1.75 | 2.59 |
| army along at a camp | (rarely goes) | median 5 units (quartiles 3-6) before minute 8 | 6 (4-7) |

**Findings, numbers first.**
1. **It does not creep; it is not that it creeps badly.** In captured states at minutes 8-11 against the AI, the policy's own seven camps are untouched in 98-99% of states, while in 67% its hero's group (the hero and its army within 1,200) is twice as strong (teacher's Lanchester measure) as at least one intact camp (4.5 such camps on average). Its hero attack-moves into any camp 0.4 times a game against the AI (27% of games, 16% before minute 10) and 3.7 times head to head (83% of games), there MIDn first in 68% of games (median minute 6.5), the camp on the road between the bases: the army passing through, not creeping.
2. **It can not see a camp.** The recipe runs `--inputs 2` (no memory of creeps) and no camp is in a player's sight in the first minute (0 of 60 checked player-games at 0, 30 and 60 s): G and T stand 2,200-2,300 from the start, the base sees ~1,000. A camp enters its view only when a unit walks by.
3. **The level gap before the decisive fights.** Head to head both policies' heroes are level 1.0 at minute 4 and 1.2-1.45 at minute 6 (by race: undead 1.20, orc 1.33, night elf 1.37, human 1.40). People are at level sum 2.55 at minute 6, the unpressed AI 2.37, from G and T (90 + 145 experience at hero level 1: level 2 needs 200). The lead between near-equal policies is taken for good at a median 7.2 minutes (loss analysis). The side ahead in hero levels wins 74% at minute 6 (77 games with a gap), 73% at 8 (115), 85% at 10 (136): an association, the gap mostly from kills.
4. **The window exists.** Its hero is out at 2.4 min (quartiles 2.3-2.5) and its army's first attack-move across the map is at 4.2 min (3.1-5.9). People clear T at 2.3-2.7, the AI G at 3.0 and T at 3.7, all within 2,300 of home.
5. **Against the AI creeping matters only in the long games.** The rush denies the AI its creeping: in won games the AI's level sum is 1.7 at minute 8 and 2.0 at 10 (its unpressed 3.4 and 4.4), the policy's 3.5 and 4.3 from kills. In the 9 traced losses the AI is at 4.3 (2 heroes, 0.7 drops) at 10 and 11.1 (2.9 heroes, 2.6 drops) at 20 against the policy's 2.2 and 3.5.
6. **The camp mask (bit 2048) blocks almost only in target games**: 14.8 masked hero attacks a game with a target (the target game's camp lesson; human 18.6, orc 18.8, undead 5.4, night elf 24.7), 0.3 a game without one against the AI and 1.1 head to head. The policy without a target hardly tries.
7. **Hero deaths to creeps are mostly the goblin merchant's guard.** Of 492 hero deaths with a creep as the killer (no target), 412 are to forest troll berserkers and ogre maulers: the MIDs camp beside the goblin merchant, the hero alone (no own unit near in ~94%), ~7,800-8,000 from its hall and its army in the records read: shopping trips. The camp mask blocks attacks only; a move or a buy at the merchant still walks in. With the mask, deaths to creeps fell from 0.07-0.14 to 0.04-0.05 a game against the AI and from 0.15-0.18 to 0.06-0.12 head to head.

## 1. How the policy creeps now

**Creeps a game** (creep units killed; untaxed insane AI, no target, no scenario):

| | n | won | min | creeps a game | any | 3+ | a minute | AI's creeps a game | masked a game |
|---|---|---|---|---|---|---|---|---|---|
| training 269 | 703 | 0.89 | 13.5 | 0.79 | 29% | 18% | 0.059 | 3.58 | (no rule) |
| training 273 | 818 | 0.88 | 14.2 | 0.73 | 28% | 16% | 0.052 | 3.88 | 0.36 |
| training 274 | 552 | 0.86 | 14.2 | 0.76 | 30% | 18% | 0.054 | 4.11 | 0.34 |
| evaluation (bursts 269-273, remote) | 1,538 | 0.88 | 14.0 | 0.71 | 27% | 16% | 0.050 | 3.77 | 0.3 |
| evaluation head to head | 3,955 | 0.47 | 19.9 | 0.88 | 29% | 16% | 0.044 | | 1.1 |
| evaluation at the handicap rungs | 697 | 0.23 | 17.1 | 0.40 | 19% | 5% | 0.024 | **13.13** | 0.7 |

By race (evaluation against the AI): human 0.55, orc 0.67, undead 0.73, night elf 0.94; head to head 0.37, 0.42, **1.67**, 1.13 (undead's long games). With a target (training): 2.02 a game, 51% any, the AI 8.79. Base2 starts (two halls, no target): 1.96; late starts 1.17; the natural scenario 0.82.

**Which camps.** Captured states, no target or scenario, the share of states with a camp touched (any creep gone) by the policy's side:

| | own G, T, K, M7, N, M4, TT | MIDn | the opponent's own camps cleared |
|---|---|---|---|
| vs the AI, minutes 8-11 (202) | 0.00-0.01 each | 0.07 | 0.83 a state (the AI's) |
| vs the AI, minutes 8-16 (376) | 0.00-0.01 each | 0.15 | 1.07 |
| vs agents, minutes 8-16 (281) | N 0.28, T 0.04, others 0 | 0.06 | 0.28 |

Head to head its natural's camp is gone in 28% of states (an agent's own creeping, or the enemy's passing army), against the AI in 1%. With a target, against the AI: N 0.03, MIDn 0.18.

**With what group.** At minutes 8-11 against the AI its army is 13.4 units, 6.7 of them within 1,200 of its hero (human 4.9, orc 4.6, undead 8.7, night elf 7.6); the hero group beats at least one intact camp by 2x in 67% of states (human 0.55, orc 0.67, undead 0.77, night elf 0.71). An enemy army unit within 2,500 of its start: 2% of states against the AI, **46%** head to head (8-16 min). In the command logs head to head, a hero's first attack-move into a camp is followed by no other unit's order to that camp within 20 s (median 0): when it does go, the hero goes as it is.

**Losses.** Hero deaths to a creep killer a game: 0.04-0.05 against the AI and 0.06-0.12 head to head with bit 2048 (273, 274, bursts 272-273), 0.07-0.14 and 0.15-0.18 without (bursts 269, 271). Levels at those deaths: 1 (141), 2 (106), 3 (81), 4 (78), 5+ (86). Killers: berserker 225, ogre mauler 187 (the merchant's camp), kobold tunneler 23, forest troll trapper 17, kobold 15, renegade wizard 11. 412 of 492 deaths were to the merchant camp's creeps (3 creeps near, 850 value, in the records read) (3 creeps, 850 value), the hero 7,800-8,000 from its hall and its army.

**The camp mask's blocks.** 0.3 a game against the AI and 1.1 head to head without a target; 14.8 a game in target games, where the target game's camp lesson teaches the hero group to attack-move to the natural's camp and the policy then sends the hero there at other times too. The rows count the blocks only; whether a bigger group would have won can not be read without the group at the moment (see Logging). In the captured states the hero group is 2x a camp in 63-67% of states, so most blocks are a hero ahead of its army, not a camp out of reach.

**Hero levels by minute.** Against the AI (90 traces): won games 1.3 / 2.4 / 3.5 / 4.3 at 4 / 6 / 8 / 10 minutes (the AI 1.1 / 1.5 / 1.7 / 2.1); lost games 1.0 / 1.0 / 1.4 / 2.2 (the AI 1.4 / 1.9 / 2.8 / 4.3). Head to head (190 decided): winner 1.01 / 1.45 / 2.17 / 3.01, loser 1.01 / 1.23 / 1.72 / 2.14; one hero to minute 10 (1.09 / 1.01). Creep drops held: 0.00-0.03 head to head at every minute, 0.04-0.18 in won AI games.

## 2. What strong play does

**People** (190 player-games, median 13.8 min):
- **Route**: first camp T (52% of player-games, median 2.3 min), K (19%, 2.5), G (8%, 4.2), N (6%, 2.8). Cleared at all (at least all but one creep): G 73% (median 4.2 min), K 67% (6.7), N 66% (5.3), T 65% (2.4), M7 43% (9.6), MIDs 35% (7.6), M4 34% (8.1), MIDn 28% (7.2), TT 20% (13.3); the enemy's side 3-12% each.
- **Pace**: creeps killed by minute 4 / 6 / 8 / 10 / 15: 4.8 / 7.6 / 12.1 / 17.4 / 25.1 (quartiles at 10: 12-23); camps cleared 1.1 / 1.8 / 2.7 / 3.7 / 5.2. By race, creeps by minute 10: human 16.8, orc 20.0, undead 18.1, night elf 13.0.
- **Heroes**: level sum 1.63 / 2.55 / 3.61 / 4.84 / 7.11 at 4 / 6 / 8 / 10 / 15 minutes, top hero 1.6 / 2.3 / 2.7 / 3.1 / 3.9; 1.29 heroes at 6, 1.98 at 10, 2.35 at 15. Experience 232 / 424 / 688 / 1,010.
- **Army along**: a median 5 own units (not workers) within 1,200 at each camp kill before minute 8 (quartiles 3-6), 6-7 later; one hero (two at M7 and MIDn).
- **Drops**: 1.07 non-shop items held at 6 minutes, 1.45 at 8, 1.75 at 10, 1.99 at 15.

**The insane AI unpressed** (241 player-games against the normal or insane AI, median 22.9 min):
- **Route**, fixed: G at 3.0 min (100%), T 3.7 (95%), N 4.9 (99%), then K 7.4 (79%), M7 8.2 (79%), its turtle camp 6.9 (59%; the turtle camps are not mirrored, the west one is nearer its natural), MIDn 8.9 (49%); the enemy's side 0-10%.
- **Pace**: 4.1 / 10.7 / 16.7 / 22.1 / 27.7 creeps by minute 4 / 6 / 8 / 10 / 15; level sum 1.49 / 2.37 / 3.43 / 4.43 / 6.39; 1.51 heroes at 8, 1.98 at 12. Drops held 1.5 / 2.15 / 2.59 at 6 / 8 / 10.
- **Army along**: 6 units (4-7) before minute 8. **Cost**: 1.83 units lost to creeps by minute 10, 7.5 a game; 0.22 heroes killed by creeps a game.
- **Experience per creep** at hero level 1 (killer ids, kills alone in their step): gnoll poacher 20, brute 48, trapper 48, ogre warrior 48, ogre magi 92; so G ~90, T ~145, N ~190. G + T (~235) is level 2; G + T + N (~425) is three quarters of the way to level 3. At hero level 4-5 the same creeps give ~60-70% of that.
- **What the AI gets against the policy**: in the policy's games its creeping is cut by the rush (0.8-1.4 of its own camps cleared at minutes 8-16 against 4-5 unpressed); where the rush fails it creeps 16.9 a game and, at the rungs, 13.1.

## 3. Where creeping matters for the rating

**Head to head** (the rating climbs here):
- The decisive fights come early: the lead is taken for good at a median 7.2 min, the side ahead at 10 minutes wins 77% (loss analysis). At minute 6 the hero level sums are 1.2-1.45; a policy creeping G and T by minute 4 would fight at level 2 against level 1 (and with ~1 item where people hold 1.07 at 6 minutes).
- The side ahead in hero levels at minute 6 won 74% of 77 games with a gap; at 8, 73% of 115; at 10, 85% of 136. Kills make most of these gaps; the association overstates what a creep-made level is worth.
- Creeps and wins within length (rows, all races pooled; creeps at the game's end): games under 15 minutes won 0.44 with no creep kill (1,249), 0.82 with 1-2 (57), 0.96 with 3-5 (56); 15-20 min 0.40 / 0.76 / 0.87 / 1.00 (6+); 20-30 min 0.41 / 0.56 / 0.76 / 0.91; 30-40 min 0.46 / 0.50 / 0.52 / 0.61. Within race (12-30 min, 3+ against none): human 0.74 vs 0.39, orc 0.73 vs 0.33, undead 0.96 vs 0.71, night elf 0.81 vs 0.44. **Strongly confounded**: the rows count creeps over the whole game, and the winner's army kills MIDn on its road to the enemy's base and creeps once safe (loss analysis: "the side winning the fights has the money and the safety to research and creep"). Early hero camp attacks in the command logs (any own camp before minute 6: 0.61 won, 9 sides; before 8: 0.42, 18) are too few to read.

**Against the AI**: games under 15 minutes are won ~1.00 at any creep count; 15-20 min 0.78 (none) vs 0.92 (3-5); 20+ min 0.28 vs 0.36 (3-5) and 0.59 (6+, n=16). The long games (8% of games, 51 of 69 losses in the weakness analysis) are where the AI's creeping (16.9 creeps, 2.6 drops by 20 minutes) shows; creeping there is one part of the development the policy lacks (tier, second hero, research: weakness analysis 1-4).

**Items**: the AI's and people's hero items are mostly creep drops (1.75-2.59 held at 10 minutes); the policy holds the free town portal and buys 0.2-0.3 items a game. Creeping is the larger part of the item gap (weakness analysis 5), and part of the hero deaths to creeps are the hero's walk to buy (finding 7).

## What failed before and why

| run | what | result | why (the log's reading) |
|---|---|---|---|
| `fgself-126`/`127` (Oct) | creep macro (`macros.CREEP`: a unit attack-moves to the natural's camp) with the expand macro, the teacher showing it | 126 misused (any unit from minute 1: 436 attack-moves a game); 127 with audit 3's fixes ~3 creeps a game, rated +59 over its start | not a failure; confounded with the expand order |
| `fgself-151` | `--macros-off mix,creep,expand` (the user's ask: no macro help) | kept, it adapted (level) | the macro was switched off by preference, never judged harmful; it only ever went to the natural's camp |
| `fgself-123`, `223` | camp lessons in the expansion lessons (whole army to the natural's camp) | worse (-0.11 vs insane in 223) | the army sent away whenever the lesson fired; no cap could hold an attack-move label |
| `fgself-242` | `--hero-xp-value 0.5` with kill-only shaping | -69, creeping not up (0.7 a game) | "a reward cannot pay for what does not happen"; the experience term counts every kill and vanishes with a dead hero (`trace.shaped_extras`: living heroes' experience) |
| `fgself-245` | creep lesson uncapped + xp | collapsed (4-5 creeps, 0.10 vs insane) | the lesson took the army over |
| `fgself-246`/`247` | capped (the cap never reached the games, bug finder 11), joint floor | collapsed | the place loss pulled every attack-move to camp cells; then the labels' loss pushed the attack-move order (1.4-3.3 a step) |
| `fgself-248` | place-only floored lesson + xp 0.5 | -83, creeping faded | uncapped all game (bug finder 11) and the xp reward; neither alone |
| `fgself-257` | the lesson as meant (minutes 3.5-8, until 4 creeps) | -33, no more creeping in evaluation | "capped it fades"; its late starts had lessons past minute 8 (bug finder 12) |
| target camp lesson (c8aff33, audit 21) | heroes sent alone, during raids | fixed 2026-11-27 | |
| `fgself-272`/`273` | bit 2048, no lone hero into a stronger camp | kept in the recipe as level | blocks ~0.3-1.1 a game without a target |

The pattern: labels on a common order (attack-move) pull the whole army or fade; the experience reward has never run alone, and as built it pays any kill and punishes a hero death twice. Rules and inputs that make play saner have been kept, mostly level; the start distribution has been kept twice (166, 173).

## 4. Proposals, ranked

Ranked by expected rating gain over risk. None uses labels; each changes what the policy sees, what its orders do, or where its games start. One change a run, each judged on the pooled rating (the decision) and by race, head to head against the control's EMA after 27M; rules also with the same policy with and without, against the AI (a burst's masks apply to both sides).

**1. The camps as map knowledge (inputs; `--inputs-camps 1`).**
- *Mechanism*: one remembered entity row per camp (16 on Echo Isles, the map's camps at the first look as `herorules.CreepMemory` already keeps them), after the entities in sight: its place (mirrored as all positions), its creeps' hit points as last seen / at the start, seconds since seen / 60, and two zero-initialised channels: the camp's strength over its own strongest hero group's (teacher's `_power`, the camp mask's test) and "intact as last seen". Optionally the camp's drop level. Rows count toward MAX_ENT (160; games use a median 74, at most 130).
- *Evidence*: the policy can not see any camp for its first minutes (finding 2); in 67% of minute-8-11 states a camp its hero group beats 2:1 stands untouched; people and the AI open on the two camps 2,200-2,300 from home, which a player knows from the map.
- *Avoids*: no labels, no pull on the place or order heads (245-248); a zero-weight input changes nothing until the policy finds a use. It is the weakness analysis' fix 1 (section 3), never built.
- *Cost in army time*: none forced. Build ~1-1.5 days (CreepMemory exists; the entity rows and the zero-init path as `--inputs-summary`'s).
- *Judge*: creeps a game in no-target evaluation and head to head; the share of games with an own camp cleared before minute 6; hero level sums at 6/8/10 in burst traces; rating by race. *Minimum*: 27M (274's inputs took the usual fork length).
- *Risk*: level (274's inputs were level at 16M): seeing a camp does not make the policy try it. Expected gain small alone; it is what 2 and 4 need to carry into fresh games.

**2. Early creep starts (the start distribution).**
- *Mechanism*: a share of training games (e.g. 10-15%, beside the late starts) starts from states at minutes 2.5-5 of people's Echo Isles games and of the insane AI's (`scripts/late_from_demos.py --minutes 2.5,3,3.5,4,4.5`; the AI demos have 1,500 games with the AI at G/T/N then): a hero with ~5 units beside or inside a camp, the creeps in sight. Evaluation games are untouched.
- *Evidence*: the start distribution has been a kept lever (166 own late starts, 173 two-base starts); the policy meets a creep fight almost never in its own games (1% of states), so it can not learn what finishing one is worth. By minutes 4-6 people have killed 4.8-7.6 creeps, the hero at level 1.6-2.6.
- *Avoids*: no labels: the policy plays on as it likes and learns from the outcome; the lost-positions starts (230) were level and people's late starts (167) level but more varied, so the risk is small. Unlike the lessons it does not run in fresh games at all.
- *Cost*: training-game time only. Build: hours (the script takes `--minutes`; check `late.from_demo` and the capture's "decided" test at minute 3, and the people's opponent side, also a person's state).
- *Judge*: as 1, and creeping in the early starts themselves (do its heroes finish the camp they start beside). *Minimum*: 27M. Best run after or with 1 (with 1 the fresh games can point at what the starts taught).

**3. The merchant's guard in the camp rule (bit 2048 widened).**
- *Mechanism*: bit 2048's test also on a hero's move, right-click and buy order whose point or target is within CAMP_ORDER_NEAR of a camp (the goblin merchant stands 190 from MIDs), and the agent's own shop walk (`shopitems`): not sent while the hero's group is not CREEP_MARGIN times the camp.
- *Evidence*: 412 of 589 hero deaths to creeps are at the merchant's camp, the hero alone ~8,000 from home (finding 7); 0.04-0.12 deaths a game remain with the rule as it is.
- *Avoids*: a mask on orders measured to lose, as bit 2048; it blocks no creeping the group would win. *Cost*: hours; nothing to train (a rule; it can ride with a fix release). *Judge*: hero deaths to creeps and merchant purchases a game; with and without, against the AI by race. *Gain*: small (a few hundredths of a hero death a game, 0.04-0.12 now), near-zero risk. The items analysis may cover the same walk.

**4. Creep experience in the potential, after 1-2 (a reward of a new form).**
- *Mechanism*: count each side's experience gained **from creeps** (the experience its heroes gain in the steps a creep dies near them, kept as a running total that does not vanish with the hero), at a low weight in the material (0.2-0.3 a point: T's ~145 is ~30-45, a third of a footman), capped (e.g. the first 1,000 a game or to minute 12).
- *Evidence*: in the shaping every creep hit on the army reads as material lost (it comes back only with regeneration) and the experience and the drop count nothing; the policy's level gap at minute 6 is 1.1-1.3 levels to people's.
- *Avoids*: `--hero-xp-value` (242, 248) paid every kill (242 lost 53 units a game against 37) and took the hero's whole experience away at its death; this pays creeping alone and keeps what was earned. A reward cannot pay for what never happens (242): run it only once 1 or 2 make creeping happen. The cap guards against 245's army takeover.
- *Cost*: ~half a day. *Judge*: as 1, and stop at the first sign of 242's slide (units lost a game, head to head below 0.45 at 10M). *Risk*: medium: rewards have cost rating twice. *Minimum*: 27M.

**5. Creep-fight rules, once creeping happens.**
- (a) No camp attack (hero or group) while an enemy army unit it sees is within BASE_SAFE (2,500) of its halls (head to head this holds in 46% of states at minutes 8-16); (b) the hero group in a camp fight it is winning (Lanchester, as the escape's test) does not walk off with a move more than 1,500 away for ~10 s, unless its base is attacked; (c) a hurt army unit (below 25%) in a creep fight steps back to the hero (creeps keep their targets less than players do).
- *Avoids*: rules on measured states, no labels. *Gain*: little while the policy creeps 0.7 a game; worth it only after 1-2 move the count. *Cost*: ~1 day with a probe.

**6. A creep macro widened (opt-in route order), only on the user's word.**
- *What exists*: `macros.CREEP` ("creep the natural") attack-moves one unit to the natural's camp while the camp stands and nobody holds the natural, from second 150 with 6 army units; off since `fgself-151` at the user's ask, not for harm (127 rated up with it, confounded).
- *What it would need*: the target the nearest camp its hero group beats by 2x (CreepMemory, as bit 2048), not only the natural's; one order sending the hero and its group within ESCORT, with the repeat guard; `_base_safe`; finishing a started camp; and a starting logit that the policy samples at all (the grown order starts below every order it gives: without a teacher it would never be tried).
- *Risk*: the macro help the user turned off; the order's sampling is the lesson's exploration problem again. Ranked last.

**Not proposed**: any new creep lesson (the line is closed: uncapped it takes the army over, capped it fades); `--hero-xp-value` as built (pays kills, vanishes at death).

**Logging that would help (an hour each).** (a) Each creep kill in the row as `hero_deaths` is: second, camp, the killer's hero level, own army and enemy units near, the hero's hit points; so creeping by minute and camp can be read without playbacks. (b) Each bit-2048 block: second, camp, the hero group's strength over the camp's, own army within 3,000 of the hero: whether a bigger group was near.

## Confounds and limits

- Creep counts in the rows are game totals: the winner kills MIDn on the road to the enemy and creeps once safe. The within-length splits (section 3) are associations and overstate creeping's worth.
- The hero-level leads head to head come mostly from kills; the 74% at minute 6 is not what a creep-made level buys.
- People's games: 95 games of unknown skill; creep kills given to the nearest side's unit (the playback has no killer ids), and their losses to creeps can not be counted. Army counts include summons.
- The insane AI's demos are against the normal or insane AI, not against a rush; its route is the unpressed one. It plays at its double income.
- Captured states come from training games (82% with a target in general; the no-target ones used here); "beats the camp 2:1" uses level-1 hit points for heroes (+100 a level), creeps at full health, camps matched to the map's by position.
- Command logs: hero handles from learn-skill commands; "into a camp" is an attack-move point within 600 of a camp's centre, so MIDn on the road counts. No positions of units, so "the group along" is read from the captured states only.
- Traces are from plateau policies (bursts 260-273, the soup), not only 269/273/274; they play alike (weakness and loss analyses). 9 traced AI losses.
