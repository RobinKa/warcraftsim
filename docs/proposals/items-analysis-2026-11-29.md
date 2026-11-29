# Items: what the policy buys and uses, and what to change (2026-11-29)

The user: improve item purchases and usage without degrading the rating, with enough training time for the policy to adjust ("we tried a few times in the past"). This note measures what the policy buys and uses now, what the insane AI and people buy, where items plausibly decide games, what failed before and why, and ranks changes that avoid those failures.

**Data.** (1) Training rows of `fgself-274` (9,008 games, the main and box files, 2026-11-29 12:40) and of `fgself-269`, 271-273 (48,783). (2) Evaluation rows of bursts 269-273: 1,074 games against the untaxed insane AI, 697 at the rungs (agent -25% / -50%), 2,110 head to head. (3) The traces and command logs of bursts 241-273 (657 games: 144 untaxed AI sides, 107 rung AI sides, 251 policy sides against the AI, 812 policy sides head to head): each hero's items every step, both sides, and every Buy / UseItem command. (4) People: `runs/fullgame/human-replays-129/stats.jsonl` (2,543 1.29 1v1s, 5,072 player-games, 694 on Echo Isles; item clicks with their times) and the 95 Echo Isles games played back (`demos-human-129`: hit points, mana, positions, items per step). (5) The AI's own Echo Isles demos (`demos-echo-1`, a sample of 150 games, the 142 insane sides). (6) Captured states of 273/274 (~8,400 hero snapshots at 8-16 minutes). Scripts in the session scratchpad (`items/`).

## Summary

| | the policy (evaluation) | the insane AI (its traced games) | people (1.29 1v1) |
|---|---|---|---|
| purchases a game | **0.41** vs AI (merchant 0.39, race shop 0.016); 1.03 head to head (undead 2.54); 0.21 at the rungs | 2.1 shop items (untaxed), 3.6 at the rungs; + 0.4 / 2.1 creep drops | item clicks 7.7 (undead) to 15.4 (orc); Echo 7.9-17.6 |
| what | town portal 0.11, dust 0.06, invisibility 0.04, lesser invulnerability 0.03, teleport staff 0.03, circlet 0.03, protection 0.03 | clarity 0.53, salve 0.47, healing potion 0.40, mana potion 0.24, town portal 0.20 | orc salves 3.9, clarity 3.2, speed 2.7; human clarity 2.1, regeneration 1.7; undead rods 2.9; night elf clarity, healing scrolls and potions |
| race shop built | human 8%, orc 4%, undead 2%, night elf 77% | orc 97%, night elf 100%, undead 49%, human 13% (weakness note) | 89-100% |
| a heal held at 5 / 10 / 15 / 20 min | 0.00 / 0.00 / 0.00 / 0.00 | 0.01 / 0.18 / 0.42 / 0.73 | |
| heal and mana consumables used a game | ~0.02 | 0.75 heal + 0.71 mana (rungs 1.05 + 0.53) | potions at 36% hp, 71% in a fight; salves at 67% hp, 15% in a fight |

**Findings.**
1. **A purchase is a committed cross-map walk, and the hero often dies after it.** A Buy is a plain move to the shop (the harness's `IssuePointOrderById(move)`, no fighting on the way) while `BCAgent.committed` drops the policy's orders to the hero for up to 60 s. The goblin merchant stands at (-256, -3328), ~8,000 from both starts; heroes are within 1,500 of it in 1% of the captured states. Merchant purchases take a **median 25 s walk** (p25 18 s, p90 30 s; 73% over 20 s), and **34% of buy orders never deliver** (252 of 734). Head to head, a bought item is followed by a hero death of that side within 30 s in **16-24%** of cases (town portal 17%, dust 18%, invisibility 16%, protection 24%, teleport staff 24%, boots 21%), against **4.5%** for a random 30 s window. Creep drops picked up (gloves, claws, ring) are followed by a death in 0-4%.
2. **What it buys is mostly the cheapest or useless.** Dust (75 gold, the cheapest ware) leads in training. **56-58% of dust is bought in games where the enemy never trains a unit that can turn invisible** (the Blademaster's games: 4-5%), and undead buys half of all dust. The tome of retraining (300 gold) is bought 1-3 times per 100 games, though `--macros 3` spends skill points anyway. The policy never holds a heal.
3. **Items do not yet decide its games through use.** No hero death in evaluation had a heal held (it holds none). Of the head-to-head loss deaths, 72% are within 1,500 of its own hall (the end of a lost game), 44% in a fight within 2x material, and 4% from above half its hit points in the last 10 s in such a fight (a crude "one potion would have saved it" proxy: 0.05 a game). Games with a purchase win more head to head (0.59-0.65 against 0.40-0.46 within each length, 0.57 against 0.46 at an even material share at minute 10), but it buys when ahead (material share at a purchase 0.549 against 0.500), the link differs by race (undead with 3+ purchases at 15-20 minutes 0.40 against 0.86 without), and there is none against the untaxed AI (0.86 / 0.82, 0.29 / 0.28).
4. **The history agrees.** Every change that raised buying through a pull or untrained orders lost (`+shops` 71% vs 97%; `fgself-183` -22). The one that let the reward decide (`fgself-179`) gained +11.5 while purchases fell from 0.51 to 0.06 a game. The buy path as built costs more than it gives this policy.

**Recommended (one change a run, each against the AI by race with the same checkpoint with and without, then a 27M fork against a control).**
1. **Buy-path masks: no detours, no futile buys** (a new `--econ-masks` bit). Cheapest; the class of change that has been kept.
2. **Item-use rules for what heroes hold** (a bit): potions in fights, salves out of fights, the other escapes. They need no training and add no pull, but they do little until heroes carry consumables.
3. **A small kit bought only where the hero already stands** (a bit, on top of 1 and 2). It is the upside bet. It tests on night elf first, the one race that builds its shop.

## 1. What the policy buys and uses now

**Purchases.** Against the untaxed AI (bursts 269-273, 1,074 games): 0.41 a game, any purchase in 23% of games. Per 100 games, merchant: town portal 11.1, dust 6.2, invisibility 4.1, lesser invulnerability 3.3, teleport staff 3.2, circlet 2.9, protection 2.8, boots 1.8. Race shops: 1.6 in all (moonstone 0.4, dust 0.3). By race: human 0.27, orc 0.57, undead 0.33, night elf 0.49; the race shop built 8 / 4 / 2 / 77%. Head to head (2,110): 1.03 a game. Human 0.26, orc 0.67, **undead 2.54** (town portal 0.69, dust 0.40, invisibility 0.28), night elf 0.74. At the rungs 0.21.

Training (`fgself-274`), per 100 games: merchant dust 12.0, town portal 6.5, invisibility 5.4, circlet 3.1, teleport staff 2.8, lesser invulnerability 2.2; race shops dust 2.7, skull 2.2, town portal 2.1, clarity 1.0. By game kind:

| 274 game kind | games | purchases a game | race shop built | note |
|---|---|---|---|---|
| AI, no target, plain start | 649 | 0.33 | 22% | closest to evaluation |
| AI, with a target | 1,585 | 0.32 | 73% | dust 14.6 a 100 from the merchant |
| agents, no target, plain start | 222 | 0.87 | 14% | town portal 19.8 a 100 |
| agents, late starts | 1,719 | 0.77 | 2% (built in game) | heroes inherit people's items |
| agents, scenarios (natural, base2) | 453 | 1.30 | 28% | 143 town portal buy orders a 100, the portal lesson 32 a 100 |

Buy orders sent per 100 games (all of 274): town portal 24.3, dust 21.7, invisibility 9.1, circlet 5.2, teleport staff 4.9 (tavern hires besides). In `fgself-269`-273 alike (merchant 38.7 a 100, race shops 13.3).

**Uses.** Against the AI, per 100 games: town portal 7.7 use orders (and 0.18 escapes a game), dust 4.4, invisibility 2.1, lesser invulnerability 1.9, protection 1.7, healing scroll 1.5, the retraining tome 1.0. Heal and mana consumables used up: ~0.02 a game. The use masks already stop heals at full hit points and mana potions at full mana (`shopitems.use_ok`), and the salve's no-target bug is fixed (bug finder 13). In 274's late starts the potions of healing are used as the policy orders them (13.5 orders, 13.3 gone a 100 games), so the engine drinking for the computer slot shows no extra in the rows.

**The walk** (657 traced games, 734 buy commands, matched to the item reaching a hero of the side):
- Merchant buys: 607 orders, 407 delivered, median 25 s from the order to the item (p25 18, p75 28, p90 30). Race shop or unknown: 127 orders, 69 delivered, median 24 s.
- Town portal buys: median 0 s (p75 5 s). It is bought while the hero already stands at the merchant, mostly after another purchase.
- The mechanism, in code: `protocol.Buy` makes the harness issue a **move** to the shop (`w3sim.j` op 8) and keep the purchase pending up to 160 steps; `BCAgent.committed` skips the policy's orders to the buyer for up to `BUY_COMMIT_STEPS` (120 steps, 60 s) or until 6 steps in reach. The hero walks ~8,000 without fighting back and does not answer the policy. Only the escape rule (bit 1024) can still interrupt it.
- After the purchase (head to head): the buyer side's hero dies within 30 s in 16-24% of cases against 4.5% at random. Against the AI: the town portal 26% (n 19), dust 31% (n 13). The hero is alone, far from its army, on its way back.

**Futile buys.**
- Dust: of 1,378 bought in 274's games, 765 (56%) were in games where the enemy trained no Blademaster, shade, sorceress, archer, huntress, priestess or crypt fiend; Blademaster games 59 (4%). Bursts: 252 of 432 (58%). Undead buys 695 of the 1,378. The user's warden walking for dust fits this: nothing could be hidden.
- The tome of retraining (300): 0.9-1.4 uses a 100 games in training.
- Two town portals held at a minute mark: 2.7% of the policy's minute marks.
- Selling: "sell item" orders 26 a 100 games against the AI and 43 head to head. In 200 traces, 124 sell or give orders to a unit: 73% removed nothing within 70 s (the hero walked toward the merchant and was re-ordered), 15 sold a town portal.

## 2. What strong play buys

**The insane AI** (traced games, mostly ones it loses):
- Untaxed (144 sides, 13.4 minutes), shop items gained a side: clarity 0.53, salve 0.47, healing potion 0.40, mana potion 0.24, town portal 0.20, rod 0.09 (2.12 in all). Creep drops 0.43 (gloves 0.14, claws 0.13, ring 0.07). By race: orc 3.59 (salves 2.12, clarity 1.47), night elf 3.12 (healing 1.07, clarity 0.68, mana 0.61, portal 0.49), undead 1.21 (rods 0.45, healing 0.24), human 0.67.
- Items held at 5 / 10 / 15 / 20 minutes: 1.1 / 1.7 / 3.2 / 6.9; a heal among them in 1 / 18 / 42 / 73% of sides. Used up: 0.75 heals and 0.71 mana items a side. Deaths with a heal held: 4%.
- At the rungs (107 sides, 17.4 minutes): 3.59 shop items (healing potion 0.93, salve 0.63) and 2.13 drops a side.
- When it drinks (its own Echo Isles demos, 142 insane sides): healing potions at a median 67% of hit points (p25 61%), with an enemy army within 800 in 97%; salves at 94%, 34% in a fight.

**People** (2,543 1.29 1v1s; Echo Isles in brackets; these are clicks, a refused one counts, repeats within REPEAT_MS merged):
- Orc 15.4 a game (17.6): salves 3.9, first at 2.7-3.0 minutes in 99-100% of games; clarity 3.2 (6.9 min, 84%); speed scrolls 2.7 (2.8-3.7 min, 97-98%); healing scroll 1.2; lesser invulnerability 0.9; circlet 0.7 (~3 min, 56-63%).
- Human 8.6 (10.1): clarity 2.1 (7.7 min, 71%), regeneration scrolls 1.7 (7.3 min, 67%), healing scroll 0.7, lesser invulnerability 0.6, town portal 0.6, healing potion 0.5, boots 0.5 (4.8 min, 49%).
- Night elf 8.9 (9.0): clarity 1.3, healing scroll 1.1, healing potion 0.9, lesser invulnerability 0.7, staff of preservation 0.7 (9 min, 62%), moonstone 0.7, venom orb 0.65 (9.8 min, 60%).
- Undead 7.7 (7.9): rods of necromancy 2.9 (2.2 min, 98-99%), lesser invulnerability 0.9, corruption orb 0.86 (8.9 min, 80-85%), town portal 0.64, dust 0.6.
- By minute: the healing items come at 5-15 minutes, so tier 2 for the potions (`shopitems.ITEM_NEEDS`). In the first 5 minutes people buy boots, circlets and dust from the merchant, and orc buys salves and speed scrolls.

**How people use them** (95 Echo Isles games played back, 190 sides; context at the step before the item left a living hero):

| item | used a side | hit points (or mana) before, median | an enemy army unit within 800 |
|---|---|---|---|
| healing potion | 0.64 | 36% (p25 18%) | 71% |
| salve | 0.89 | 67% | 15% (creeps near 31%) |
| regeneration scroll | 0.56 | 54% | 14% |
| healing scroll | 0.67 | 82% (an army heal) | 80% |
| lesser invulnerability | 0.60 | 45% | 81% |
| clarity | 1.51 | mana 27% | 11% |
| mana potion | 0.38 | mana 14% | 67% |
| town portal | 1.06 | 55% | 53% |
| dust | 0.28 | 94% | 50% |

**What goes with winning, among people, within the same length.** Buying a heal before minute 10 does not: human 10-15 minutes 0.50 (n 275) against 0.58 (n 124), 15-20 0.50 / 0.54; night elf 10-15 0.44 / 0.52; undead 20+ 0.42 / 0.52. A town portal in games of 20+ minutes does (human 0.51 / 0.44, night elf 0.59 / 0.41, undead 0.53 / 0.45), likely as a sign of a longer, richer game. Everyone buys heals, so heals mark no winner. They are standard practice, not an edge between equals.

## 3. Where items matter for the rating

- **Unused items at death.** In evaluation, 0.0% of the policy's hero deaths held a heal. A town portal was held in 52% of the deaths in losses against the AI and 66% of those in head-to-head losses. In head to head, 72% of the loss deaths are within 1,500 of an own hall, where the escape does not fire (`ESCAPE_HOME` 1,200): the hero defends at home and dies there, the pattern `fgself-272` found.
- **Fights a potion might have turned.** The hero above half its hit points in its last 10 s, in a fight within 2x material (enemy ≤ 2x own + 500 near it), not killed by creeps alone: 4% of the deaths in head-to-head losses (0.05 a game), 9% against the AI (0.18 a game). Loosely, a fight within 2x material: 44% of the loss deaths in both. A healing potion at ~35% would have bought a few seconds in those (the probe measured +95 to +141 at once on heroes at 130-170 hit points, likely capped at their maximum). The size of the effect is not measurable from these rows.
- **Missing purchases.** Head to head, games with a purchase win more within each length (10-15 min 0.63 vs 0.40, 15-20 0.65 vs 0.46, 20+ 0.59 vs 0.43). At an even material share at minute 10, buying later goes with 0.57 (n 118) against 0.46 (n 222). Behind, it goes with 0.30 (n 30) against 0.08 (n 186). It is confounded: purchases happen when slightly ahead (mean material share at a purchase 0.549), money to spare and a hero free to walk follow a lead, and the effect differs by race (orc and night elf up; undead with 3+ purchases at 15-20 minutes 0.40, n 25, against 0.86, n 36, without). Against the untaxed AI there is no link (15-20 min 0.86 vs 0.82; 20+ 0.29 vs 0.28). At the rungs it is large but rests on few games (n 19-40 with a purchase).
- **The measurable cost.** The excess hero deaths after purchases: head to head ~1 purchase a game × (0.18 - 0.045) ≈ 0.13 extra deaths a game. Against the AI ~0.4 × 0.2 ≈ 0.08. That is 10-15% of the policy's 0.81 deaths a game head to head.

So the evidence is: the purchases that happen cost hero deaths by their walk; whether more or better items would win games is not shown by any split here, except the head-to-head link, which is confounded.

## 4. What failed before, and the mechanism

| run / change | what it did | result | mechanism |
|---|---|---|---|
| `fgself-111` (`--neutral 1`) | the merchant's wares and tavern hires as orders; the buyer walks to the shop | level, kept | the wares grew what it can do at no cost; purchases were rare |
| `+shops` (old checkpoints played with the wares) | buy orders untrained | **71% vs 97%** against insane | heroes walked off to buy: untrained detours |
| `fgself-134` (`--macros 2`) | items off the ground, the pick-up lesson, night elf expansions | worse head to head (41%) | the human policy without a hero (not the items); pick-ups went with wins (56-68% vs 22-36%) |
| `fgself-179` (`--shop-items 1`) | the race shops' items as orders | **kept, +11.5** vs insane | purchases fell from 0.51 (the untrained start) to 0.06: the reward taught it to leave them alone |
| `fgself-183` (`--z-shop 3`) | people's 3 most bought race-shop items in targets, mismatch reward, buy labels | **-22**, head to head 36% | 3.2 items a game (orc 5.9), dust, rods, clarity and speed scrolls early; the gold came off the army; orc gave 187 item-use orders a game |
| bug finder 13 | salve and mana wand used every step without a target | fixed | uses answered ok that did nothing |
| audit 21 | the potion lesson taught non-combat heals mid-fight | fixed (`NON_COMBAT`) | a label pulling a wrong use |
| the town portal lesson (`--teach`) | a Buy at the merchant from up to 2,500 away at 500+ gold | still on: 3.9 lessons a 100 games in 274, 32 a 100 in the scenarios | it teaches a detour |

The failure modes are three: **detours** (a committed walk across the map: `+shops`, and the post-purchase deaths now), **gold off the army early** (`183`), and **labels pulling orders** (`183`, the lessons in general). Every proposal below adds no label, no target, no reward, and no walk.

## 5. Proposals, ranked

**1. Buy-path masks: no detours, no futile buys** (a new `--econ-masks` bit, e.g. 16384; `play.BCAgent.commands`' buy branch and `fullvocab`'s sell branch). A buy or sell is not sent (counted in `futile_orders`, as the masks do) when:
- (a) **no shop that sells it is within BUY_NEAR (~1,000) of the hero** (the harness's reach is 450). The hero buys where it stands, at home or passing the merchant, and never walks for it;
- (b) **dust while the player has seen no enemy type that can turn invisible** (Blademaster, shade, sorceress, crypt fiend, archer, huntress, priestess of the moon: the View's seen types);
- (c) **the tome of retraining** always (`--macros 3` spends the points it would reset);
- (d) **a second town portal or dust** while the hero holds one;
- (e) **selling a town portal** while bit 1024's escape is on.

The teacher's town-portal lesson then labels an order the mask refuses (audit 21's "labels of orders never carried out"): restrict it to BUY_NEAR, or turn it off with the bit.
*Evidence*: 25 s median walks, 34% undelivered, deaths after purchases 4x the base rate; 56-58% of dust futile. *Avoids*: no labels or reward; it removes only walks and orders measured to do nothing. It cuts purchases, as `fgself-179`'s reward did by itself (and 179 gained). *Cost*: no gold. Purchases fall to perhaps 0.1 a game against the AI: the town portals bought at the merchant (median walk 0 s) go too, since the walks for other wares brought the hero there. *Expected*: small, +0 to +15: ~0.1 fewer hero deaths a game head to head, the hero kept with its army. Risk low. *Judge*: the same checkpoint with and without the bit against the AI by race, untaxed and at the rungs (the ratings' by-rule-set column; the rungs are the sensitive test, 0.23 won), and hero deaths per 10 minutes. Then a 27M fork against the control head to head. *Training*: the policy loses an option it takes 0.4-1 times a game, so the burst on the same checkpoint is the main test and 27M is enough for any adaptation.
*A small bug to fix with it*: an escape (bit 1024) during a buy walk leaves `buying_since` set, so `committed` keeps dropping the policy's orders to the hero at home until 60 s after the buy order, and the harness does not forget the pending purchase on an item use (`W3S_ForgetBuy` runs for ops 1-4, 6 and 9, not 7). 23 of 209 point uses of an item in the traces came within 60 s of the same hero's buy order. Clear both on an escape.
*A weaker alternative* if detours should stay: release the buyer when its local fight turns (`herorules.local_fight` above `ESCAPE_MARGIN`) or its hit points fall below half: forget the commitment and the pending purchase, so the policy or the escape can act.

**2. Item-use rules for what heroes hold** (a bit; a rule as the escape is, `herorules`-style, replacing the policy's order to that hero that step):
- healing potion, greater healing potion or healing scroll in a fight (an enemy seen within 900) below ~35% of the hero's hit points, before the town portal escape at 15% (people: 36% median, 71% in a fight);
- lesser invulnerability, then the invisibility potion, as the escape when no portal is held, below 15%, the fight lost;
- salve or regeneration scroll below ~60% with no enemy seen within 800 (people: 54-67%, 14-15% in a fight; the game ends them on a hit: `NON_COMBAT`);
- clarity below 30% mana out of a fight, a mana potion below 20% in a fight, each only with a spell learned;
- dust left to the policy.

The teacher's potion lesson goes off with the bit, as the escape replaced the portal's use.
*Evidence*: people's and the AI's use timing above; the policy now uses heals ~0.02 a game. *Avoids*: no labels; it uses only what is held, so it spends no gold and sends no walk. *Expected*: almost nothing on its own (heals held ~0); it is the precondition for 3, and acts at once in late starts, where heroes carry people's items (274's late starts used 13 healing potions a 100 games). Risk very low. *Judge*: as 1. Deaths per 10 minutes with a heal held, and heals used a game.

**3. A kit bought only where the hero already stands** (a bit, with 1 and 2). The hero buys when all of these hold:
- it is within ~900 of its own finished race shop, or of the merchant;
- it has a free slot and holds no heal;
- the bank holds the price + ~250 gold above the paid orders due (the builder's reserve);
- there was no kit purchase in the last 60 s, and the game's cap is not reached (e.g. 3 heals and 1 portal).

The kit by race and tier:
- human: a regeneration scroll at tier 1, a healing potion from tier 2;
- orc: a salve;
- undead and night elf: a healing potion from tier 2;
- any race: a town portal when none is held (a tier-2 race shop, or the merchant after 440 s).

*Evidence*: the AI holds a heal in 18-42% of sides at 10-15 minutes, the policy in 0%. The hero stands within 900 of its own shop in 8-14% of snapshots where one exists and within 1,500 of its hall in 29-42%, so a kit at home is often in reach. *Avoids*:
- `183`'s gold off the army: a capped kit from gold the float penalty already charges, never before the reserve, at most ~4 items (~600 gold) a game;
- the detour: none;
- labels: none.

*Limits*: without a target the policy builds its shop in 2-8% of human, orc and undead games, so the kit mostly reaches night elf (77%). Making the rule build the shop is a bigger change, a builder macro, so not first. *Expected*: +0 to +20, mostly night elf at first. Risk low-medium: gold early in a rush. *Judge*: night elf against the AI with and without, then all races. Heals held at 10/15 minutes, deaths per 10 minutes, gold spent on items. Then a 27M fork, continued to 54M if it leans up; the policy may learn to fight longer with a potion in hand, and the week's forks gave gains back by 54M.

**4. Items at cost in the shaping** (the weakness note's "items at cost" reward test). Last, and permanent items only. Consumables at cost would make drinking a material loss at the moment of use: the potential drops by the price, and the hit points regained show only as the hero's cost times its hit-point share, so it teaches hoarding. Research at cost was -11 (`213`), and net worth fared worse (`262`, head to head 0.278). A permanent item (a circlet, boots, a creep drop) at its cost while held is the clean form, but these are 0.03-0.1 a game.

**5. Inputs** (the nearest shop's distance and what it sells now; the price against the bank). Not before 1-3. The hero rows already flag each slot as held, usable, heals, restores mana, or a town portal, and without a cheap buy path the reward has nothing good to find.

**Not proposed**: any buy lesson or item target (`183`), a purchase reward, an uncapped kit, a shop-building macro as a first step.

## Confounds and limits

- **Associations.** The head-to-head purchase-and-win link and the deaths after a purchase are associations. A hero in trouble may buy an escape (invisibility, lesser invulnerability), but the portal, dust, boots and staff show the same excess, and pick-ups do not.
- **The traces span many policies and rule sets.** Bursts 241-273 cover the masks of their day. Their AI games are mostly the AI's losses (the policy wins 0.88), so the AI's item numbers are from games it is losing; the rungs show more.
- **People's numbers are clicks** (refused ones count, repeats merged); their use context rests on 95 games.
- **The potion proxy is crude.** Hit points are sampled every 2 s, and the material near the hero is counted at the death step.
- **The captured states are mostly target games**, so the shop is built more often there than in evaluation.
- **Rules apply to both sides of a burst's head-to-head games**, so their direct effect is measured only against the AI, with the same checkpoint with and without; head to head shows only what training under the rule changed.
- **Not checked**: whether the engine drinks potions for the computer slot by itself (claimed in `shopitems.py`; in 274's late starts the potions used match the policy's orders).
