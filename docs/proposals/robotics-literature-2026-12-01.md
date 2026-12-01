# Robotics literature against the plateau (2026-12-01)

**Question** (the user, 2026-12-01: "Can you do a literature search? There's been a lot of works in robotics, find some bold ideas"). Which ideas from robot learning, and from large-scale RL close to it, could lift the rating above 269's EMA (1,926 ±8 pooled), on one RTX 3090 and the real game? This note reads the literature against our own numbers. Nothing here was run. It leaves out what the [2026-11-26 note](rl-literature-2026-11-26.md) covered (acting with the average, step-size decay, conditioned exploiters, HL-Gauss and a privileged critic, the minimax exploiter, PLR for late starts, DOMiNO, reincarnation, NeuPL, search) unless robotics adds something to it.

## What changed since the last note

| since 2026-11-26 | result | what it rules out |
|---|---|---|
| the games play the EMA (`fgself-267`) | holds the level to 81M (1,922 / 1,934 / 1,907 at 27/54/81M), no climb; kept | the noisy executor explains the fall-back, not the plateau |
| exploiters with one target a life (`268`) | +22 at 27M, -13 at 54M | an unconditioned league as the only cause |
| HL-Gauss value (`270`) | -107 | (a bin setting; not a verdict on the idea) |
| the weakness fixes (`271`-`277`: gold-mine mask, hero rules, summary inputs, buy and camp masks, camp inputs, early creep starts) | all within ±25 of 269's EMA; the camp inputs' training -58 | what it sees and the rules it plays by |
| fixed siege plans against its own undead (the fortress probe) | +0.05-0.10 (1.4-1.6 SE); the plans' items made 99-100%, but ~1 siege unit a game of 5-8 planned | knowing what to build: it cannot play the plan |
| size: the null fork (`281`), feed-forward 1,536 (`284`), d 384 (`285`) | 1,908 / 1,906 / 1,900 (±20) against 269's EMA; `286` (14 layers) at 8.3M h2h 0.452 | capacity, at 27M |

So the optimizer, the rules, the inputs and the size have each been moved and the level stayed. What has not been moved is **what the training games ask of the policy**. Robot learning has a standard answer for a policy caught in a local optimum that its own exploration cannot leave. Haarnoja et al.'s soccer agents, with the sparse reward alone, "learned a local optimum of rolling to the ball and knocking it into the goal with a leg". Parkour policies with real collisions reached 0% on climbing and leaping. The fixes were not better optimizers. They changed the training problem: drills that start where the skill matters, constraints softened first and hardened later, curricula that move with the agent's success, specialists that each learn one skill, and a distillation whose weight switches itself off. Our lessons were our version of the last step, and they failed in exactly the ways those safeguards prevent (idea 3).

## Ranking

Ranked by expected rating gain × feasibility on one 3090 in our code. **Bold** marks the three boldest. Costs: S = about a day of code, M = 2-4 days, L = a week or days of the machine. Flag names are proposals; none exists yet. "The base" is 269's EMA at 27M (or whatever is the base when a run starts).

| # | idea | bold | cost | first experiment | evidence here |
|---|---|---|---|---|---|
| 1 | Fortress drills: starts at the undead fortress with the siege already there, moved back along the tech chain as the attacker wins (reverse curriculum, soft constraints) | **yes** | S-M | a probe, no training: the base as human, orc and night elf in captured fortress states with 4-6 siege units placed, against the same states without | for: the 0.057 / 0.249 / 0.279 cells (~+40 of room); siege units in 0-0.8% of games; against: the late-start pools since 166 level (167, 230, 277) |
| 2 | Exploration held for a whole game: a per-game bias on development orders in no-target games | **yes** | S-M | half the learner's no-target games with a per-game logit bias (σ = 1) on ~7 order groups | for: target play does not carry over to no-target play; nothing explores a chain of minutes; against: rewards for development lost (213, 262, 264) |
| 3 | Drill specialists distilled with a value-gated KL (soccer, parkour, Q-filter) | **yes** | M-L | after 1: a fork trained only on fortress drills; then the main with a KL to it on the fortress steps, weighted by how much better the specialist's value is | for: every lesson failure (labels 9-140x a PPO decision, 245-248, 254); against: OPSD's 5 failures (a different form) |
| 4 | Privileged labels, not privileged actions: belief and future heads on the opponent's hidden state | no | M | an auxiliary head on the enemy's army, towers, tier and heroes now and in 60 / 180 s, weight 0.1, on the base and on a larger network | for: larger networks level (281/284/285); the memory must hold what was scouted; ROA-Star; against: HL-Gauss's pull on the trunk (270) |
| 5 | Race interference: measure it, then race experts | maybe | S → M | the per-race mean gradients' cosines on recorded batches; if negative, race-routed feed-forward experts copied from the current ones | for: orc slid in training (163), 236's average broke night elf, the gold mask may cost orc while it lifts human's lumber; against: the wider feed-forward (284) level |
| 6 | Population-based training of the shaping and anchor weights | no | M-L | two mains on the GPU, the loser copies the winner every ~5M steps by their head-to-head | for: shaping a narrow peak (0.25: -99, 1.0: -74); against: selection on noise, half the data a member |
| 7 | Jump-start from the AI's development, the takeover minute receding | no | S | late starts with the learner on the AI's captured side, minute 14 down to 4 as it wins | for: long games lost out-developed; against: people's (167) and early (277) states level |
| 8 | Sequential bursts | no | S | stop-and-extend rules on the paired burst | for: most verdicts within ±25; no rating gain by itself |

**Suggested order.** Between runs: idea 1's probe (~1 h of games, no training) and idea 5's measurement (hours, CPU or a GPU gap). Then idea 2 as a fork (cheap; it does not depend on 1), and idea 1's fork in the same burst if the probe passes. Idea 3 follows 1. Idea 4 pairs with the larger networks once burst-286 is in. Ideas 6-8 are slot fillers.

---

## 1. Fortress drills with a reverse curriculum **(bold)**

**Papers.** Florensa, Held, Wulfmeier, Zhang, Abbeel, [*Reverse Curriculum Generation for Reinforcement Learning*](https://arxiv.org/abs/1707.05300) (CoRL 2017). Zhuang, Fu, et al., [*Robot Parkour Learning*](https://arxiv.org/abs/2309.05665) (CoRL 2023, oral). Rudin, Hoeller, Reist, Hutter, [*Learning to Walk in Minutes Using Massively Parallel Deep RL*](https://arxiv.org/abs/2109.11978) (CoRL 2021). Resnick et al., [*Backplay*](https://arxiv.org/abs/1807.06919) (2018). Liu et al., [*From Motor Control to Team Play in Simulated Humanoid Football*](https://arxiv.org/abs/2105.12196) (Science Robotics 2022).

**What they did and found.**
* **Florensa et al.** For goal tasks with a sparse reward, training starts next to the goal. New starts are generated further back, keeping those of intermediate difficulty (success between 0.1 and 0.9). The agent learns from the goal outward, and this solved navigation and fine manipulation tasks that plain RL did not.
* **Backplay** does the same from the end of one demonstration. In Pommerman it learned where model-free RL failed and beat the demonstrator.
* **Parkour.** Each skill was trained first with *soft* obstacles: the robot can pass through them at a penalty, and an automatic curriculum moves the difficulty ±0.05 an episode. Then come hard obstacles. Without the soft phase, climb and leap reached **0%** success. With it they reached **95%** and **82%**.
* **legged_gym.** Every robot has a terrain level. It moves up when it walks past the border and down when it falls short, separately per terrain type.
* **Football.** Four drills (follow, dribble, shoot, kick to a target), 2.5-5×10⁹ steps each, before the game itself.

**Why here.** The undead fortress is the largest room the loss analysis found: human, orc and night elf score 0.057 / 0.249 / 0.279 against undead head to head, which is ~+40 rating if the three cells reached 0.5 ([loss analysis 2](loss-analysis-2026-11-28.md)). The undead ends with 4+ nerubian towers in 94% of those games. Against 4+ the attacker scores 0.02 / 0.21 / 0.27, and siege units appear in 0 of 2,981 human games, 0.8% of orc games and 0.2% of night elf games. This is the parkour case. Every attack on the fortress collides with the towers, so the gradient says "don't attack" and never "attack with siege", because siege is never there. The fortress probe asked whether a plan gets the policy there. It does not: it makes ~1 siege unit of 5-8 planned. The probe never asked the question a reverse curriculum asks first: **with the siege already on the field, does the policy break the fortress in this engine?** The loss analysis' item 4 (late starts at the fortress, not built) would start at the fortress without the means, and exploration would still have to find a 5-minute tech chain from a dead end. A reverse curriculum starts with the means present and moves the start back along the chain, one link at a time.

**What we would build.** A drill family beside the scenarios (`fullgame/scenarios.py` with `late.py`'s machinery): `--drills fortress --drill-share S`.
* **Source states.** Captured states (`--late-capture`, minutes 10-16) where one side is undead with 4+ nerubian towers within 1,500 of its hall and the other side is human, orc or night elf. These are self-play captures. If the pools hold too few, capture from head-to-head burst games.
* **Stages.** The attacker's side is edited with `Place` (unit, place, hit points per mille), as the late starts already do:

  | stage | the attacker gets | the undead's towers |
  |---|---|---|
  | S0 (soft) | 4-6 siege units beside its army (human mortar teams, orc demolishers, night elf glaive throwers; the probe's plans' units) | at 50% hit points |
  | S1 | as S0 | full |
  | S2 | the siege building and its tier done, +600 gold +300 lumber, no siege units | full |
  | S3 | the tier-2 hall only, resources as captured | full |
  | S4 | the captured state unchanged (loss analysis item 4) | full |

* **Promotion,** as in legged_gym, per (attacker race, stage): over the last 30 drill games, a score above 0.55 moves that race's share to the next, harder stage (S0 → S4), and a score below 0.2 moves it back to the easier one.
* **Opponent and objective.** The opponent is the current policy as undead (it learns to defend against siege too), with a share against league snapshots. No labels, no reward change, no target (z = 0), so what pays is learned by the policy we judge. Drill games are training games like late starts (same shaping).
* **Rows:** `drill_stage`, siege units made and alive at the end, towers killed.
* **Size:** ~300 lines with tests. The probe reuses `probe.py`'s burst mode (`burst_prep.py --probe-plans`, `ops.py probe`) with a drill cell kind.

**Cost.** The probe: ~1 h of games, no training. Cells S0 and S1 for the three attacker races, ~60 games each with the siege and ~60 without. Then one fork at a 10% drill share. At ~400 training games per million steps (277: 3,504 at 9.0M) that is ~1,100 drill games in 27M, ~120 per race and stage. Plus a burst. No extra GPU.

**How to judge.**
* **The probe** decides whether to train at all. If S1 with the siege does not beat S1 without it by 2 SE in at least one race, siege does not break the fortress with this policy's control. The line then stops before any training, with the answer the plan probe could not give.
* **The fork** is judged on: the drill stage reached per race (does S3/S4 rise?); the head-to-head cells against undead in the burst; the rating against the base (control: the base, and 281's EMA, the null fork); insane by race (the undead side may change its own play).

**Risk.**
* Siege units may die to ghouls before they fire. S0 shows that within the hour.
* Placed units in a captured state may misbehave. The late starts already place whole armies and bases.
* The main may learn S0-S1 without ever connecting them to the chain from tier 1 (the probe's "1 siege unit"). Then idea 3 is the route.
* A 10% drill share displaces other late starts (own states, 166, were kept).

**Built (2026-12-01)**: `fullgame/drills.py`, `scripts/fortress_states.py`, the probe's drill cells (`probe.parse_drills`, `burst_prep.py --probe-drills`, `ops.py probe`), `selfplay --drills fortress --drill-share S [--drill-states PATH]`; tests in `tests/unit/test_drills.py`.
* **Source states**: `runs/fullgame/fortress-states.jsonl`, 11,444 states of (2)EchoIsles from `runs/fgself-2*/late-states.jsonl` (human 3,314, orc 4,032, night elf 4,098; people's states: none with 4+ nerubian towers). Their attackers are training games' and some already hold siege units (from targets: human 12%, orc 13%, night elf 26% of the states; `fortress.siege`, so a probe control is not always siege-free); the chain is complete in 24% of the human states, 49% of the orc, 73% of the night elf, so S2 differs from S4 in the rest only. Their median banks: human 160 gold, orc 4,000, night elf 1,200.
* **Stages** as the table. S0/S1 place 4-6 mortar teams / demolishers / glaive throwers at the middle of the attacker's largest army group (often already at the fortress); S2 upgrades the main hall where the siege needs it (human keep, orc stronghold; night elf none) and places the missing chain buildings (techtree.closure: blacksmith + workshop, war mill (+ barracks), hunter's hall (+ ancient of war)) at the hand-written player's buildable spots behind the hall, +600 gold +300 lumber; S3 the tier-2 hall (night elf's too).
* **The probe** (no training; learner and box stopped as for any burst):
  ```
  python scripts/burst_prep.py burst-drills fgself-286 runs/fgself-269/averaged/ema-0000000026967686.pt \
      --probe-drills human:S0,human:S1,orc:S0,orc:S1,nightelf:S0,nightelf:S1
  setsid nohup .venv/bin/python -m warcraftsim.fullgame.evalworker --run burst-drills --games 64 --processes 16 \
      --host tora-burst --hours 1 > runs/burst-drills.log 2>&1 < /dev/null &
  python scripts/ops.py probe burst-drills
  ```
  A launch's two games: one with the siege (`probe_siege` 1), one without (the stage's towers), from the same state when it fits both games' start locations. The read-out adds the siege placed and alive at the end, the towers at the start and killed, and the bar line (S1 +2 SE in a race).
* **Training**: `--drills fortress --drill-share 0.1`: 10% of the training launches, drawn before the league's kind (so ~10% of AI and other launches alike), the opponent the league's self/past draw; untaxed, no target, the run's lessons and shaping as in a late start; the stages in the league spec, `league.json`'s `drills` (resumes and forks keep them), `train.jsonl`'s `drills/<race> stage`; rows `scenario` "drill", `drill_stage`, `drill_siege` (placed), `drill_siege_alive`, `drill_siege_made`, `drill_towers`, `drill_towers_killed`, `drill_state`. Drill rows go into no PFSP record and no balance. `scripts/box_games.sh` (RUN=...) copies the states file to the box; without it the box plays no drills.

## 2. Exploration held for a whole game **(bold)**

**Papers.** Raffin, Kober, Stulp, [*Smooth Exploration for Robotic RL*](https://arxiv.org/abs/2005.05719) (gSDE, CoRL 2021). Plappert et al., [*Parameter Space Noise for Exploration*](https://arxiv.org/abs/1706.01905) (ICLR 2018). Dabney, Ostrovski, Barreto, [*Temporally-Extended ε-Greedy Exploration*](https://arxiv.org/abs/2006.01782) (ICLR 2021). Badia et al., [*Agent57*](https://arxiv.org/abs/2003.13350) (ICML 2020).

**What they did and found.**
* **gSDE** replaces per-step independent action noise with noise that is a function of the state, whose parameters are drawn again only every n steps. Exploration became smooth enough to train directly on three real robots (a tendon-driven arm, a quadruped, an RC car) without loss of performance.
* **Parameter noise** perturbs the weights once per episode. The behaviour stays consistent through the episode, and this explored better than per-step action noise on sparse tasks.
* **Temporally extended ε-greedy** holds an exploratory action for a random duration. That alone improved exploration over a large set of domains, best with durations drawn from foraging-like distributions.
* **Agent57** keeps a family of exploration policies beside the exploiting one.

The common point: exploration has to be consistent over the time scale on which the reward is decided. Noise drawn independently at every step dithers.

**Why here.** The decisions we lack are chains over minutes: the keep (210 lumber), then a workshop, then 5-8 mortars; or a second hall, its workers, and holding it.
* **Sampling at temperature 1 explores each link on its own.** The whole chain's chance is a product of small probabilities, and a broken chain costs money and pays nothing (the probe: the plans' items made 99-100%, siege units ~1 of 5-8). There is no entropy bonus (`--ent-coef 0`); the per-step spread comes from the anchor's forward KL.
* **The only consistent per-game exploration is the targets** (75% of the learner's sides). They train a *conditioned* behaviour, and what they teach does not carry over to games without a target: `--z-share 0.25` (`fgself-180`) level, the capped army lesson level, 88-92 and 169/170 without lasting variety.
* **`--act-ema` took the raw iterate's weight noise out of the games** (100-250 rating points of play). That noise was a per-update consistent perturbation, Plappert's kind. Since then the line holds but does not climb (267 to 81M).

A per-game bias works on the no-target policy itself. Whatever pays is learned by the policy we judge.

**What we would build.** `--explore-bias P,SIGMA`.
* **Which games.** In a share P (0.5) of the learner's no-target training games, never in evaluation, draw for that side a vector b over ~7 order groups: a tier upgrade, research, a second hall, tech buildings (workshop, war mill, hunter's hall and the like), siege and air trains, a second or tavern hero, shop buys. Each b_g ~ N(0, σ²) with σ = 1 logit, fixed for the game.
* **Acting.** b_g is added to the order head's logits of the classes in group g, after the masks. The groups come from the full vocabulary's categories (`fullvocab.py`).
* **Learning.** The stored behaviour log-prob includes the bias, so PPO's per-unit ratio is π_θ / π_b. With A > 0, an action the bias made likelier pulls the policy toward it (the unclipped side, gradient ∝ r). With A < 0 and r < 1 − ε the clipped term carries no gradient: the policy already avoids it. Log the share of biased units outside the clip range.
* **Size.** About 12% of the learner's sides (0.5 of the 25% without a target). The opponent side is untouched. Rows: `explore_bias`. The bias goes into the inference sampling (`packed_act`, the native loop): a per-row group vector times a fixed [groups × classes] matrix. S-M.

**Cost.** No extra GPU (one add in sampling). One fork and a burst.

**How to judge.**
* **Training:** the biased games' win rate against the unbiased no-target games, and their tier, research and siege counts.
* **Evaluation:** the no-target policy's own development (tier 2+ share, research levels, siege units, creeps, expansions); the rating against the base; insane by race.

**Risk.**
* If development loses at today's competence, the biased games just lose (~12% of games at a lower win rate) and nothing moves. Then the rush is the best response, not an exploration failure: worth knowing too. Unlike the development rewards (213 -11, 262 0.278 h2h, 264 -74) the bias leaves the objective alone, so a losing development is not learned.
* σ too large makes nonsense (a group at +2 logits spams research). Start at σ = 1.
* Ratios far outside the clip carry no gradient. V-trace's truncated weights are the fallback.

**Built (2026-12-01): `--explore-bias P,SIGMA`** (`warcraftsim/fullgame/explore.py`, its docstring the details; tests in `tests/unit/test_explore_bias.py`). Groups: tier (keep, castle and the like), research (every `R...` code), expand (a hall at a point, a haunted gold mine), tech (the buildings past the first barracks, the race shop among them), siege_air, hero (altar heroes once the side has had one; tavern heroes always), shop (item buys). Eligible: a training game's learner side (`side`, the current network, trained), no target, no GRPO branch, no `--real-share` launch; the opponent side never. The bias rides in the packed rows' avail numbers (an available biased class holds 100 + b), so the packed widths, the CUDA graphs and the C++ loop are unchanged; the current network's calls decode it and `model.act` adds it after the masks. Logged: train.jsonl `explore/clipfrac`, `explore/clip_low`, `explore/unit_share`; episode rows `explore_bias` (null: eligible, unbiased). Needs a GPU check of the native loop before a fork.

## 3. Drill specialists, distilled with a value-gated KL **(bold)**

**Papers.** Haarnoja et al., [*Learning Agile Soccer Skills for a Bipedal Robot with Deep RL*](https://arxiv.org/abs/2304.13653) (Science Robotics 2024). Zhuang et al. 2023 (parkour, above). Nair et al., [*Overcoming Exploration in RL with Demonstrations*](https://arxiv.org/abs/1709.10089) (ICRA 2018; the Q-filter). Liu et al. 2022 (football, above). Teh et al., [*Distral*](https://arxiv.org/abs/1707.04175) (NeurIPS 2017). Lee et al., [*Learning Quadrupedal Locomotion over Challenging Terrain*](https://arxiv.org/abs/2010.11251) (Science Robotics 2020; teacher-student).

**What they did and found.**
* **Soccer.** Skills (get up, score) were trained alone. Then one agent trained by self-play with a KL toward whichever skill applies in the state: upright → the scoring skill, fallen → the get-up skill. Each skill's weight λ is adapted by gradient descent on λ(E[Q] − threshold), clipped to [0, 1]. Below the threshold the agent "effectively performs behavioral cloning to the soccer skill". Above it, it "learns using pure RL", and the distillation stops once performance passes a threshold. Without the skill regularisation the agents found the leg-knock optimum, or with shaping "only learned to get up and stand still". The self-play opponents were the first quarter of the snapshots; self-play against all snapshots "led to unstable learning".
* **Parkour.** Five specialists were trained by RL with privileged terrain information, then DAgger: the student acts, the specialist that matches the obstacle labels. The student reached 86 / 80 / 100 / 73 / 100% (climb, leap, crawl, tilt, run) against the specialists' 95 / 82 / 100 / 100 / 100%. RL from the student's own inputs reached 0% on climb, leap and tilt.
* **Q-filter.** The cloning loss applies only where the critic rates the demonstrator's action above the policy's own, so the policy can pass a suboptimal teacher.
* **Football.** The drill experts were distilled into priors, and the KL to their mixture had PBT-tuned weights.

**Why here.** Our lessons are this recipe's distillation step without its two safeguards. Each lesson failure matches one of the missing ones.
* **The teacher was a script, not a competent policy of the same network.** Labels on orders the policy gives at log p ~ -7 weighed 9-140x a PPO decision (the saturation lesson, 159/160: -17.6). Place losses pulled every attack-move to camp cells (246-248). Uncapped, a lesson took the army over (245: 0.10 against insane); capped, it faded (257).
* **The weight was fixed, not gated on whether the teacher does better here.** Expansions were taught in the minutes the AI attacks (254: insane 0.86 → 0.41-0.66).

A specialist forked from the base is the same network trained by RL on one drill. Its KL to the main is small where the two agree, and its own value says where it does better. The queue already holds "style specialists ... distillation behind a style token" (2026-11-17), and the log's 2026-10-21 note says "a soup of specialists that differ (each trained on one scenario family) remains untried". This is the recipe for both.

**What we would build.**
* **Specialists.** Forks of the base with `--drills fortress --drill-share 1.0` (idea 1's stages, all three attacker races in one run), ~10-20M steps, until the drill score stops rising. Later others: a creep drill (the hero and army by the main's two small camps at minutes 2-6, where people's heroes reach level 2.4-2.6 by minute 6 and ours stay at 1-2: [creeping analysis](creeping-analysis-2026-11-29.md)) and an anti-air drill for undead against the night elf AI's air.
* **Distillation into the main,** on the existing second anchor (`--ref2 SPEC --ref2-kl W --ref2-kl-mode forward-acting`) with two additions:
  * A **gate** per step: g(s) = clip((V_spec(s) − V_main(s)) / τ, 0, 1). It applies on drill steps and on no-target steps whose summary inputs show the drill's situation (enemy undead, 4+ known towers), and is 0 elsewhere. The specialist's value comes from the forward the ref2 path already runs.
  * **W adapts** as in Haarnoja: W ← clip(W − η·(main's drill score − specialist's), 0, W_max). The pull turns itself off once the main does as well.
* **Size:** ~150 lines on the ref2 path, plus idea 1's drill code.

**Cost.** One specialist run (~1-2 h), the main's fork (2.5 h) and a burst. GPU: the ref2 forward on the gated steps only (a few %).

**How to judge.**
* The specialist must beat the base in its drill by 2 SE, or the line stops.
* Then: the main's drill score against the specialist's; the head-to-head cells against undead; the rating against the base; insane by race.
* The KL to the specialist on steps outside the gate should stay ~0, which shows the gate works.

**Risk.**
* The specialist may not find siege even from S0 (idea 1's probe will have said so).
* Two networks' values on the same state are not on one scale. Both are trained on the same returns; calibrate τ on drill outcomes.
* Self-distillation with privileged information (OPSD, `fgself-112`, `119` and three more) gave nothing. It is a different form: the same network's privileged-view actions, a fixed weight, and a privileged path that "barely learns in an hour". Here the teacher is trained apart until it wins its drill.

## 4. Privileged labels, not privileged actions: belief and future heads

**Papers.** Ji, Mun, Kim, Hwangbo, [*Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion*](https://arxiv.org/abs/2202.05481) (RA-L 2022). Kumar, Fu, Pathak, Malik, [*RMA: Rapid Motor Adaptation*](https://arxiv.org/abs/2107.04034) (RSS 2021). Hu, Springer, Rybkin, Jayaraman, [*Privileged Sensing Scaffolds RL*](https://arxiv.org/abs/2405.14853) (ICLR 2024). Baisero, Amato, [*Unbiased Asymmetric RL under Partial Observability*](https://arxiv.org/abs/2105.11674) (AAMAS 2022). Wang, Javali, Bortkiewicz, Trzciński, Eysenbach, [*1000 Layer Networks for Self-Supervised RL*](https://arxiv.org/abs/2503.14858) (NeurIPS 2025, oral). ROA-Star's opponent model ([Huang et al., NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/file/94796017d01c5a171bdac520c199d9ed-Paper-Conference.pdf)).

**What they did and found.**
* **Ji et al.** An estimator trained by supervised loss on simulator-only quantities (body velocity, foot height, contact probability), at the same time as the policy and feeding it. The robot ran 3.75 m/s on flat ground and 3.54 m/s on a slippery plate (friction 0.22).
* **RMA.** First a policy given the privileged environment factors as a latent, then a module that regresses that latent from the recent history.
* **Scaffolder** gives privileged sensors to the training-only parts (critic, world model, reward estimator, exploration policy), never to the deployed policy. It "frequently performs comparably" to policies that have the privileged sensors at test time.
* **Baisero and Amato.** A critic of the state alone is biased under partial observability; one of the history and the state is not.
* **Wang et al.** Depth up to 1,024 layers gave 2-50x on goal reaching under a self-supervised (contrastive) objective, with jumps at critical depths. It needed residual connections, LayerNorm and Swish.
* **ROA-Star.** The opponent model raised the main's win rate against one fixed strategy from 22% to 52%.

**Why here.** Two facts.
1. **Larger networks are level.** Feed-forward 1,536 1,906, d 384 1,900, the null fork 1,908 (±20) against 269's EMA, and 14 layers at h2h 0.452 at 8.3M. The policy's gradient carries little per update (noise scale ~31,000 steps against a minibatch of 256), so new capacity has little to fit. In Wang et al. depth paid under a dense self-supervised loss.
2. **The memory has to carry what was scouted** (the towers, the AI's air, its tier) for minutes. The memory is a minGRU on the player token, trained only through the policy's and the value's gradients.

Our privileged information has gone two ways so far: 23 numbers into the value (kept since `fgself-20`) and privileged actions (OPSD: 5 attempts, no gain). Robotics' working use is the third way: privileged **labels** for an estimator inside the trunk.

**What we would build.** `--belief-heads 1`.
* **The head:** a small MLP from the context c to ~40 numbers of the opponent's hidden state. Labels come from the harness's privileged view (OPSD's code already gives the learner every enemy unit): enemy workers, army by role (melee, ranged, air, siege, caster), towers by kind, tier, heroes and their levels, research levels, gold and lumber.
* **When:** now (belief), and at +60 s and +180 s (future). The actor attaches the future labels when the chunk's future is known, holding chunks ~3 min.
* **Loss:** MSE on normalised targets (or cross-entropy over count bins), weight 0.05-0.2, after a warm-up in which only the head learns.
* **A second step,** only if the first helps:
  * The head's outputs as inputs to the order head (Ji, RMA).
  * The full label set as the value's privileged block, replacing the 23 numbers (Baisero's history-and-state critic).

**Cost.** M (3-4 days). GPU: a small head (<1%). CPU: the actor holds ~3 min of chunks for 128 games.

**Built (2026-12-01): `--belief W` (the "now" step).** The labels were already in every step: the privileged block the value reads (`features.PRIV`, 23 numbers). The head (`model.FullGameNet.belief_head`, an MLP d → d → 14 on the context g after the memory) predicts its hidden part (`features.BELIEF_SLICES`: the opponent's gold, lumber, food used and cap, upkeep; its side's workers, army, buildings, heroes, their levels, the army's hit points and maximum, its centre) by mean squared error over the steps with units. The trunk gets `--belief-trunk` (default 0.1) of the head's gradient, 0 for `--belief-warmup` updates (default 100) at each launch (a buffer, so the CUDA graphs keep it). Every network the run loads gets the head (`model.adapt_config`; new weights, Adam's state from zero by name); the games never read it. train.jsonl: `belief/loss`, `belief/ev` (explained variance in the batch). No actor change. The future labels (+60/+180 s) would need chunks held ~3 min: only if the "now" step shows a gain. Tests: `tests/unit/test_belief.py`. HL-Gauss's lesson (270: the head's pull on the trunk x5): the trunk's share is its own knob, and `grad_norm` (0.14 in 288) and `loss/kl` (~0.0008-0.0010) are the alarms.

**How to judge.**
* The explained variance of each label on held-out games (towers known against actual; the AI's air count 60 s ahead).
* The policy term's noise scale (`--noise-scale`) and the KL drift.
* The rating against the base, in two forks in one burst: the base, and the larger network (285's d 384 or 286's 14 layers, by burst-286's outcome).

**Risk.**
* The auxiliary loss pulls on the trunk, as HL-Gauss's sharpened head did (gradient norm x5, -107). Keep its weight small and log its share of the trunk's gradient.
* Knowing the enemy's army is not reacting to it. Alone this may only make the larger network as good as the small one.

## 5. Race interference: measure it, then race experts

**Papers.** Yu et al., [*Gradient Surgery for Multi-Task Learning*](https://arxiv.org/abs/2001.06782) (PCGrad, NeurIPS 2020). Hendawy, Peters, D'Eramo, [*Multi-Task RL with Mixture of Orthogonal Experts*](https://arxiv.org/abs/2311.11385) (MOORE, ICLR 2024). Obando-Ceron et al., [*Mixtures of Experts Unlock Parameter Scaling for Deep RL*](https://arxiv.org/abs/2402.08609) (ICML 2024).

**What they did and found.**
* **PCGrad.** On Meta-World (10 and 50 manipulation tasks in one network), conflicting task gradients were the main obstacle. Projecting out each task gradient's conflicting component gave a >30% absolute gain in multi-task RL.
* **MOORE.** Experts kept orthogonal by Gram-Schmidt set a new state of the art on MT10 and MT50.
* **Soft MoE.** In value-based RL the score rises with the number of experts, where dense growth "often hurts".

**Why here.** One network plays 16 matchups whose strategies differ (the race-strategy table). There are signs of interference:
* `fgself-163`'s orc slid in training while head to head hid it (audit 19).
* 236's average broke night elf.
* The gold-mine mask doubled human's lumber (and human beat orc 0.75 in burst-271), while it may cost orc (0.54 → 0.31 against insane in its games without late starts).

A change that lifts one race and lowers another reads level in a pooled rating. The wider feed-forward (284) adds shared capacity, not separated capacity.

**What we would build.**
* **First a measurement.** About 100k recorded steps per own race; the mean policy gradient per race on the transformer layers (the `--noise-terms` meter splits the gradient by loss term; split it by race instead); the cosines between races and each race's share of the update. The noise floor comes from the same race's data split in halves.
* **Race experts,** if the cosines are clearly negative (say < -0.1 above the floor). Each layer's feed-forward copied 4 times and routed by own race (all of a side's tokens use its race's expert). Each copy starts as the current feed-forward, so outputs are equal at the start (`grow_model.py`'s machinery), with Adam's state copied. Inference sorts or masks rows by race.
* **Otherwise PCGrad** over race groups in the update.

**Cost.** The measurement: S (hours). The experts: M. Feed-forward weights x4 (2.9M → 11.8M): memory as 285's 15M network.

**How to judge.** Per-race ratings in the burst, head to head by race cell, insane by race, the pooled rating.

**Risk.** With a noise scale of ~31,000, the per-race mean gradients may sit at the noise floor. Then there is nothing to fix, and the measurement says so cheaply. Experts give each race a quarter of the data per expert weight.

## 6. Population-based training of the shaping and anchor weights

**Papers.** Petrenko et al., [*DexPBT*](https://arxiv.org/abs/2305.12127) (RSS 2023). Liu et al. 2022 (football, above). Jaderberg et al., [*Human-level performance in 3D multiplayer games with population-based RL*](https://arxiv.org/abs/1807.01281) (Science 2019; internal reward weights by PBT).

**What they did and found.**
* **Football:** populations of 16, 8×10¹⁰ steps (six weeks). PBT tuned the shaping coefficients, the discounts, the drill priors' mixture weights and the regularisation weight. Without the shaping the agents could not get up; without the drill priors they learned "degenerate movement skills".
* **DexPBT:** decentralised PBT on hand-arm tasks (regrasping, throwing, reorientation) "significantly outperforms" end-to-end learning by one agent.
* **Capture the flag:** PBT tuned the agents' internal rewards on game events.

**Why here.** The dense reward is our strongest lever, and it is a narrow peak: shaping 0.25 -99, 1.0 -74, net worth h2h 0.278, research value -11. For the anchor, ref-kl 0 was worse and 0.01 was kept. Each was judged as a fixed value at 27M. What a growing policy wants may change over time (developing loses today and may win later). PBT finds schedules, not points.

**What we would build.** `--pbt 2`:
* A second main learner, with the exploiter path as the template (its own weights, Adam and act-EMA, and its own hyperparameters). Each gets half the main's games.
* Every ~5M steps, compare the two by their head-to-head games (they meet in self-play) and against the AI. The loser copies the winner's weights, Adam and EMA, and perturbs shaping, ref-kl and lr by x0.8 or x1.25. Both join the league as usual.

**Cost.** M to build. L in time: each member gets half the data, so judge at 54M (27M each).

**How to judge.** The winning member's EMA against the base in a burst; the hyperparameters' path.

**Risk.** Selection on noise. 300 head-to-head games give ±0.029 (~20 points), and two members differ by less than that at 5M, so with two members PBT is a random walk on the hyperparameters. DexPBT and football ran 8-16 members for 10⁹-10¹¹ steps; we can afford 2 for 2.7×10⁷. Low expected gain. It is listed because it is robotics' answer to a narrow peak.

## 7. Jump-start from the AI's development

**Papers.** Uchendu et al., [*Jump-Start Reinforcement Learning*](https://arxiv.org/abs/2204.02372) (ICML 2023). Resnick et al. 2018 (Backplay, above).

**What they did and found.** A fixed guide (a script, an earlier policy or a person) plays the first h steps and the learner plays the rest. h shrinks as the learner succeeds. This takes the sample complexity of exploration from exponential in the horizon to polynomial, shown on simulated robot tasks.

**Why here.** Long games are lost out-developed: past 20 minutes the policy wins 0.25 against insane, and in those losses the AI has ~3 heroes, tier ~3, 16.6 research levels and ~17 creeps killed ([weakness analysis](weakness-analysis-2026-11-28.md)). Our late starts put the learner in states at a fixed minute: its own (166, kept), people's (167, level), lost positions (230, level) and people's early ones (277, level). The insane AI is a guide that develops, and the late-state pools of AI games hold its side. JSRL's one addition is the receding minute.

**What we would build.** `--late-guide ai`: late starts from AI-game captures with the learner on the AI's captured side (the opponent: the current policy, or the AI). The capture minute moves from 14 down to 4 as the learner's win rate from those starts passes 0.6. S, if `late.py` can swap the sides (to check).

**How to judge.** Wins past 20 minutes against insane; research, tier and heroes in evaluation; the rating.

**Risk.** The AI's side was built at its double income, so the learner inherits an economy it never makes itself. People's states, the closest test so far, were level twice. Low expected gain.

## 8. Sequential bursts

**Paper.** Snyder et al., [*Is Your Imitation Learning Policy Better than Mine? Policy Comparison with Near-Optimal Stopping*](https://arxiv.org/abs/2503.10966) (STEP, RSS 2025).

**What they did and found.** A sequential test for comparing two robot policies on success or failure. It needed up to 40% fewer trials than batch tests at the same error rates. The authors stress that small gaps need "significantly more trials than are standard".

**Why here.** Most verdicts land within ±25 (a burst: ~700 games in ~50 min, ±20 a policy). The best line climbed +30-60 in a week in steps smaller than one burst can prove (the 2026-11-27 correction). A burst gives every policy the same hour. Stopping a candidate early when it is clearly below (h2h < 0.40 after 150 games) and extending one that sits at +15-30 spends the games where the decision is open.

**What we would build.** `ops.py burst --sequential`: after each ~100 games, a mixture sequential test on the candidate-versus-base head-to-head and the rating difference, with stop and extend rules. S.

**Risk.** Optional stopping biases the reported numbers. Report the fixed-sample estimate; use the sequential rule only to keep or stop.

---

## Ideas that look attractive but the evidence here argues against

* **A privileged teacher that acts** (Chen et al., [*Learning by Cheating*](https://arxiv.org/abs/1912.12294), CoRL 2019; RMA's and Lee et al.'s teachers; Suphx's oracle guiding, [Li et al. 2020](https://arxiv.org/abs/2003.13590)). Self-distillation from the privileged view (OPSD) gave nothing in five attempts; its KL stayed ~0.004 because the privileged path barely learned. The robotics form trains the teacher apart to convergence first. Suphx then drops the privileged inputs out gradually, and notes that plain distillation fails because a student "struggles to mimic a far stronger oracle". The losses are not about hidden information either: the fortress is visible once scouted (the summary inputs, 274: level), and the AI's development is lost by not developing. Idea 4 uses the privileged view the way robotics does successfully.
* **Leader-follower aggregation** ([SAPG](https://arxiv.org/abs/2407.20230), ICML 2024: followers explore, the leader learns from their data off-policy). Our followers would be the target games, which are 75% of the learner's sides. But more on-policy no-target data did not help (`--z-share 0.25`, 180: level), so importing target data off-policy is unlikely to. And ratios over 20-96 units a step make the importance weights extreme.
* **Plasticity and churn fixes** (C-CHAIN, [Tang et al., ICML 2025](https://arxiv.org/abs/2506.00592); [*No Representation, No Trust*](https://arxiv.org/abs/2405.00662), NeurIPS 2024; ReDo, resets; SimbaV2's normalisation). Taking the iterate's noise out of the games held the level without a climb (267 to 81M). Fresh capacity (a grown feed-forward, d 384) was level. Juliani and Ash found intermittent resets fail in on-policy PPO. The cheap check (dead units and feature rank, the last note's idea 8) still stands; it is not a lead.
* **World models and planning** ([DreamerV3](https://arxiv.org/abs/2301.04104), Nature 2025; [TD-MPC2](https://arxiv.org/abs/2310.16828), ICLR 2024; Scaffolder's model-based form). These need a learned model of up to 160 fogged entities on one GPU. Real-game branches do not replay exactly (GRPO, 96/97).
* **Diffusion or flow policies and action chunking** ([Diffusion Policy](https://arxiv.org/abs/2303.04137), RSS 2023; [ACT](https://arxiv.org/abs/2304.13705); [Q-chunking](https://arxiv.org/abs/2507.07969), NeurIPS 2025). They are built for multimodal continuous actions learned from offline data. Our heads are categorical (already multimodal). The game's orders already persist (a build, a queue, an attack-move), and repeating them was harmful (order-mask bit 8). Idea 2 takes the one transferable part: consistency over time.
* **Steering a frozen policy through its latent, or picking skills online** ([DSRL](https://arxiv.org/abs/2506.15799), CoRL 2025; robot table tennis, [D'Ambrosio et al. 2024](https://arxiv.org/abs/2408.03906): 13 of 29 matches, 100% against beginners, 55% intermediate, 0 advanced). Our latent is the target z. Fixed plans gained +0.05-0.10 in the probe, target play wins 0.57 against 0.64-0.98 without one, and a picker overfit on today's samples (2026-11-26). Competent skills come first (idea 3).
* **RL fine-tuning of large pretrained policies** ([RLPD](https://arxiv.org/abs/2302.02948), [Cal-QL](https://arxiv.org/abs/2303.05479), [PA-RL](https://arxiv.org/abs/2412.06685): OpenVLA 40% → 70% in 40 minutes; [Policy Decorator](https://arxiv.org/abs/2412.13630), ICLR 2025; π*0.6's RECAP, [Physical Intelligence 2025](https://arxiv.org/abs/2511.14759): throughput x2 on the hardest tasks). These are built for little data and off-policy critics over one action. We train on-policy at ~3,000 steps a second, and people's data is small and played passively (95 Echo Isles games; the human-clone anchors 215/216 not kept; people's states 167/277 level). RECAP conditions on a binarised advantage and asks for the good one at run time, close to the classifier-free guidance toward targets (`fgself-106`) that won 50% against 91%. A frozen base with a residual only caps change; act-EMA already stops the fall-back.
* **Off-policy RL at scale** ([FastTD3](https://arxiv.org/abs/2505.22642), PQN). It needs a Q over the joint orders of up to 96 units, and our GPU is already the limit.
* **Rewards written or judged by a language model** ([Eureka](https://arxiv.org/abs/2310.12931), ICLR 2024: better than expert rewards on 83% of 29 tasks; [Motif](https://arxiv.org/abs/2310.00166), ICLR 2024). Every reward that asked for development lost: research value -11 (213), net worth 0.278 h2h (262), twice the shaping -74 (264), hero experience -69/-83 (242/248). Each candidate costs a 2.5 h run and a burst, against Eureka's many parallel GPU simulations an iteration.
* **Action-dependent baselines for many units acting at once** ([Wu et al., ICLR 2018](https://arxiv.org/abs/1803.07246)). [Tucker et al. (ICML 2018)](https://arxiv.org/abs/1802.10031) traced the reported gains to implementation details and found that the state term dominates the variance.
* **Domain randomisation across maps** ([ADR](https://arxiv.org/abs/1910.07113)). The map pool cost Echo Isles strength (178). Randomisation belongs inside drills (idea 1's tower hit points).

## Sources

Drills, curricula, distillation: [Florensa et al. 2017](https://arxiv.org/abs/1707.05300) · [Backplay](https://arxiv.org/abs/1807.06919) · [Robot Parkour Learning](https://arxiv.org/abs/2309.05665) ([project](https://robot-parkour.github.io)) · [Learning to Walk in Minutes](https://arxiv.org/abs/2109.11978) ([legged_gym](https://leggedrobotics.github.io/legged_gym)) · [Haarnoja et al. 2024](https://arxiv.org/abs/2304.13653) · [Liu et al. 2022](https://arxiv.org/abs/2105.12196) · [Nair et al. 2018](https://arxiv.org/abs/1709.10089) · [Distral](https://arxiv.org/abs/1707.04175) · [Lee et al. 2020](https://arxiv.org/abs/2010.11251) · [JSRL](https://arxiv.org/abs/2204.02372).

Exploration: [gSDE](https://arxiv.org/abs/2005.05719) · [Parameter space noise](https://arxiv.org/abs/1706.01905) · [Temporally-extended ε-greedy](https://arxiv.org/abs/2006.01782) · [Agent57](https://arxiv.org/abs/2003.13350).

Privileged information and estimators: [Ji et al. 2022](https://arxiv.org/abs/2202.05481) · [RMA](https://arxiv.org/abs/2107.04034) · [Scaffolder](https://arxiv.org/abs/2405.14853) · [Baisero and Amato 2022](https://arxiv.org/abs/2105.11674) · [Learning by Cheating](https://arxiv.org/abs/1912.12294) · [Suphx](https://arxiv.org/abs/2003.13590) · [ROA-Star](https://papers.neurips.cc/paper_files/paper/2023/file/94796017d01c5a171bdac520c199d9ed-Paper-Conference.pdf).

Scale and multi-task: [1000 Layer Networks](https://arxiv.org/abs/2503.14858) · [PCGrad](https://arxiv.org/abs/2001.06782) · [MOORE](https://arxiv.org/abs/2311.11385) · [MoEs for deep RL](https://arxiv.org/abs/2402.08609).

Populations: [DexPBT](https://arxiv.org/abs/2305.12127) · [Capture the flag (FTW)](https://arxiv.org/abs/1807.01281).

Evaluation: [STEP](https://arxiv.org/abs/2503.10966) ([project](https://tri-ml.github.io/step)).

Argued against: [SAPG](https://arxiv.org/abs/2407.20230) · [C-CHAIN](https://arxiv.org/abs/2506.00592) · [No Representation, No Trust](https://arxiv.org/abs/2405.00662) · [DreamerV3](https://arxiv.org/abs/2301.04104) · [TD-MPC2](https://arxiv.org/abs/2310.16828) · [Diffusion Policy](https://arxiv.org/abs/2303.04137) · [ACT](https://arxiv.org/abs/2304.13705) · [Q-chunking](https://arxiv.org/abs/2507.07969) · [DSRL](https://arxiv.org/abs/2506.15799) · [Robot table tennis](https://arxiv.org/abs/2408.03906) · [RLPD](https://arxiv.org/abs/2302.02948) · [Cal-QL](https://arxiv.org/abs/2303.05479) · [PA-RL](https://arxiv.org/abs/2412.06685) · [Policy Decorator](https://arxiv.org/abs/2412.13630) · [π*0.6](https://arxiv.org/abs/2511.14759) · [FastTD3](https://arxiv.org/abs/2505.22642) · [Eureka](https://arxiv.org/abs/2310.12931) · [Motif](https://arxiv.org/abs/2310.00166) · [Wu et al. 2018](https://arxiv.org/abs/1803.07246) · [Tucker et al. 2018](https://arxiv.org/abs/1802.10031) · [ADR](https://arxiv.org/abs/1910.07113).
