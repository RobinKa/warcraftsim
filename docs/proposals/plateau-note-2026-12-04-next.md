# What to run next after the methodology audit (2026-12-04)

Context: the plateau note (plateau-note-2026-12-03.md) and its methodology audit. Sharp bursts now measure a
fork against the control to ~±10 Elo (1 SE). First results: act-EMA 7M 0 ±10 (burst-299); the re-judge of 296 (lr
4.5e-5) at 48 min 0.488 ±0.020 h2h, i.e. its old +17 lean was noise.

## Corrections to what I told the user

* **The training mix is not "80% against the AI".** `--ai-share` counts launches, and an agent launch plays more
  games. fgself-299's training games: the insane AI (curriculum-taxed) 43% (won 0.81), the main exploiter 26% (0.49),
  itself 18% (0.51), past snapshots 8% (0.54), fixed league members 5% (0.78). Most of the signal already comes from
  agent games, so the AI share is a weaker lever than I said. (fgself-181, ai-share 0.5, had 0.52 over 593 h2h
  games, +14 ±14, and was dropped then for a lower record against insane, the yardstick of that time.)

## The levers, with their evidence

| lever | evidence so far | cost to test | pick? |
|---|---|---|---|
| play-time rules (the hero rule) | the one gain since 11-28 (+27) | a burst | **yes: the temperature probe** |
| play-time sampling temperature | burst-temp: T 0.85 +6 ±12, T 0.7 -15 ±11 (T 0.8 made a BC agent passive on 2026-10-14) | a burst (order_temp in a checkpoint copy) | done: not kept |
| second-hero rule | mining (296-299, within the first hero): human Tinker -110 (AI) / -169 (agents); orc Tauren Chieftain -82 / -40; best-second spreads ~+20-60 | a spec feature + a burst | later: banning the worst is worth ~+2-5 pooled; forcing the best maybe +10-15 if causal |
| AI share (training mix) | 181 +14 ±14 h2h at 0.5; fgself-300 (0.5) -12 ±10 sharp | a 27M fork | done: not kept |
| target share (training mix) | 75% of AI training games have a target, the judged games none; fgself-301 (0.25) -14 ±10 sharp | a 27M fork | done: not kept |
| shaping weight | 0.25 -99, 1.0 -74: a quadratic in log weight puts the peak at ~0.52 | a fork | no: 0.5 is at the peak |
| the anchor (ref-kl to fgself-100) | 0 worse, soup anchor -26, workers-only -104, rolling worse | a fork | no |
| win-probability shaping | not built; needs per-step state logging and a model | days | to scope with the user |

## Why the temperature

The hero rule worked because the policy kept sampling bad first heroes at a fixed rate. The general form of that is
sampling noise at play time: every order is a draw, and a low-probability order is taken with its probability. A
temperature below 1 on the order head (logits / T, after which the masks; targets unchanged) plays the policy's own
preferences more consistently. The probe: `runs/fullgame/temps/291ema-order-T085.pt` and `-T07.pt` (291's EMA with
the `order_temp` buffer set; verified: the loaded networks differ from 291's EMA in that buffer only, and past-stack
slots copy buffers), specs `291ema-heropick2-T085` / `-T07` (with the hero rule). **burst-temp**: the control as the
current, both specs as evals, `--vs-share 0.6`, 2.5 h (~900 h2h games each, ~±12). The risk is passivity (the
choice of "no order" sharpens too). If a temperature gains, it is free strength at play time, and a training run can
then learn under it (its games played at that temperature).

**Outcome (burst-temp, 2.5 h, 2,362 rows).** T 0.85: 0.509 ±0.017 (1 SE) in 822 head-to-head games, +6 ±12 Elo,
level. T 0.7: 0.479 ±0.015 in 966, -15 ±11, worse. Neither turned passive (T 0.7 even won more long games against
insane, 0.74 vs 0.59 in ~34 each, with fewer workers). **No temperature kept; the line is closed.** The hero rule's
gain came from one early choice with a large measured cost, not from sampling noise in general: sharpening every order
removes useful variety as well as mistakes. Next on the GPU: burst-294s (the re-judge of vf-coef 1.0), then the
overnight fork `fgself-300` (ai-share 0.5) with a sharp budget.

## 2026-12-05: two more pre-game choices checked

**Undead's first hero** (free under best-2026-12-02; `scripts/levers/undead_first_hero.py`, training rows of 291-300,
9,380 undead sides; residuals within own race x opponent race x kind, Elo-equivalent ± 1 SE):

| against | Death Knight | Lich | Dreadlord | Crypt Lord |
|---|---|---|---|---|
| human (AI / agents) | -44 / -62 | +42 / +95 | +68 / +30 | +65 / +65 |
| orc | +32 / +21 | +25 / -25 | -113 / -78 | -116 / +20 |
| undead | -82 / +54 | +30 / -31 | +99 / -59 | +156 / -23 |
| night elf | -3 / +52 | +24 / -58 | +53 / -184 | -117 / -91 |

Consistent across kinds only against human (not the Death Knight) and orc (not the Dreadlord). A rule for those two
matchups would move ~60% and ~30% of their undead games by ~+60-100 Elo each: ~+5 pooled, below what a sharp burst
resolves (±10). Not probed. The second hero (mined on 2026-12-04) is smaller still. **The hero-rule line is done.**

**Target games.** The learner's training games carry a target strategy (`--z-share 0.75`) far more often than the
judged games, which play without one (`eval_z 0`). In 296-299's training rows: against the AI 75% of games had a
target (won 0.77) and 25% none (won 0.92); against agents ~45% had one. Only ~12% of all training games are the
judged mode against the AI. The per-matchup target picker was ruled out on 2026-11-26 (target play is weaker), but
the share itself is a training-mix lever of the AI share's kind: `fgself-301` = 291's EMA + `--z-share 0.25` (180 was
level at 0.25 under the old ±30 bursts), queued after burst-300 by a guarded waiter, judged by a sharp burst.
