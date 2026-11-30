# Architecture and engine notes

## Components

| Path | Role |
|---|---|
| `warcraftsim/data/mpq.py` | StormLib (ctypes). Reads the game archives and reads/writes map archives. |
| `warcraftsim/data/mapbuild.py` | Injects the harness into a stock map script, then validates it with pjass. |
| `warcraftsim/data/wgc.py` | Writes `.wgc` game configs (format: Luashine/wc3-file-formats). |
| `warcraftsim/data/terrain.py` | Parses `war3map.w3e` and `war3map.wpm`, and finds open areas. |
| `warcraftsim/data/flatmap.py` | Flat, empty maps: a stock map flattened, or resized to N×N tiles (the default scenario map). |
| `warcraftsim/data/w3i.py` | Map-info (`war3map.w3i`) reader/writer: camera bounds, border tiles, playable size, start locations. |
| `warcraftsim/data/objects.py` | SLK unit table and the unit-type vocabulary. |
| `warcraftsim/harness/w3sim.j` | In-map controller (JASS, 1.29 has no Lua). |
| `warcraftsim/protocol.py` | Observation parsing (checksummed token records, deltas) and command encoding. |
| `warcraftsim/runtime/wine.py` | Template prefix plus hard-link-cloned prefixes, one per game. |
| `warcraftsim/runtime/display.py` | One private Xvfb per game. |
| `warcraftsim/runtime/instance.py` | Process lifecycle, the TCP step protocol and IPC files in `/dev/shm`. |
| `warcraftsim/client.py`, `env.py`, `vec.py`, `scenario.py` | User-facing API. |
| `shim/` | `w3shim.dll` (clock, sync, the pass over the units, turbo, profiler) and the `w3launch.exe` injector. |
| `warcraftsim/video.py` | Replay playback to MP4: frame-stepped clock, every frame grabbed from Xvfb (XGetImage), composed and piped into ffmpeg in a thread beside the game; audio from the shim's virtual sound card (`shim/audio.c`), muxed with its latency removed. |
| `puffer/wc3_bridge.h`, `warcraftsim/puffer/` | PufferLib 5.0: C bridge environment, tasks, bridge server, trainer build, `train` orchestrator. |
| `warcraftsim/dashboard/` | Training dashboard: a standard-library HTTP server plus one self-contained page. |

## Step protocol

1. The harness timer fires every `step_seconds` of game time.
2. The harness writes the observation with `PreloadGenStart`, then `Preload(token)`×N, then `PreloadGenEnd("w3sim\\obs.txt")`. The shim hooks `Preload`/`PreloadGenEnd` (`shim/obs.c`) and keeps the tokens in memory instead of checking the disk per token and writing a file.
   * The units are the shim's part (`shim/units.c`). The harness hands it each unit's handle id (`ForGroup` over all units, a call of the mailbox native per unit with the negated id), and the shim makes the native calls itself: it drops units that are gone or were reported dead, counts the living ones for the result, and keeps the records of those that changed, which go into the observation where the harness used to write them.
   * The natives are plain cdecl functions in the executable: handles and integers by value, a real returned as its bits in `eax`, and "handles" like `UNIT_TYPE_HERO` are the integers themselves. The game registers each with `push signature; push name; push function; call`, so the shim finds them by name (the first registration of a name is the real function; a second table registers every name with one stub).
   * In JASS this was three passes with ~35 native calls and a few hundred instructions per unit: 9-13 ms a step with 150 units and 32 games running, against 4 now (4.0 and 1.5 ms on an idle machine).
   * `W3SIM_UNITS=0` leaves it all to the harness (also what happens without the shim or with a native missing); `W3SIM_UNITS=2` has the harness write the records and the shim check each against its own. An integration test plays a game with the harness's pass and its replay with the shim's and compares every field of every unit and player on every step.
3. The harness calls `GetPlayerTechMaxAllowed(Player(PLAYER_NEUTRAL_PASSIVE), 1048575)`. The shim hooks that native (`shim/sync.c`): it freezes the virtual clock, sends `OBS n len` followed by the tokens, then blocks on the socket.
4. Python parses and merges the observation and answers `GO [speed=..] [turbo=..] [frame=..] [capture=..] A n v1 .. vn` with the encoded commands.
5. The native returns n; the harness reads the command integers with the same native (keys 1048577+i, answered from the `A` list) and issues the orders.

Before the mailbox, actions went through a file the harness loaded with `Preloader`. The engine compiled it as JASS on every step (~7 ms under Wine, and ~20 KB of compiler memory that was never freed: "Not enough memory" after ~20k steps, hence game recycling). Games no longer need recycling (`recycle_steps` is a safety net at 200k steps). The `CreateFileW` hook on `act.txt` still exists as a fallback sync point.

## Things learned about the 1.29 engine (keep these in mind)

* **Preload buffer**
  * The file written by `PreloadGenEnd` records *everything* preloaded while generating, including the engine's own resource loads from other threads (sound files, occasionally a number).
  * Hence every record carries an int32 checksum, and the parser repairs or skips damaged records.
  * Never put `PreloadEnd(0.0)` in the action file: it waits for all recorded preloads (about 1 s per step).
* **JASS strings are never freed.** Observation tokens are short integers, so the set of distinct strings stays bounded.
* **Delta observations.** A unit is written only when a rolling hash of its fields changed. Removed units get `R` records, and `Snapshot()` forces a full observation. The Python side keeps the table (`merge_observation`).
* **Hidden units.** Area enumerations skip hidden units, such as workers inside a gold mine. The harness therefore tracks units that enter the map (plus an initial enumeration) itself.
* **Replays.** A replay stores the map as `..\w3sim\map.w3x` and resolves it from `Documents\Warcraft III`, so each instance links `Documents\Warcraft III\w3sim` to `C:\w3sim`. Playback runs the harness again (it writes observations and syncs), which is how `play_replay` feeds back the command log.
* **Replays of stock-map games** ([human replays](human-replays.md)). A replay finds its map only with the replay's checksums (a modified map: rewrite them into the replay). Actions name units by object ids (a slot and the count of objects made before, at `+0xc`/`+0x10` of every engine object), so a script that makes any object (a trigger, a timer's handler, an event's data each time it fires) gives every later unit another id, and the replay's orders reach nobody. The observing harness makes its objects at once, and the replay's ids are shifted by their count.
* **Resets.** `RestartGame(false)` called by the harness reloads the map inside the running `.wgc` game: the loading screen runs again, and the new game has the same slots and a fresh built-in AI. (Earlier notes here said it drops a `.wgc` game back to the main menu; re-tested, it does not.) `ChangeLevel` and `LoadGame` were not re-tested.
  * Melee restarts use it by default (`GameSetup.engine_restart`). A reload takes 1.0 s on the duel maps, against about 4 s for a new launch; over 20 reloads in one process the time stayed the same and memory grew by about 1 MB per reload. With 32 games running it takes 4-5 s (and costs 1.4 s of CPU; 2.1 s before the loading screen was drawn in the game's thread: `GameSetup.render_threads`, `d3d_thread`).
  * What made reloads slow, and no longer does:
    * **Map object data** (`w3u`, `w3q`, `w3a`) is applied change by change at every load: the rush rules took 2 s (every modified unit counts). The same values as changed copies of the game's tables (`Units\UnitBalance.slk`, `UnitWeapons.slk`, `UnitData.slk`, `UpgradeData.slk`, `AbilityData.slk`) in the map cost nothing: the game reads a map's copies of its files first (`data.objects.patch_slk`, `duelmap.rules_files`).
    * **"Allow Local Files"** (registry) makes the game look in its folder for every file before its archives; under Wine each miss scans the directory. `GameSetup.local_files` is off: nothing needs it since the actions stopped coming from a file.
    * The overriding AI scripts cost nothing. Melee's preload lists (`Scripts\*Melee.pld`) cost nothing either: the shim's `Preload` hook does not pass them on.
  * The loading screen waits about two seconds of game time while drawing frames, so a slow clock during a reload makes it cost more, not less.
  * With `engine_restart=False`, melee resets use a **warm spare**: a second process with its own prefix, display and IPC directory. It loads in the background and waits frozen at game time 0 (the harness is blocked in its first sync, so it uses no CPU).
  * On `restart()` the instance then swaps process fields with the spare (`_PROCESS_ATTRS`). The retired process is shut down in the background, and the next spare loads under its name. A spare restarts in about 1 s, but every game costs a full launch, which competes for the CPU when many games run.
  * A scripted melee reset (`GameSetup.melee_reset`: remove every unit and respawn the start) takes 0.1 s, but it is **not a new game**:
    * the built-in AI does not survive it (its engine state outlives the reset, with its scripts started anew too);
    * the engine keeps counting a removed hero: the type is refused from then on and the next hero needs the second tier, although `GetPlayerTechCount`, the limits and the hero tokens read as in a new game (handing the hero to the neutral player first does not help);
    * in self-play's games between agents, research all but stopped and the food count drifted (down to -345).
  * **A pair of players per game** (`GameSetup.pairs`, duel maps, up to 5) is the fast reset that is a new game: the map has 2·pairs players, game k of a load is played by players 2k and 2k+1, and only the last game's restart reloads the map. The engine's leftovers are per player, and these players have not played.
    * Python sees players 0 and 1 in every game: the harness and the shim map the ids in observations and commands (`W3S_Pid`, `W3S_Real`).
    * The switch takes three ticks (`W3S_PairClear`, `W3S_PairMake`, `W3S_StepAgain`), as a load does. Tick 1 removes everything (units, corpses, items), regrows the trees, clears the blight and pauses the old built-in AI. Tick 2 removes what the engine made in between (a removed haunted or entangled gold mine leaves a plain one behind), then makes the map's mines and creeps and the new players' starting units and starts their AI. Tick 3 collects the units by enumeration, as after a load (`W3S_Retrack`: enter events would also have recorded the hidden mine under an entangled one), and steps at once, so the first observation is a load's.
    * The map's `config` gives every pair its own team and the two start locations to every pair; `MeleeStartingUnits` is replaced by one for the pair in play (`W3S_StartingUnits`).
    * 12 players crash the game while loading; 10 and the observer work.
  * Scenarios reset inside the game.
* **Melee AI start.** In 1.29 the melee start sends the starting workers to the mine automatically for every player. The AI is started by the map's `MeleeStartingAI`, which the harness replaces with one that skips agent slots. The AI reads its level through the native `MeleeDifficulty()`, which comes from the lobby or `.wgc`.
* **Old-format maps** use players 12-15 as the neutral players, so the harness loops over `bj_MAX_PLAYERS` (12).
* **Clock speed and Wine overhead.** Scaled waits make the game's background threads wake `speed` times as often, and under Wine every wake-up is a wineserver round trip. At 64x the wineserver cost about 0.35 cores per game; at 128x it was worse overall.
  * The default adaptive clock keeps `speed` at about 2.5x the rate the game actually reaches.
  * WineHQ stable 11.0 needed less wineserver CPU than staging 11.18. Esync made no difference.
* **Speed.** The simulation itself costs about 0.6 ms of wall time per 25 ms turn (a 25-minute AI-vs-AI game in 39 s). Per 0.25 s step:
  * the harness plus the sync cost roughly 3-6 ms;
  * serializing about 120 units cost about 3 ms in JASS (with deltas; now done by the shim, see the step protocol);
  * Python parsing costs about 0.5-1 ms.
  * Rendering is only a few frames per second.
  * A `duelrush` step (0.5 s, built-in AI on both sides) costs 14.6 ms of CPU in a game alone (68 steps/s) and 35-40 ms with 32 games running; about 8 ms of it is the harness (from steps of 0.25, 0.5 and 2 s). The game makes about 500 wineserver requests a step (its threads set and wait for events at the virtual clock's pace): a tenth of the CPU.
  * `turbo` (engine turn pacing bypass: `W3SIM_TURBO_MS`) exists but did not help at 0.25 s steps.
* **Launching.** `-graphicsapi Null` crashes 1.29. The minimum working window is 800x600 (400x300 hangs). The game must be started with a proper working directory: the launcher uses `C:\Warcraft III`, since `.wgc` map paths are relative to it.
* **WSLg.** `/tmp/.X11-unix` is read-only, so Xvfb listens only on the abstract socket. Readiness is checked in `/proc/net/unix`.
* **A WSL2 laptop as a second machine** (2026-10-17, `laptop-wsl`: Ubuntu 24.04, Ryzen 9 5900HX, RTX 3050 Ti; the [remote evaluation worker](../architecture.md#a-remote-evaluation-worker)).
  * GE-Proton's Wine runs the 32-bit game with 32-bit Unix libraries (the old WoW64): a plain Ubuntu needs them from i386 (`libc6`, Mesa's GL and EGL, X11, freetype, fontconfig, glib, gnutls, dbus, cups, krb5, mpg123, wayland). No WineHQ package and no MinGW: the shim's DLL is copied.
  * The games draw with llvmpipe (`display.SOFTWARE_GL`), never through `/dev/dxg`. The worker's inference is CUDA next to them (torch cu130, the driver's `/usr/lib/wsl/lib`).
  * A game step costs 6.97 ms of CPU there (`scripts/wine_sync_ab.py`: 4 games of the built-in AI on duelfast, fsync, no cuts, the machine otherwise idle). WSL's own cost does not show: the main machine measured 9.2 ms under WSL and 7.4 natively (with other work running).
  * Tailscale SSH holds a call open while any process it started runs, `setsid nohup ... &` too. The worker runs as a systemd user service (`systemd-run --user`; the user lingers), which returns at once and outlives the session.
  * WSL powers off from the Windows side: "Clock change detected" (the laptop slept or woke), then the Plan 9 server's "Operation canceled" and "The system will power off now!": twice in its first hour (once before any game ran), with a terminal open. It came back 5-10 minutes later each time, and the manager started the worker again.
  * Its clock can be off after a sleep: the manager measures the offset at each look and moves the rows' times when it is over 2 s.
* **Rules in a stock map** (2026-10-15). The game's unit, upgrade and ability tables (`Units\UnitBalance.slk` and the others) and its gameplay constants (`war3mapMisc.txt`), written into a copy of Echo Isles, change the rules there as on the duel maps (`echofast`: duelfast's hit points, times and costs in the real map). The built-in AI plays them as usual.
* **Pairs of players** (`--pairs`, several games a map load) need extra start locations, which only the generated duel maps have. Echo Isles has two: one pair a load.
* **Building placement on Echo Isles.** Its bases are ringed by trees and cliffs. A build order at a spot where the building does not fit is refused. The harness then tries rings of spots up to 768 away (`W3S_Build`: 8 spots a ring up to 256, 16 beyond). Up to 256 it took only 25 of undead's 100 build orders in a test game (its ziggurats 8 of 67, off the blight) and 11 of night elf's 54. Up to 768: 26 of 33 and 14 of 19. A policy's learned spots from the flat duel map mostly fit only when the frame kept the duel maps' scale around the base (in a frame scaled to the map's size: 5 of 67 barracks orders taken).
* **Echo Isles is only roughly symmetric** (2026-10-29). Its start locations (-5184, 2944) and (4672, 2944) and its four gold mines mirror about x = -256, but only 92% of its pathing cells and 43% of its trees match their mirror image (no point symmetry either: 90% at best), and which player starts where is drawn anew each game. A mid-game state is used only where the game's start locations are the captured ones (`fullgame/late.py`).
* **A mid-game state placed by script** (2026-10-29, late-game starts, `scripts/late_probe.py`; harness ops 74-78). A building made by `CreateUnit` is complete and counts as the player's for its tech (tier, the next hero's requirement), a hero's level and experience take `SetHeroLevel` / `SetHeroXP` and its skills `SelectHeroSkill` with the points the level gives; `SetPlayerTechResearched` sets a research level (the units' effects, the next level's price) with no research event. The details that took probing:
  * `CreateBlightedGoldmine` (`BlightGoldMineForPlayerBJ`: an expansion haunted) leaves a gold mine of the type's own 12,500 gold (not the map's) hidden under the haunted one, reported once it enters the map; set its gold the step after.
  * A night elf's tree of life taken out takes its entangled mine along; its gold mine (with the entangled one's gold) shows again a step later, and the new tree entangles it again over ~20 s by itself (no command; who orders it is unknown), mining nothing meanwhile. Entangled at once instead ("entangleinstant", as the melee start does), it mines at once but keeps the harness's under-construction flag (no construction finish event): the agent harvests no own mine under construction, so the setup clears it.
  * An entangled mine killed with gold left comes back (its gold mine, entangled again by a tree near it, the same handle when its tree stayed); with its gold set to 0 first it stays gone, as a mine mined out does.
  * The built-in AI does not take over a placed base: its script starts its build order and hero picks at minute 0, and from a placed undead base at minute 10 it floated 7,500 gold by 5 minutes and 11,700 by 15 while training 15 units (it did gather and attack).
* **A game the built-in AI never starts.** About 1 game in 28,000 ends within its first second with the learner the winner: the AI's player never comes in. Its row has no food at one minute.
* **No automatic camera in 1.29 replays.** The game's replay viewer has none: the renderer moves the camera itself (`video.Director`: the fight, else the players' armies and bases in turn).

* **Orders the game refuses** (tested in the game, 2026-10-22 to 24; `play.BCAgent` leaves them out and counts them in the episode rows' `refused`):
  * Repair (852024): refused for a worker repairing already, a building at full health, an orc frame under construction (orc frames take no helpers) and a hall during its upgrade. A human peasant's power build (a second one at a frame) is refused with no lumber (5 gold and 0 lumber refused; 0 gold and 5 lumber, or 1 and 1, taken); its cost (AbilityData `Ahrp` DataC: 0.15 of the building's) is charged as it builds.
  * Harvest (852018): undead mine only a haunted gold mine (`ugol`), night elves only an entangled one (`egol`), each their own and finished, at most 5 workers; a wisp mining shows "smart" as its order, and a harvest re-sent to it is refused. A harvester right-clicked onto a tree (smart, 851971) shows "smart" as its order for its whole first trip (a ghoul, a peasant and a peon 25-29 steps of 0.5 s, by the walk to the tree; a wisp for as long as it stays), then "resumeharvesting" and "harvest"; sent with the harvest order it shows "harvest" at once, and gathers the same (`scripts/ghoul_probe.py --engine`, 2026-11-23; `--econ-masks` bit 256 sends the right-click as harvest).
  * A hall's next tier is refused while it trains workers: the queue is cancelled first.
  * A dead hero is revived with REVIVE (852039) targeted at an altar of the player's; its training order is refused. The game takes the revival ~7 s after the death, at 0.4 of its gold plus 0.1 per level past the first (at most 4× and 700, no lumber: MiscGame's `Revive*`), a tavern hero too.
  * The first hero is free (`PLAYER_STATE_RESOURCE_HERO_TOKENS`); the tavern stands in the fog at the start, so a Buy is refused until the tavern has been seen.
  * A right-click on a point (smart, 851971, as a point order) is refused for a peasant and a footman alike; on a unit it is taken. The order 851973 (in the vocabulary from the built-in AI's games, on a unit and on a point) is refused on a point, an enemy building and an own unit (`scripts/order_probe.py --only smart`, 2026-11-23). The policy sends ~10-15 smart-on-a-point orders a game for its workers, ~95% refused, and 1.5-6 of 851973. (`--econ-masks` bit 64 sends neither since bug finder 16; a hero's and a building's right-click on a point still go out.)
  * From the refusal contexts of fgself-284's training games (bug finder 16, 2026-11-30; not probed): a healing wave on a unit at full health (93% of the sampled refusals, the shadow hunter itself two thirds), a mana burn on a unit without mana (99%: peons, grunts, footmen, archers, wisps), a rooted ancient's move (88% of the move refusals; the policy has no unroot), a building frame's ability (a moon well's recharge, a pit's sacrifice), storm bolt on a building or a machine (62%: a creep's ability sharing the order had kept them in its pointer rule). A tree of life's entangle on the gold mine hidden under its own entangled mine (flags structure + hidden) is refused too (a quarter of the entangle refusals; 102 of 4,380 entangles sent were taken); given one 840 from the mine, a tree uproots and walks nearer (`play.ENTANGLE`), so the agent now entangles only a free mine within 1,200 of the tree, as the expansion macro does.
* **Orders given again and again** (`scripts/order_probe.py`, 2026-11-23: units made on open ground on Echo Isles, the engine alone). The policy picks every unit's order every 0.5 s step, and the game does not treat an order it has just been given as nothing:
  * **An attack-move given again starts the unit's swing over.** An attacker next to an enemy barracks, its hit points lost in 30 s, summed over four places (`--only balanced`: each way of ordering in each place once, the places agree within a few points):

    | attacker | attack-moved once | again every step | again every 2 steps | every step, to points around |
    |---|---|---|---|---|
    | footman | 593 | **0** | 497 | **0** |
    | archer | 368 | **0** | 264 | **0** |
    | crypt fiend | 461 | **0** | 461 | **0** |
    | death knight | 749 | 224 | 678 | 139 |
    | archmage | 695 | 339 | 554 | 309 |
    | grunt | 806 | 587 | 686 | 569 |
    | mountain king | 810 | 657 | 719 | 656 |
    | demon hunter | 1,386 | 1,173 | 1,334 | 1,152 |
    | far seer | 665 | 593 | 598 | 599 |
    | rifleman | 457 | 455 | 452 | 453 |

    A unit whose swing takes about half a second or more to land never lands it when the order comes again every step. An attack on the unit itself given again every step costs nothing (a footman 148 against 148, a death knight 181 against 184, single trials), and a move and an attack-move in turn every step deals 0-30%. `--order-masks` bit 8 leaves out an attack-move for a unit that reads "attack" already and whose last attack-move went to within 256 of the new point.
  * A move given again every step walks ~10% slower (a footman 778 short of a 7,600 walk the one moved once had finished; bit 8 leaves those out too).
  * **A cast is cut off by the next order.** A lich in range of its target, ordered to cast frost nova and attack-moved one step later: no nova, no mana spent (176 damage left alone). An archmage's blizzard followed by a move one step later dealt 132 against 369. In the base policy's games the casts the game took did take effect (waterelemental 6 of 6, frost nova 5 of 5, flame strike 5 of 5, spirit wolf 6 of 6 in `scripts/habit_probe.py`'s games): it rarely orders a caster again within two steps. No mask.
  * **A point above the map.** An order to y 5,992 at the left base (the old point bins' top edge, below) is taken: the footman and the peasant walked ~1,700 north to (-3,984, 4,641), the map's edge, and stood there.
* **The old point bins' edge** (2026-11-23). The point bins were grown from the duel maps' 128 to Echo Isles' 352 (`scripts/grow_bins.py`). On the duel maps everything beyond the range was clamped to its edge bins, and the policy kept those bins' share: of the base policy's attack-moves 5.5% go to the old top edge bin (y = the start's + 3,048 = 5,992; Echo Isles' camera ends at 4,864), 0.1% anywhere else outside the old range. Every policy of the line sends 2-16% of its attack-moves, moves and patrols there (22-240 a side-game), a hero mostly, often in a fight (an enemy within 900 in 30-80% of them), and its unit walks north until its next order (median 7 steps later, a quarter 20 or more). Dropped by the agent, a probe game's policy asked for them 405 times where it had sent ~50: it uses the place. A third of the base policy's ziggurats are aimed at that bin (49% over all policies): no blight within the harness's reach, so the game refuses them (undead's second most refused order, 13-17 a game). `--order-masks` bit 16 leaves those builds out before they take the step's money; the units' orders there are left as they are.
* **A second base, carried out** (`scripts/expand_probe.py engine`, 2026-11-24: a scripted side on Echo Isles, the other side idle; the teacher's early expansion lessons given as the orders they name).
  * Each natural is 6,150 from its start and guarded by two forest troll trappers and an ogre magi (1,400 hit points; 66.7 in the lessons' strength measure, hit points × damage a second / 1000). A level-1 hero without skills and 6 of the race's first unit (footmen 3.0 times the camp's strength, grunts 5.9, ghouls 3.8, archers 2.7) attack-moved from home have it dead 38-45 s later as undead and 94-102 s later as the others, with 0-1 units lost. With 3 units: human 3 of 4 lost and the archmage at 115 of 450 (1.0 times), orc none lost and the far seer at 125 of 475 (1.8); with 2: human and orc lose everything, undead and night elf clear it with the hero at 187 of 675 and 54 of 575. A hero alone dies, at level 3 as at level 1 (all four races).
  * The hall's build order at people's spot (the mine + (100, 800) left, + (-300, 700) right) is taken as given and lands at (-4736, -2368) and (4032, -2496). Built in 124 s (town hall, with the helper below), 150 s (great hall), 120 s (tree of life; it then walks to (-4736, -2560) and the mine is entangled ~20 s later), a haunted mine in 100 s. The builder then mines the new mine by itself.
  * **A human gold worker walks to the new hall by itself**: ~10 s after the town hall is begun one of the main's gold peasants leaves with the order "smart", stands beside the frame until it is done and then goes back or mines there (every human game of the probe). The main gathers 120 gold a minute less meanwhile. Who orders it is not known (not the harness, not the probe).
  * Five workers on a mine gather 600 gold a minute without upkeep; a second mine with five more 1,200 (all four races, both starts). A haunted or entangled mine holds five: a sixth worker's harvest is refused. A wisp in an entangled mine reads hidden and loaded.
  * The new hall does not keep its mine in sight (the mine is ~840 from the hall where people put it): in a game of the policy's own town hall the teacher's three harvest labels naming the mine were all dropped, the mine not among the side's entities, and the policy's own harvest order cannot name it either until a worker stands nearer.
  * **The trained policy banks nothing.** With the natural's camp cleared for it (`--scenarios natural`), the hall's cost was in the bank in 0 of 720, 0 of 360, 0 of 720 and 65 of 720 steps from minute 6 on (human, orc, undead, night elf; `scripts/expand_probe.py policy`). With the cost kept from its other paid orders (`--expand-lesson-reserve`) the same weights built the hall at the natural by themselves in a game each as human, orc and night elf (undead never has the haunted mine's 220 lumber), at the spot people use; one worker then mined there, or none.
* **Wine and D-Bus** (2026-10-24). Each prefix's device manager (`winedevice.exe`, mountmgr) asks the udisks service over the system D-Bus for every disk (`GetManagedObjects`) about 0.4 times a second; with 57 prefixes the service took ~1.5 cores. The games run with `DBUS_SYSTEM_BUS_ADDRESS` pointing nowhere (`runtime.wine.wine_env`).
* **Linux system calls from the game** (2026-10-24, `--game-cuts` 131072). GE-Proton's Wine runs the game as a 32-bit Linux process, so the shim can make the step sync's TCP connection with `int 0x80` (socket, connect, read, write) and skip Winsock and its wineserver requests; it falls back to Winsock when that fails.
* **Same pages across games** (2026-10-24). Of a game's ~346 MB (almost all private heap under Wine), ~225 MB are identical page for page with other games' (the same map, tables and code): the kernel's same-page merging (`prctl(PR_SET_MEMORY_MERGE)`) saved ~1 GB of 4 games' ~1.4 GB in a test.

## Offsets used by the shim (1.29.2.9231, sha256 3f2ed012…0eed)

| RVA | What |
|---|---|
| `0x396c80` | `rdtsc; ret` precise-timer helper (patched to the virtual clock) |
| `0x1aefd0` | `GameUpdate(this, now_ms)` (turbo) |
| `0x54c960` / `0x557db2` | Turn-time writer and its return address in the offline host (turbo) |
| `0x3d1070` | `GxPresent` (profiling only) |

The layout of these was documented by the MIT-licensed `pwang724/wc3env` project.

## Not done yet / next steps

* **Faster whole-game training** (the machine's CPU is its limit, see `optimization-log.md`):
  * the games: they set the speed again since 2026-10-14 (the learner waits ~1 s for each batch). Left: the harness's JASS, its native calls, A*'s node lookup and open list.
  * a cheaper video renderer (3.4 cores while it renders).
* **Human replays** (2026-10-17, in progress): ~3,000 replays of 1.29 from warcraft3.info. A converter reads their build orders (any game version) and replays 1.29 games in the real game to make demonstrations ([human replays](human-replays.md)).
* **Replays in the stock client.** Agent orders are not in the `.w3g`; they are in the command log next to it.
  * Recording agent orders as engine actions would need the command-packet path (wc3env's approach): selection plus order packets sent as the local player's network actions.
  * Game-cache syncs (`SyncStoredInteger`) are not recorded in single-player replays; tested and ruled out.

## The insane AI gathers twice as much

The built-in AI on insane gets double income from the engine; nothing in its scripts (`common.ai`, `human.ai`, ...) or the game's data tables says so. Measured on Echo Isles, insane against normal of the same race, 5 game minutes (2026-10-18): orc insane 5,600 gold gathered while its mine lost 2,820 (ratio 1.99), normal 2,820 from 2,840 (0.99); human insane 5,600 gold and 2,222 lumber, normal 2,790 and 1,129 with the same 16 workers; night elf insane 5,700 gold and 1,830 lumber, normal 2,860 and 890 with 17 workers. The evaluation games keep this: the "untaxed insane AI" is the game's own insane AI, with its double income. The curriculum's tax takes its share of the doubled income.

**The learner gathers twice as much too** (found 2026-10-25, building the hand-written player). The bonus goes with the slot's difficulty in the `.wgc`, not with the AI's scripts: an agent slot is a computer slot, and `selfplay` gives it the advisor's difficulty (`--opd-difficulty`, insane in the recent runs). Measured with the hand-written player on Echo Isles' main mine: an agent slot at normal gathered ~590 gold a minute with 5, 8 or 11 workers on gold (10 gold a second is the mine's limit), at insane ~1,180; the learner's evaluation rows show ~1,000 a minute from one mine with 3-6 workers trained. So its games against the "untaxed insane AI" are at equal income, not against an AI that gathers twice as much. Since 2026-10-26 every agent slot is at normal difficulty (`selfplay.agent_difficulty`; an advisor never insane), so the learner gathers what a person does, in training and evaluation alike.

**A computer slot's peons board its burrows by themselves** when enemies come near the base: every peon got the order `board` (852043) in the same half second, with no command from the agent (a command log of both sides, 2026-10-25). In a burrow they gather nothing; `standdown` (852113) on the burrows brings them out. The learner's raids had kept the hand-written player's peons inside for minutes; the learner's slot is the same kind, so its orc peons presumably do the same (not checked).

**A computer slot's heroes use some items by themselves** (2026-11-01, `scripts/shop_items_probe.py`, no command from the agent): a lesser clarity potion, a mana potion and a scroll of regeneration left the inventory during a fight, a healing potion bought while hurt was drunk in the step of the sale, and a tiny great hall once left an unhurt hero's inventory. Held from full health, a healing potion stayed through a fight at 40% hit points. A hero has a town portal scroll in its first slot from the start. Answers to the item natives say little: `UnitUseItem` answers True for an item that needs a target and does nothing, `UnitUseItemPoint` answers False and acts (a town portal, an ivory tower, a sacrificial skull). A shop sells to a hero with no free slot: the gold goes and the item lands on the ground. A rod of necromancy raises nothing right after the kill, and 2 skeletons about 2 s on.

## What a computer slot does by itself (2026-11-03)

Our agent slots are computer slots without an AI script, and the engine still orders their units. `scripts/computer_slot_probe.py` measures it. In its own process only, it patches the harness so that every order an agent's unit gets outside the harness's command window is recorded: the agent did not give it, and neither did the harness (83 of ~83,000 such orders matched the agent's command of that step). Each order is logged with its context. Our side played each game once as a computer slot and once as the user slot (`GameSetup.agent_is_user`, which worked without changes):

* **play**: 18 games per slot kind, the same 8 matchups in both, of `fgself-179`/50301674 on the CPU against the untaxed insane AI on (2)EchoIsles, about 315 game minutes per slot kind.
* **units**: a scripted 3-minute game per race and slot kind. Both sides get the same group (casters with their adept training, footmen, grunts, 4 heroes at level 3 with items), and player 1, always a computer slot, attacks. Then 8 raiders hit player 0's mine. The start workers and 2 workers spawned at 30 s are never given an order.

| behaviour | computer slot | user slot | how often (computer slot) | for us now (training and evaluation) | for playing a person later |
|---|---|---|---|---|---|
| idle workers are put to work: start workers, every new worker at once (wisps to trees) | yes (not acolytes) | no, they stay idle | play: 92 new workers sent to the mine at once, 58 later, none ever ordered by the policy (about 8 a game, human, orc and night elf); idle worker-steps 0.27% (user slot 2.4%, the last 10 games of each) | a little free macro; gold by 10 min was the same (5,559 against 5,512) | lost in a user slot; small |
| units are sent back where they were trained (the AI guard post): an attack-move to that point, from up to 8,500 away | yes | no | play: 1,209 orders in 16 of 18 games, 69 units, median 2,524 away (user slot: 17 single orders, summons) | **bad**: pulls the army home mid-push unless the policy orders it again. The harness removes guard posts of start units (`RemoveAllGuardPositions`) and placed ones (late starts, `RemoveGuardPosition`), not of trained ones. Placed groups in the units games got no such orders | gone in a user slot |
| casters cast non-autocast spells: necromancer raise dead and unholy frenzy, shaman purge and lightning shield, priest dispel, footman defend on and off, ghoul cannibalize, raider ensnare, huntress sentinel | yes, also with the guard post removed | no | units: raise dead 14, frenzy 6, purge 8, dispel 2, defend 25 in 10 min; play: defend 388, cannibalize 256, ensnare 17 | free micro the policy neither chooses nor learns | lost in a user slot |
| heroes cast by themselves: lich frost nova, frost armor and dark ritual, demon hunter mana burn and immolation, blademaster mirror image when hurt, paladin holy light on hurt units, archmage water elemental and blizzard, far seer wolves, keeper entangle and force of nature | yes (trained heroes; heroes placed in the units games cast nothing) | 2 holy lights in 315 min | play: ~116 casts, about as many as the policy's own (~110) | free hero micro | lost in a user slot |
| heroes use items: a potion of lesser invulnerability, a scroll | yes (also salves and potions, see above) | no (all 8 by command) | play: 2 of the 10 items used | small (the policy rarely buys) | lost |
| workers defend themselves: orc peons board burrows (the burrow's battle stations), the human hall rings the town bell (militia, then back to work) | yes | no | units: every orc and human raid; play: 105 battle stations and 327 boards (user slot: 9 boards after the policy's own battle stations) | free worker defence (and gathering lost inside, see above) | lost |
| hurt night elf units walk to a moon well (order 852460 on it); moon wells recharge by themselves | yes | not seen (4 night elf games) | play: 161 walks (78% of the archers under half hit points), 248 recharges | free sustain | lost |
| default autocasts: priest heal, sorceress slow, druid of the talon faerie fire, banshee curse, spell breaker spell steal | yes | yes | units: heal 294 and 204 in 10 min | none: the same for a person | the same |
| attacked workers run from the attacker (a move about 250 away) | acolytes | peons, peasants, acolytes | units: 7 (user slot: 31) | none | the same |
| the harvest cycle, a rally point's order, peasant repair, illusions' and summons' first orders, immolation off without mana, a mountain giant's taunt | yes | yes | - | none | the same |
| idle peons re-sent to a busy or blocked mine several times a step | yes | no | 1 of 18 games (~12,000 orders in minutes 8-17) | engine time only | - |

So the computer slot plays some of the game for us: auto-gathering, spells, hero spells, worker defence, and moon wells. It also works against us in one way, by sending the army home. All of it is in training and in evaluation alike, so the yardstick (the insane AI, against a person's income) flatters the policy. On the same 18 matchups, the policy won 11 of 18 as a computer slot and 7 of 18 as the user slot (one tie each). That is suggestive, not significant (about 1.3 standard errors). The insane AI's units get the same help, since it is a computer slot too.

Playing a person: in `fullgame/versus.py` the person is the user and the agent keeps its computer slot, so it keeps all of this. Wherever the agent must be a user (a second client, Battle.net), it loses it.

What follows:

* **Done (2026-11-03):** the harness removes the guard post from each agent's (and scripted side's) trained and summoned unit (`W3S_OnTrainFinish`, `W3S_OnSummon`). Measured with the probe, 4 games of `fgself-179` on a computer slot: 10 send-back orders (2.5 a game) against 1,209 in 18 games (67 a game) before. The casting stays. The first run with it is the next experiment.
* The rest goes with the computer controller, and no native turns it off.
* Evaluation without it needs `agent_is_user=True`. It allows one user slot per game: an agent against the AI works, but self-play between two agents cannot have both as users.
* The probe sees only orders with an order event. The engine's own target acquisition and movement without an order are not in these counts.

## Determinism (2026-10-19)

Measured on `echofast` (`GameSetup.seed`: `SetRandomSeed` first thing in the map's `main`; games side by side, the units' types, owners, positions and hit points compared every step):

* Without a seed, two identical games (an idle agent against the normal AI) differ from step 4.
* The start locations on Echo Isles are drawn before the map's script runs: the seed alone does not fix them (a game's spawns match another's half the time). With a seed the map's `config` now also sets `MAP_PLACEMENT_FIXED` and `ForcePlayerStartLocation(Player(i), i)`: 4 games of 4 with the same spawns, identical for 300 steps.
* With a seed and the same spawns, **games between agents with the same orders are identical** (3 games, 300 steps of harvesting and walking across the map). The engine is deterministic.
* **The built-in AI is not**: with a seed, AI against AI differed from step 26, an idle agent against the AI from step 36. Its script threads seem to run on the wall clock.

* **Neutral units are not either**: the critters wander apart from ~5 s (seeded games now start without them), and fights with creeps differ from the first blows (agents attack-moving to the nearest creeps: apart at 13 s). Like the built-in AI, their decisions seem to run per drawn frame, not per game tick.

So games can be replayed and branched mid-game only between agents (self-play, past snapshots), and only until the first fight with creeps: in `fgself-96` about half the branches reached their source's state.

