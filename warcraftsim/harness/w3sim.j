//===========================================================================
// w3sim harness (injected into melee maps by warcraftsim.data.mapbuild)
//
// Every step (a periodic game-time timer) the harness
//   1. writes an observation as a token stream: one Preload() call per token, flushed with
//      PreloadGenEnd("w3sim\\obs.txt"). Tokens are short integers/tags only, because every
//      distinct JASS string is interned for the rest of the game.
//   2. reads the controller's commands from a mailbox: GetPlayerTechMaxAllowed on the neutral
//      passive player with key W3S_MBOX - 1 is answered by the w3shim DLL, which blocks until the
//      controller has read the observation and sent the commands (so the game is in lockstep
//      with Python), and returns their count; keys W3S_MBOX + 1 + i then return the integers.
//      (No file and no Preloader: Preloader compiled its file as JASS on every step, which cost
//      ~7 ms per step under Wine and leaked memory.)
//   3. applies the commands with the normal order natives.
//
// @CONFIG@ lines are substituted at map build time.
//===========================================================================

globals
    // @CONFIG@ (replaced at map build time)
    constant real W3S_CFG_STEP_S = 0.25
    constant real W3S_CFG_MAX_GAME_S = 0.0
    constant integer W3S_CFG_AGENT_MASK = 0
    constant boolean W3S_CFG_SCENARIO = false
    constant integer W3S_CFG_VICTORY = 0  // 0 melee, 1 elimination, 2 none, 3 decisive
    constant integer W3S_CFG_SCRIPTED_MASK = 0
    constant boolean W3S_CFG_SEND_DESTRUCTABLES = true
    constant real W3S_CFG_CLEAR_X = 0.0
    constant real W3S_CFG_CLEAR_Y = 0.0
    constant real W3S_CFG_CLEAR_R = 0.0
    constant boolean W3S_CFG_RECORD_ORDERS = false
    // melee maps: the map's function that makes its units (mines, creeps), to restart a game in the
    // running process; "": a restart relaunches the game (RestartGame returns a .wgc game to the menu)
    constant string W3S_CFG_MELEE_RESET = ""
    // games in one load of the map, each with two players of its own (players 2k and 2k + 1 play
    // game k; the controller sees them as players 0 and 1). A restart then goes on to the next two
    // by script, and only the last game's reloads the map. (For the same players a reset by script
    // is not a new game: the engine keeps its own count of their heroes, and the built-in AI's
    // state.)
    constant integer W3S_CFG_PAIRS = 1
    // --obs-full (fullgame/obsfull.py): what a player sees beyond the unit records, as events of kinds 101-109: a unit's
    // state (classifications, magic buffs, its buffs, move speed and armor now, a hero's item charges), corpses, the
    // points of spells. False: none of it runs (the observation as before)
    constant boolean W3S_CFG_OBS_FULL = false
    constant integer W3S_VERSION = 4
    constant integer W3S_QS_SKILLS = 8
    constant integer W3S_ABIL_SLOTS = 4  // warcraftsim.protocol.HERO_ABILITY_SLOTS
    constant real W3S_BUY_RANGE = 450.0  // (a shop's, a tavern's reach: 500 less a margin)
    constant integer W3S_BUY_STEPS = 160  // (a purchase under way: given up after this many steps; the tavern is ~6,300 from a start, a worker ~80 steps away)
    boolean w3s_full = true
    integer array w3s_removed
    integer w3s_nremoved = 0
    // the units each pass met and the pass each was last met in (w3s_ht key 5): one the last pass met and this one did
    // not left the game without dying (a cancelled frame, a wisp an ancient took), an "R" record (shim/units.c's too)
    integer w3s_passno = 0
    integer array w3s_met
    integer w3s_nmet = 0
    integer array w3s_last
    integer w3s_nlast = 0
    integer w3s_sum = 0
    constant integer W3S_MBOX = 1048576
    constant integer W3S_CHUNK = 40
    hashtable w3s_ht = null
    hashtable w3s_abil = null  // hero type -> ability code per slot (W3S_InitHeroAbilities)
    timer w3s_clock = null
    timer w3s_timer = null
    group w3s_group = null
    group w3s_all = null
    group w3s_corpses = null  // (W3S_CFG_OBS_FULL) the dead units whose corpses lie (W3S_CorpseAdd)
    hashtable w3s_cht = null  // (and each corpse's last visibility bits, key 0, and the step ForGroup last met it + 1, key 1)
    integer array w3s_cids  // (and their handle ids, w3s_ncids of them: W3S_CorpseSweep finds those ForGroup no longer meets)
    integer w3s_ncids = 0
    boolean w3s_cextras = false  // (and the shim writes the units' extras with its records: shim/units.c unit_extras)
    boolean w3s_configured = false
    boolean w3s_prune = false
    integer w3s_seq = 0
    unit array w3s_units
    integer w3s_nunits = 0
    integer w3s_cursor = 0
    trigger w3s_ser_trig = null
    trigger w3s_act_trig = null
    boolean array w3s_agent
    integer array w3s_result
    boolean w3s_over = false
    boolean w3s_first = true
    integer array w3s_ev
    integer w3s_nev = 0
    integer array w3s_cres
    integer w3s_ncres = 0
    integer array w3s_cmd
    integer w3s_ncmd = 0
    integer w3s_nplayers = 0
    boolean w3s_restart = false
    // spawns queued for the next scenario restart (op 92): random compositions chosen by Python
    integer w3s_nqs = 0
    // purchases under way (op 8): a unit on its way to a neutral building buys there when it is in reach
    unit array w3s_buy_u
    unit array w3s_buy_shop
    integer array w3s_buy_item
    integer array w3s_buy_ttl
    integer w3s_nbuy = 0
    // a pick-up (op 9): the hero, the nearest item found so far and its squared distance, whether it has a free slot
    unit w3s_pick_u = null
    item w3s_pick_best = null
    real w3s_pick_d = 0.0
    boolean w3s_pick_free = false
    real w3s_pick_x = 0.0  // (the point the distance is from: the hero's, op 9; a point's, op 11)
    real w3s_pick_y = 0.0
    rect w3s_clear_rect = null  // (op 88: the cleared area, its dropped items swept)
    // late-game starts (ops 74-78, fullgame/late.py): the unit placed last (op 77), which op 78 gives a skill, an item or
    // its death; the unit W3S_Nearest found
    unit w3s_placed = null
    unit w3s_near = null
    integer array w3s_qs_player
    integer array w3s_qs_type
    real array w3s_qs_x
    real array w3s_qs_y
    real array w3s_qs_facing
    integer array w3s_qs_hp
    integer array w3s_qs_level
    integer array w3s_qs_nskill  // skills to learn (op 93), W3S_QS_SKILLS per queued spawn
    integer array w3s_qs_skill
    boolean w3s_end = false
    boolean array w3s_scripted
    integer array w3s_alive
    integer array w3s_upgrades  // melee restarts: every upgrade (their levels go back to 0)
    integer w3s_nupgrades = 0
    integer array w3s_start_gold  // melee restarts: what each player started with
    integer array w3s_start_lumber
    integer array w3s_halls  // victory "decisive": living town halls and units (not structures) per player
    integer array w3s_mobile
    boolean array w3s_participant
    // orders the built-in AI players gave since the last observation (W3S_CFG_RECORD_ORDERS; the
    // labels for learning from them): unit, order, kind (0 immediate, 1 point, 2 target, 3 hero
    // skill learned), x, y, target id
    integer array w3s_iss
    integer w3s_niss = 0
    // the built-in AI as an advisor of an agent's player (op 95, W3S_ShadowAI): its orders are recorded
    // as any AI player's (the labels) and undone at once (W3S_ShadowRestore, a 0 s timer: the order has
    // been carried out by then): a unit gets the agent's last order again (or stops), the training or
    // research it queued is cancelled (its cost back), a hero skill it learned is unlearned
    boolean array w3s_shadow
    boolean w3s_quiet = false  // the harness gives the orders now (the agents' commands, undos): not the AI's
    hashtable w3s_lo = null  // an agent unit's last order: 0 op (8: building it, 2 the building), 1 order, 2 x / target,
                             // 3 y, 4 given at (game time); 9 trained at
    unit array w3s_pb_u  // the advised players' workers with a build order and no building yet
    integer w3s_npb = 0
    unit array w3s_un_u
    integer array w3s_un_order
    integer array w3s_un_kind
    integer array w3s_un_cur  // the unit's order at the event (a builder still on its way: its build)
    integer array w3s_un_gold  // its player's resources at the event (before the order)
    integer array w3s_un_lumber
    integer array w3s_un_g  // (W3S_ShadowRestore: per player, the resources after the order looked at)
    integer array w3s_un_l
    integer w3s_nun = 0
    timer w3s_un_timer = null
    unit array w3s_tu_u  // units the advisor moved this step (W3S_ShadowTouch)
    integer w3s_ntu = 0
    constant integer W3S_TYPE_CODE = 16777216  // order ids at or above it are unit / building / upgrade codes
    integer w3s_pair = 0  // the game of this load (W3S_CFG_PAIRS)
    integer w3s_cser = 0  // the shim makes the pass over the units (1; 2: it checks its records against the harness's)
    boolean w3s_cobs = false  // the shim writes the players' records and checks the result (W3S_CSerInit)
    boolean w3s_ccheck = false  // (and the harness does both too, for the shim to compare)
    player w3s_np = null  // the neutral passive player (the mailbox's)
    boolean w3s_ctok = false  // the shim writes W3S_Tok's tokens itself, from integers (W3S_CSerInit)
    player w3s_tp = null  // the player of those calls (bj_PLAYER_NEUTRAL_VICTIM: asked for nothing else)
    boolean w3s_capply = false  // the shim applies the agents' commands (W3S_ReadCommands)
    boolean w3s_citems = false  // the shim does W3S_SerItem for the items on the ground (W3S_WriteObs)
    boolean w3s_anyshadow = false  // an agent's player has been advised (W3S_ShadowAI): the commands applied here
    boolean w3s_loaded = false  // (the map's script has run its first step since it was loaded)
    integer w3s_nseer = 0  // the seers, as a list: their players and their bits in the visibility mask
    player array w3s_seer_p
    integer array w3s_seer_bit
    boolean array w3s_seer  // players whose view the units' visibility bits report: agents (and
                            // with W3S_CFG_RECORD_ORDERS every player, to see what the AI saw)
    // Replay videos: markers drawn in the game (ops 80-83). They are all made at init, the same in a
    // recorded game and in its playback, and are only moved, shown and hidden later: a handle made
    // only during playback would shift the handle ids (the unit ids of the commands) of later units.
    // For the same reason they refer to units by id only (a unit kept in a variable keeps its id
    // from being reused).
    constant integer W3S_VIS_MARKS = 16
    constant integer W3S_VIS_RINGS = 3  // per mark: rings of radius 36, 54, 72 (images can't be resized)
    // the game has ~100 texttags in all (its own floating texts included): 16 + 10 * (1 + 5) here
    constant integer W3S_VIS_LINES = 10
    constant integer W3S_VIS_DOTS = 5  // per line: a dotted line (texttags: crisp at any zoom)
    constant integer W3S_VIS_AREAS = 18  // 3 each of 6 radii
    constant string W3S_VIS_RING_FILE = "ReplaceableTextures\\Selection\\SelectionCircleMed.blp"
    constant string W3S_VIS_AREA_FILE = "ReplaceableTextures\\Selection\\SpellAreaOfEffect_basic.blp"
    constant real W3S_VIS_RING_FRAC = 0.8  // the ring's radius / half the texture's width
    constant real W3S_VIS_END_R = 24.0
    constant real W3S_VIS_TEXT_DX = -30.0  // a texttag's text starts ~30 right of its position
    constant real W3S_VIS_CHAR_W = 17.0  // a character's width on the ground (to centre texts)
    image array w3s_vis_ring  // marks: a ring under a unit (sized by its collision size), a label
    integer array w3s_vis_rk  // the ring shown, -1: none
    texttag array w3s_vis_label
    integer array w3s_vis_mark  // the unit's id
    real array w3s_vis_ldx
    real array w3s_vis_ldy
    integer w3s_vis_nmark = 0
    texttag array w3s_vis_dot  // lines: from a unit to a point, to a unit, or at the unit itself
    real array w3s_vis_dotdx
    integer array w3s_vis_ndot  // dots shown
    image array w3s_vis_end  // their end: a small ring (a point), a larger one (a unit), or an area ring
    integer array w3s_vis_endk  // which end ring: line * 2 + (0 point, 1 unit)
    texttag array w3s_vis_name  // a spell's name over the caster
    integer array w3s_vis_src
    integer array w3s_vis_dst  // 0: the point
    integer array w3s_vis_shape  // 0 point, 1 unit, 2 self
    integer array w3s_vis_larea  // -1: none
    real array w3s_vis_ndx
    real array w3s_vis_x
    real array w3s_vis_y
    integer w3s_vis_nline = 0
    image array w3s_vis_area
    real array w3s_vis_arear
    boolean array w3s_vis_areaused
    timer w3s_vis_timer = null
    boolean w3s_vis_on = false
endglobals

//===========================================================================
// tokens

// Every record is: tag, integer fields, checksum (sum of the fields, 32-bit wrap-around).
// The game's resource loader records its own preloads into the same buffer (from another
// thread), so a stray entry can land inside a record; the checksum lets the reader notice.
function W3S_Tok takes integer v returns nothing
    set w3s_sum = w3s_sum + v
    if w3s_ctok then
        call GetPlayerTechMaxAllowed(w3s_tp, v)  // (the shim writes it: no string made)
    else
        call Preload(I2S(v))
    endif
endfunction

function W3S_Rec takes string tag returns nothing
    set w3s_sum = 0
    call Preload(tag)
endfunction

function W3S_End takes nothing returns nothing
    if w3s_ctok then
        call GetPlayerTechMaxAllowed(w3s_tp, w3s_sum)
    else
        call Preload(I2S(w3s_sum))
    endif
endfunction

function W3S_Ev takes integer kind, integer a, integer b, integer c returns nothing
    if w3s_nev < 8000 then
        set w3s_ev[w3s_nev] = kind
        set w3s_ev[w3s_nev + 1] = a
        set w3s_ev[w3s_nev + 2] = b
        set w3s_ev[w3s_nev + 3] = c
        set w3s_nev = w3s_nev + 4
    endif
endfunction

function W3S_Hid takes handle h returns integer
    if h == null then
        return 0
    endif
    return GetHandleId(h)
endfunction

// player ids: the game's, and as the controller sees them (W3S_CFG_PAIRS: the players of the
// current game are its players 0 and 1; the others never have units)
function W3S_Active takes integer i returns boolean
    return W3S_CFG_PAIRS <= 1 or (i >= 2 * w3s_pair and i < 2 * w3s_pair + 2)
endfunction

function W3S_Pid takes integer i returns integer
    if W3S_CFG_PAIRS <= 1 or i >= 2 * W3S_CFG_PAIRS then
        return i
    elseif i >= 2 * w3s_pair and i < 2 * w3s_pair + 2 then
        return i - 2 * w3s_pair
    endif
    return i + 100
endfunction

function W3S_Real takes integer v returns integer
    if W3S_CFG_PAIRS > 1 and v >= 0 and v < 2 then
        return v + 2 * w3s_pair
    endif
    return v
endfunction

function W3S_Pow2 takes integer i returns integer
    local integer v = 1
    loop
        exitwhen i <= 0
        set v = v * 2
        set i = i - 1
    endloop
    return v
endfunction

// the players whose view the units' visibility bits report (of the current game)
function W3S_Seers takes nothing returns nothing
    local integer i = 0
    set w3s_nseer = 0
    loop
        exitwhen i >= bj_MAX_PLAYERS
        set w3s_seer[i] = W3S_Active(i) and (w3s_agent[i] or (W3S_CFG_RECORD_ORDERS and GetPlayerSlotState(Player(i)) == PLAYER_SLOT_STATE_PLAYING))
        if w3s_seer[i] then
            set w3s_seer_p[w3s_nseer] = Player(i)
            set w3s_seer_bit[w3s_nseer] = W3S_Pow2(W3S_Pid(i))
            set w3s_nseer = w3s_nseer + 1
        endif
        set i = i + 1
    endloop
endfunction

//===========================================================================
// unit registry: handle id -> unit, so commands can refer to units by id

function W3S_Track takes unit u returns nothing
    call SaveUnitHandle(w3s_ht, GetHandleId(u), 0, u)
endfunction

function W3S_Unit takes integer hid returns unit
    return LoadUnitHandle(w3s_ht, hid, 0)
endfunction

// A hero ability's code as the hero has it now. The tinker's Engineering Upgrade ('ANeg', level L) replaces Pocket
// Factory, Cluster Rockets, Robo-Goblin and its Demolish with their level-L versions (AbilityData.slk's DataC-F:
// 'ANsy' -> 'ANs1'..'ANs3', 'ANcs' -> 'ANc1'.., 'ANrg' -> 'ANg1'.., 'ANde' -> 'ANd1'..): a learn of the base code then
// does nothing and its level reads 0 (a tinker that learned the passive first never learned another skill: 224 learn
// orders for Robo-Goblin in one game; 2026-11-16, the user). Learning and reading go through this.
function W3S_Skill takes unit u, integer a returns integer
    local integer e
    if a != 'ANsy' and a != 'ANcs' and a != 'ANrg' and a != 'ANde' then
        return a
    endif
    set e = GetUnitAbilityLevel(u, 'ANeg')
    if e <= 0 then
        return a
    elseif a == 'ANsy' then
        return 'ANs0' + e
    elseif a == 'ANcs' then
        return 'ANc0' + e
    elseif a == 'ANrg' then
        return 'ANg0' + e
    endif
    return 'ANd0' + e
endfunction

// Units are collected from w3s_all (every unit that ever entered the map), not by an area
// enumeration: enumerations skip hidden units such as workers inside a gold mine.
function W3S_EnumAdd takes nothing returns nothing
    local unit u = GetEnumUnit()
    local integer before = w3s_nremoved
    call SaveInteger(w3s_ht, GetHandleId(u), 5, w3s_passno)
    if GetUnitTypeId(u) == 0 then
        call GroupRemoveUnit(w3s_all, u) // removed from the game
        // its registry entries hold the handle: flushed, or every dead unit of every episode stays
        // referenced (a game that ran for an hour had grown by 150 MB and stepped 25% slower)
        call FlushChildHashtable(w3s_ht, GetHandleId(u))
        call SaveInteger(w3s_ht, GetHandleId(u), 5, w3s_passno)  // (met: no second R record from the pass's end)
        if w3s_prune and w3s_nremoved < 8000 then
            set w3s_removed[w3s_nremoved] = GetHandleId(u)
            set w3s_nremoved = w3s_nremoved + 1
        endif
    else
        set w3s_units[w3s_nunits] = u
        set w3s_nunits = w3s_nunits + 1
        if w3s_prune and IsUnitType(u, UNIT_TYPE_DEAD) and not IsUnitType(u, UNIT_TYPE_HERO) and LoadBoolean(w3s_ht, GetHandleId(u), 4) then
            // reported as dead already: drop it (heroes stay, they can be revived)
            call GroupRemoveUnit(w3s_all, u)
            call FlushChildHashtable(w3s_ht, GetHandleId(u))
            call SaveInteger(w3s_ht, GetHandleId(u), 5, w3s_passno)  // (met: no second R record from the pass's end)
            if w3s_nremoved < 8000 then
                set w3s_removed[w3s_nremoved] = GetHandleId(u)
                set w3s_nremoved = w3s_nremoved + 1
            endif
        endif
        if w3s_nremoved == before and w3s_nmet < 8000 then  // (still in the group)
            set w3s_met[w3s_nmet] = GetHandleId(u)
            set w3s_nmet = w3s_nmet + 1
        endif
    endif
    set u = null
endfunction

function W3S_AddUnit takes nothing returns nothing
    call GroupAddUnit(w3s_all, GetEnumUnit())
    call W3S_Track(GetEnumUnit())
endfunction

function W3S_OnEnter takes nothing returns boolean
    call GroupAddUnit(w3s_all, GetTriggerUnit())
    call W3S_Track(GetTriggerUnit())
    return false
endfunction

//===========================================================================
// observation

function W3S_UnitFlags takes unit u returns integer
    local integer f = 0
    if IsUnitType(u, UNIT_TYPE_HERO) then
        set f = f + 1
    endif
    if IsUnitType(u, UNIT_TYPE_STRUCTURE) then
        set f = f + 2
    endif
    if IsUnitType(u, UNIT_TYPE_PEON) then
        set f = f + 4
    endif
    if LoadBoolean(w3s_ht, GetHandleId(u), 1) then
        set f = f + 8 // under construction
    endif
    if IsUnitHidden(u) then
        set f = f + 16
    endif
    if IsUnitLoaded(u) then
        set f = f + 32
    endif
    if UnitIsSleeping(u) then
        set f = f + 64
    endif
    if IsUnitPaused(u) then
        set f = f + 128
    endif
    if IsUnitType(u, UNIT_TYPE_SUMMONED) then
        set f = f + 256
    endif
    if IsUnitIllusion(u) then
        set f = f + 512
    endif
    if IsUnitType(u, UNIT_TYPE_DEAD) or GetWidgetLife(u) < 0.405 then
        set f = f + 1024
    endif
    if IsUnitType(u, UNIT_TYPE_FLYING) then
        set f = f + 2048
    endif
    return f
endfunction

// (over the seers only: a loop over every player slot was a third of a unit's cost, every unit, every step)
function W3S_Visibility takes unit u returns integer
    local integer k = 0
    local integer bits = 0
    loop
        exitwhen k >= w3s_nseer
        if IsUnitVisible(u, w3s_seer_p[k]) then
            set bits = bits + w3s_seer_bit[k]
        endif
        set k = k + 1
    endloop
    return bits
endfunction

// (W3S_CFG_OBS_FULL, the harness writes the unit records) what a player sees on a unit it sees beyond its record, as
// shim/units.c unit_extras writes it with the shim's records (but the buff list, which needs the unit's object):
// event 101 (the unit; its classifications stunned, snared, poisoned, polymorphed, sleeping, ethereal, magic immune,
// plagued as bits 0-7, its positive and negative magic buffs (not auras) x 256 and x 4096; its move speed now x 4096
// plus its armor now x 10 + 2048), and a hero's item charges, event 105 (slots 0-2 and 3-5, 10 bits each), when they
// changed (w3s_ht key 10: their hash)
function W3S_Extras takes unit u, integer hid returns nothing
    local integer b = 0
    local integer c = 0
    local integer d = 0
    local integer n
    local integer h
    local integer k = 0
    local integer e
    local item it
    if IsUnitType(u, UNIT_TYPE_STUNNED) then
        set b = b + 1
    endif
    if IsUnitType(u, UNIT_TYPE_SNARED) then
        set b = b + 2
    endif
    if IsUnitType(u, UNIT_TYPE_POISONED) then
        set b = b + 4
    endif
    if IsUnitType(u, UNIT_TYPE_POLYMORPHED) then
        set b = b + 8
    endif
    if IsUnitType(u, UNIT_TYPE_SLEEPING) then
        set b = b + 16
    endif
    if IsUnitType(u, UNIT_TYPE_ETHEREAL) then
        set b = b + 32
    endif
    if IsUnitType(u, UNIT_TYPE_MAGIC_IMMUNE) then
        set b = b + 64
    endif
    if IsUnitType(u, UNIT_TYPE_PLAGUED) then
        set b = b + 128
    endif
    set n = UnitCountBuffsEx(u, true, false, true, false, false, false, false)
    if n > 15 then
        set n = 15
    endif
    set b = b + n * 256
    set n = UnitCountBuffsEx(u, false, true, true, false, false, false, false)
    if n > 15 then
        set n = 15
    endif
    set b = b + n * 4096
    set n = R2I(BlzGetUnitArmor(u) * 10.0) + 2048
    if n < 0 then
        set n = 0
    elseif n > 4095 then
        set n = 4095
    endif
    set h = R2I(GetUnitMoveSpeed(u) + 0.5)
    if h > 4095 then
        set h = 4095
    endif
    set e = h * 4096 + n
    set h = b * 31 + e
    if IsUnitType(u, UNIT_TYPE_HERO) then
        set c = 0
        loop
            exitwhen k >= 6
            set it = UnitItemInSlot(u, k)
            if it != null then
                set n = GetItemCharges(it)
                if n > 1023 then
                    set n = 1023
                endif
                if k < 3 then
                    set c = c + n * W3S_Pow2(10 * k)
                else
                    set d = d + n * W3S_Pow2(10 * (k - 3))
                endif
            endif
            set k = k + 1
        endloop
        set h = (h * 31 + c) * 31 + d + 1
    endif
    set it = null
    if not w3s_full and HaveSavedInteger(w3s_ht, hid, 10) and LoadInteger(w3s_ht, hid, 10) == h then
        return
    endif
    call SaveInteger(w3s_ht, hid, 10, h)
    call W3S_Ev(101, hid, b, e)
    if IsUnitType(u, UNIT_TYPE_HERO) then
        call W3S_Ev(105, hid, c, d)
    endif
endfunction

// A unit record is only written when the unit changed since it was last written (a rolling
// hash over its fields is kept per unit), or on a full snapshot (first observation).
function W3S_SerUnit takes unit u returns nothing
    local integer hid = GetHandleId(u)
    local integer flags = W3S_UnitFlags(u)
    local integer typ = GetUnitTypeId(u)
    local integer owner = W3S_Pid(GetPlayerId(GetOwningPlayer(u)))
    local integer x = R2I(GetUnitX(u))
    local integer y = R2I(GetUnitY(u))
    local integer facing = R2I(GetUnitFacing(u))
    local integer hp = R2I(GetWidgetLife(u) + 0.5)
    local integer maxhp = R2I(GetUnitState(u, UNIT_STATE_MAX_LIFE) + 0.5)
    local integer mana = R2I(GetUnitState(u, UNIT_STATE_MANA))
    local integer maxmana = R2I(GetUnitState(u, UNIT_STATE_MAX_MANA))
    local integer order = GetUnitCurrentOrder(u)
    local integer vis = W3S_Visibility(u)
    local integer res = GetResourceAmount(u)
    local integer h = ((((((((((typ * 31 + owner) * 31 + x) * 31 + y) * 31 + facing) * 31 + hp) * 31 + maxhp) * 31 + mana) * 31 + maxmana) * 31 + order) * 31 + flags) * 31 + vis
    local integer i
    local integer a
    local integer array alevel
    local integer array acool
    set h = h * 31 + res
    if W3S_CFG_OBS_FULL and vis != 0 and not IsUnitType(u, UNIT_TYPE_DEAD) and not w3s_cextras then
        call W3S_Extras(u, hid)
    endif
    if IsUnitType(u, UNIT_TYPE_HERO) then
        set h = (h * 31 + GetHeroXP(u)) * 31 + GetHeroSkillPoints(u)
        set i = 0
        loop
            exitwhen i >= 6
            set h = h * 31 + GetItemTypeId(UnitItemInSlot(u, i))
            set i = i + 1
        endloop
        // each ability slot: learned level and cooldown left (0.1 s)
        set i = 0
        loop
            exitwhen i >= W3S_ABIL_SLOTS
            set a = LoadInteger(w3s_abil, typ, i)
            set alevel[i] = 0
            set acool[i] = 0
            if a != 0 then
                set a = W3S_Skill(u, a)
                set alevel[i] = GetUnitAbilityLevel(u, a)
                if alevel[i] > 0 then
                    set acool[i] = R2I(BlzGetUnitAbilityCooldownRemaining(u, a) * 10.0 + 0.5)
                endif
            endif
            set h = (h * 31 + alevel[i]) * 31 + acool[i]
            set i = i + 1
        endloop
    endif
    if not w3s_full and HaveSavedInteger(w3s_ht, hid, 3) and LoadInteger(w3s_ht, hid, 3) == h then
        return
    endif
    if IsUnitInGroup(u, w3s_all) then  // (one the pass dropped writes this last record and keeps no entries: its handle
        call SaveInteger(w3s_ht, hid, 3, h)  // may be another unit's later, never shown dead then; audit 10)
        if IsUnitType(u, UNIT_TYPE_DEAD) then
            call SaveBoolean(w3s_ht, hid, 4, true)
        endif
    endif
    call W3S_Rec("U")
    call W3S_Tok(hid)
    call W3S_Tok(typ)
    call W3S_Tok(owner)
    call W3S_Tok(x)
    call W3S_Tok(y)
    call W3S_Tok(facing)
    call W3S_Tok(hp)
    call W3S_Tok(maxhp)
    call W3S_Tok(mana)
    call W3S_Tok(maxmana)
    call W3S_Tok(order)
    call W3S_Tok(flags)
    call W3S_Tok(vis)
    call W3S_Tok(res)
    if IsUnitType(u, UNIT_TYPE_HERO) then
        call W3S_Tok(GetHeroLevel(u))
        call W3S_Tok(GetHeroXP(u))
        call W3S_Tok(GetHeroSkillPoints(u))
        set i = 0
        loop
            exitwhen i >= 6
            call W3S_Tok(GetItemTypeId(UnitItemInSlot(u, i)))
            set i = i + 1
        endloop
        set i = 0
        loop
            exitwhen i >= W3S_ABIL_SLOTS
            call W3S_Tok(alevel[i])
            call W3S_Tok(acool[i])
            set i = i + 1
        endloop
    endif
    call W3S_End()
endfunction

function W3S_SerChunk takes nothing returns boolean
    local integer stop = w3s_cursor + W3S_CHUNK
    if stop > w3s_nunits then
        set stop = w3s_nunits
    endif
    loop
        exitwhen w3s_cursor >= stop
        if w3s_cser == 2 then  // (the shim makes the record too, and compares the two)
            call GetPlayerTechMaxAllowed(w3s_np, 0 - GetHandleId(w3s_units[w3s_cursor]))
        endif
        call W3S_SerUnit(w3s_units[w3s_cursor])
        set w3s_units[w3s_cursor] = null
        set w3s_cursor = w3s_cursor + 1
    endloop
    return false
endfunction

function W3S_RaceId takes race r returns integer
    if r == RACE_HUMAN then
        return 1
    elseif r == RACE_ORC then
        return 2
    elseif r == RACE_UNDEAD then
        return 3
    elseif r == RACE_NIGHTELF then
        return 4
    endif
    return 0
endfunction

function W3S_SerPlayers takes nothing returns nothing
    local integer i = 0
    local player p
    if w3s_cobs then
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 24)  // (the shim writes them)
        if not w3s_ccheck then
            return
        endif
    endif
    loop
        exitwhen i >= bj_MAX_PLAYERS
        set p = Player(i)
        if GetPlayerSlotState(p) != PLAYER_SLOT_STATE_EMPTY and not IsPlayerObserver(p) and W3S_Active(i) then
            call W3S_Rec("P")
            call W3S_Tok(W3S_Pid(i))
            call W3S_Tok(W3S_RaceId(GetPlayerRace(p)))
            if w3s_agent[i] then
                call W3S_Tok(1)
            else
                call W3S_Tok(0)
            endif
            call W3S_Tok(GetPlayerState(p, PLAYER_STATE_RESOURCE_GOLD))
            call W3S_Tok(GetPlayerState(p, PLAYER_STATE_RESOURCE_LUMBER))
            call W3S_Tok(GetPlayerState(p, PLAYER_STATE_RESOURCE_FOOD_USED))
            call W3S_Tok(GetPlayerState(p, PLAYER_STATE_RESOURCE_FOOD_CAP))
            call W3S_Tok(GetPlayerState(p, PLAYER_STATE_GOLD_UPKEEP_RATE))
            call W3S_Tok(GetPlayerState(p, PLAYER_STATE_GOLD_GATHERED))
            call W3S_Tok(GetPlayerState(p, PLAYER_STATE_LUMBER_GATHERED))
            call W3S_Tok(GetPlayerStructureCount(p, true))
            call W3S_Tok(w3s_result[i])
            call W3S_Tok(R2I(GetStartLocationX(GetPlayerStartLocation(p))))
            call W3S_Tok(R2I(GetStartLocationY(GetPlayerStartLocation(p))))
            call W3S_End()
        endif
        set i = i + 1
    endloop
    set p = null
    if w3s_ccheck then
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 25)  // (the shim compares its records with these)
    endif
endfunction

function W3S_SerDestructable takes nothing returns nothing
    local destructable d = GetEnumDestructable()
    call SaveDestructableHandle(w3s_ht, GetHandleId(d), 0, d)
    call W3S_Rec("D")
    call W3S_Tok(GetHandleId(d))
    call W3S_Tok(GetDestructableTypeId(d))
    call W3S_Tok(R2I(GetDestructableX(d)))
    call W3S_Tok(R2I(GetDestructableY(d)))
    call W3S_Tok(R2I(GetDestructableLife(d) + 0.5))
    call W3S_End()
    set d = null
endfunction

function W3S_TreeDied takes nothing returns boolean
    call W3S_Ev(16, GetHandleId(GetTriggerDestructable()), 0, 0)
    return false
endfunction

function W3S_RegTree takes nothing returns nothing
    local trigger t = CreateTrigger()
    call TriggerRegisterDeathEvent(t, GetEnumDestructable())
    call TriggerAddCondition(t, Condition(function W3S_TreeDied))
    set t = null
endfunction

function W3S_Order takes string name returns nothing
    call W3S_Rec("O")
    call W3S_Tok(OrderId(name))
    call W3S_End()
endfunction

// hero type -> ability code per slot (warcraftsim.data.abilities.hero_ability_table)
function W3S_InitHeroAbilities takes nothing returns nothing
    set w3s_abil = InitHashtable()
    // @HERO_ABILITIES@
endfunction

// must match warcraftsim.protocol.ORDER_NAMES
function W3S_SerOrders takes nothing returns nothing
    // @ORDERS@
endfunction

// The pass over the units made by the shim (shim/units.c: the same natives, called from C): units
// that are gone or were reported dead are dropped, the living counted for the result, and the
// records of those that changed kept for the observation. In JASS these were three passes
// (W3S_EnumAdd, W3S_CountDecisive, W3S_SerUnit): 9 of a step's ms with 150 units, 3 from C.
// w3s_cser: 0 the shim has none (the harness does it all), 1 the shim does, 2 the harness does
// and the shim checks each record against its own.
function W3S_CSerInit takes nothing returns nothing
    local integer i = 0
    set w3s_np = Player(PLAYER_NEUTRAL_PASSIVE)
    set w3s_cser = GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 2)
    if w3s_cser != 1 and w3s_cser != 2 then
        set w3s_cser = 0
        return
    endif
    // what it needs of the harness (a reloaded map has new tables; the shim outlives it)
    call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 5)
    call GetPlayerTechMaxAllowed(w3s_np, 0 - GetHandleId(w3s_ht))
    call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 6)
    call GetPlayerTechMaxAllowed(w3s_np, 0 - GetHandleId(w3s_abil))
    call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 13)
    call GetPlayerTechMaxAllowed(w3s_np, 0 - GetHandleId(w3s_all))
    call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 14)
    call GetPlayerTechMaxAllowed(w3s_np, 0 - bj_MAX_PLAYERS)
    if W3S_CFG_PAIRS > 1 then  // (the players it reports as 0 and 1)
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 16)
        call GetPlayerTechMaxAllowed(w3s_np, 0 - (2 * w3s_pair + 1))
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 17)
        call GetPlayerTechMaxAllowed(w3s_np, 0 - 2 * W3S_CFG_PAIRS)
    endif
    call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 7)
    loop
        exitwhen i >= bj_MAX_PLAYERS
        if w3s_seer[i] then
            call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 8)
            call GetPlayerTechMaxAllowed(w3s_np, 0 - (i + 1))
        endif
        set i = i + 1
    endloop
    // the tokens written by the shim from integers (W3S_Tok, W3S_End: no I2S and Preload a token), and the agents'
    // commands applied by it (W3S_ReadCommands: W3S_ApplyOne's natives in the same order); not when it only checks
    set w3s_ctok = false
    set w3s_capply = false
    set w3s_citems = false
    if w3s_cser == 1 then
        if GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 29) == 1 then
            set w3s_tp = Player(bj_PLAYER_NEUTRAL_VICTIM)
            call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 30)
            call GetPlayerTechMaxAllowed(w3s_np, 0 - GetHandleId(w3s_tp))
            call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 31)
            call GetPlayerTechMaxAllowed(w3s_np, 0 - (W3S_VERSION + 1))
            set w3s_ctok = true
            set w3s_citems = GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 43) == 1
        endif
        if W3S_CFG_PAIRS <= 1 and GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 32) == 1 then
            if not w3s_loaded then  // (a load's command array is all zeros)
                call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 37)
            endif
            set i = 0
            loop
                exitwhen i >= bj_MAX_PLAYERS
                if w3s_agent[i] or w3s_scripted[i] then
                    call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 33)
                    call GetPlayerTechMaxAllowed(w3s_np, 0 - (i + 1))
                endif
                set i = i + 1
            endloop
            set w3s_capply = true
        endif
        if W3S_CFG_OBS_FULL then  // (the units' extras with the shim's records, the buff list too: shim/units.c)
            set w3s_cextras = GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 46) == 1
        endif
    endif
    set w3s_loaded = true
    // the players' records and the result's check in the shim too (melee or decisive victory, no pairs, no resets by
    // script: the result's state then lives only there); 2: the harness does both as well, and the shim compares
    set w3s_cobs = false
    set w3s_ccheck = false
    if W3S_CFG_PAIRS <= 1 and not W3S_CFG_SCENARIO and W3S_CFG_MELEE_RESET == "" and (W3S_CFG_VICTORY == 0 or W3S_CFG_VICTORY == 3) then
        set i = GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 18)
        if i == 1 or i == 2 then
            set w3s_cobs = true
            set w3s_ccheck = i == 2
            set i = 0
            loop
                exitwhen i >= bj_MAX_PLAYERS
                if w3s_agent[i] then
                    call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 19)
                    call GetPlayerTechMaxAllowed(w3s_np, 0 - (i + 1))
                endif
                set i = i + 1
            endloop
            call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 28)
            call GetPlayerTechMaxAllowed(w3s_np, 0 - (W3S_CFG_VICTORY + 1))
        endif
    endif
endfunction

function W3S_CPassEnum takes nothing returns nothing
    call GetPlayerTechMaxAllowed(w3s_np, 0 - GetHandleId(GetEnumUnit()))
endfunction

function W3S_CPass takes nothing returns nothing
    local integer i = 0
    if w3s_full or w3s_first then
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 10)
    else
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 9)
    endif
    call ForGroup(w3s_all, function W3S_CPassEnum)
    call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 15)
    if w3s_cobs and not w3s_ccheck then
        return  // (the counts are the shim's: W3S_CheckResult)
    endif
    loop
        exitwhen i >= bj_MAX_PLAYERS
        if GetPlayerSlotState(Player(i)) == PLAYER_SLOT_STATE_PLAYING then
            set w3s_halls[i] = GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 100 - 3 * i)
            set w3s_mobile[i] = GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 101 - 3 * i)
            set w3s_alive[i] = GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 102 - 3 * i)
        endif
        set i = i + 1
    endloop
endfunction

// an item lying on the ground (a creep's drop, a dead hero's): its type, x, y, the players whose view sees its spot
// (as W3S_Visibility's bits; none: not written), whether it is a powerup (used on pick-up: no slot needed). Seen this
// step (w3s_ht, its handle's key 9: the sequence), its pick-up event says it lay on the ground.
function W3S_SerItem takes nothing returns nothing
    local item it = GetEnumItem()
    local real x
    local real y
    local integer k = 0
    local integer bits = 0
    if not IsItemOwned(it) and IsItemVisible(it) and GetWidgetLife(it) > 0.405 then  // (a used tome lies on as a dead item)
        set x = GetItemX(it)
        set y = GetItemY(it)
        loop
            exitwhen k >= w3s_nseer
            if IsVisibleToPlayer(x, y, w3s_seer_p[k]) then
                set bits = bits + w3s_seer_bit[k]
            endif
            set k = k + 1
        endloop
        call SaveInteger(w3s_ht, GetHandleId(it), 9, w3s_seq)
        if bits != 0 then
            call W3S_Rec("G")
            call W3S_Tok(GetItemTypeId(it))
            call W3S_Tok(R2I(x))
            call W3S_Tok(R2I(y))
            call W3S_Tok(bits)
            if GetItemType(it) == ITEM_TYPE_POWERUP then
                call W3S_Tok(1)
            else
                call W3S_Tok(0)
            endif
            call W3S_End()
        endif
    endif
    set it = null
endfunction

function W3S_WriteObs takes nothing returns nothing
    local integer i
    set w3s_full = w3s_full or w3s_first
    if w3s_cser == 2 then
        if w3s_full then
            call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 4)
        else
            call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 3)
        endif
    endif
    call PreloadGenClear()
    call PreloadGenStart()
    if w3s_ctok then
        // the "V", "K" and "T" records by the shim: the step, the time and the flags from here
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 39)
        call GetPlayerTechMaxAllowed(w3s_np, 0 - (w3s_seq + 1))
        call GetPlayerTechMaxAllowed(w3s_np, 0 - (R2I(TimerGetElapsed(w3s_clock) * 1000.0 + 0.5) + 1))
        if w3s_over then
            set i = 2
        else
            set i = 1
        endif
        if w3s_full then
            set i = i + 2
        endif
        call GetPlayerTechMaxAllowed(w3s_np, 0 - i)
    else
        call Preload("V")
        call W3S_Tok(W3S_VERSION)
        call W3S_Rec("K") // the local camera's target (watching / videos: what the footage is centred on)
        call W3S_Tok(R2I(GetCameraTargetPositionX()))
        call W3S_Tok(R2I(GetCameraTargetPositionY()))
        call W3S_End()
        call W3S_Rec("T")
        call W3S_Tok(w3s_seq)
        call W3S_Tok(R2I(TimerGetElapsed(w3s_clock) * 1000.0 + 0.5))
        if w3s_over then
            call W3S_Tok(1)
        else
            call W3S_Tok(0)
        endif
        if w3s_full then
            call W3S_Tok(1)
        else
            call W3S_Tok(0)
        endif
        call W3S_End()
    endif
    call W3S_SerPlayers()
    if w3s_first then
        call W3S_SerOrders()
        if W3S_CFG_SEND_DESTRUCTABLES then
            call EnumDestructablesInRect(bj_mapInitialPlayableArea, null, function W3S_SerDestructable)
        endif
    endif
    // units
    if w3s_cser == 1 then
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 11)  // (the records of W3S_CPass)
    else
        set w3s_nunits = 0
        set w3s_cursor = 0
        set w3s_prune = true
        set w3s_passno = w3s_passno + 1
        set w3s_nmet = 0
        call ForGroup(w3s_all, function W3S_EnumAdd)
        set w3s_prune = false
        set i = 0
        loop  // (left the game without dying: met by the last pass, not by this one; the handle may be another's now)
            exitwhen i >= w3s_nlast
            if LoadInteger(w3s_ht, w3s_last[i], 5) != w3s_passno then
                call FlushChildHashtable(w3s_ht, w3s_last[i])
                if w3s_nremoved < 8000 then
                    set w3s_removed[w3s_nremoved] = w3s_last[i]
                    set w3s_nremoved = w3s_nremoved + 1
                endif
            endif
            set i = i + 1
        endloop
        set i = 0
        loop
            exitwhen i >= w3s_nmet
            set w3s_last[i] = w3s_met[i]
            set i = i + 1
        endloop
        set w3s_nlast = w3s_nmet
        loop
            exitwhen w3s_cursor >= w3s_nunits
            set i = w3s_cursor
            call TriggerEvaluate(w3s_ser_trig)
            exitwhen w3s_cursor == i // a crashed chunk must not hang the game
        endloop
    endif
    if w3s_citems then
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 44)  // (the next enumeration's items: the shim's W3S_SerItem)
    endif
    call EnumItemsInRect(bj_mapInitialPlayableArea, null, function W3S_SerItem)  // items lying on the ground
    set w3s_full = false
    // units that left the game
    if w3s_cser == 1 then
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 12)
    endif
    set i = 0
    loop
        exitwhen i >= w3s_nremoved
        call W3S_Rec("R")
        call W3S_Tok(w3s_removed[i])
        call W3S_End()
        set i = i + 1
    endloop
    set w3s_nremoved = 0
    // events
    set i = 0
    loop
        exitwhen i >= w3s_nev
        call W3S_Rec("E")
        call W3S_Tok(w3s_ev[i])
        call W3S_Tok(w3s_ev[i + 1])
        call W3S_Tok(w3s_ev[i + 2])
        call W3S_Tok(w3s_ev[i + 3])
        call W3S_End()
        set i = i + 4
    endloop
    set w3s_nev = 0
    set i = 0
    loop
        exitwhen i >= w3s_niss * 6
        call W3S_Rec("I")
        call W3S_Tok(w3s_iss[i])
        call W3S_Tok(w3s_iss[i + 1])
        call W3S_Tok(w3s_iss[i + 2])
        call W3S_Tok(w3s_iss[i + 3])
        call W3S_Tok(w3s_iss[i + 4])
        call W3S_Tok(w3s_iss[i + 5])
        call W3S_End()
        set i = i + 6
    endloop
    set w3s_niss = 0
    // results of the previous commands
    set i = 0
    loop
        exitwhen i >= w3s_ncres
        call W3S_Rec("C")
        call W3S_Tok(w3s_cres[i])
        call W3S_End()
        set i = i + 1
    endloop
    set w3s_ncres = 0
    if w3s_capply then
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 36)  // (of the commands the shim applied)
    endif
    call Preload("X")
    call PreloadGenEnd("w3sim\\obs.txt")
endfunction

//===========================================================================
// commands

function W3S_Mbox takes integer i returns integer
    return GetPlayerTechMaxAllowed(Player(PLAYER_NEUTRAL_PASSIVE), W3S_MBOX + i)
endfunction

// orders are carried out for agents' units and scripted opponents' (e.g. their casts, chosen in Python)
function W3S_Owned takes unit u returns boolean
    local integer p
    if u == null then
        return false
    endif
    set p = GetPlayerId(GetOwningPlayer(u))
    return w3s_agent[p] or w3s_scripted[p]
endfunction

function W3S_CountAliveEnum takes nothing returns nothing
    local unit u = GetEnumUnit()
    local integer p = GetPlayerId(GetOwningPlayer(u))
    if p < bj_MAX_PLAYERS and not IsUnitType(u, UNIT_TYPE_DEAD) and GetUnitTypeId(u) != 0 then
        set w3s_alive[p] = w3s_alive[p] + 1
    endif
    set u = null
endfunction

function W3S_CountAlive takes nothing returns nothing
    local integer i = 0
    loop
        exitwhen i >= bj_MAX_PLAYERS
        set w3s_alive[i] = 0
        set i = i + 1
    endloop
    call ForGroup(w3s_all, function W3S_CountAliveEnum)
endfunction

//===========================================================================
// replay video markers (see the globals): rings, labels, order lines, spell areas

function W3S_VisRingR takes integer k returns real
    return 36.0 + 18.0 * I2R(k)
endfunction

function W3S_VisNewImage takes string file, real r, integer kind returns image
    local real s = 2.0 * r / W3S_VIS_RING_FRAC
    local image i = CreateImage(file, s, s, 0.0, 0.0, 0.0, 0.0, s * 0.5, s * 0.5, 0.0, kind)
    call SetImageRenderAlways(i, false)
    call ShowImage(i, false)
    return i
endfunction

function W3S_VisNewText takes nothing returns texttag
    local texttag t = CreateTextTag()
    call SetTextTagPermanent(t, true)
    call SetTextTagVisibility(t, false)
    return t
endfunction

function W3S_VisShow takes image i, boolean flag returns nothing
    call SetImageRenderAlways(i, flag)
    call ShowImage(i, flag)
endfunction

function W3S_VisColor takes image i, integer rgb returns nothing
    call SetImageColor(i, rgb / 65536, rgb / 256 - (rgb / 65536) * 256, rgb - (rgb / 256) * 256, 255)
endfunction

// a text's x offset to centre it on a point
function W3S_VisTextSized takes texttag t, string s, integer rgb, real size returns real
    call SetTextTagText(t, s, size)
    call SetTextTagColor(t, rgb / 65536, rgb / 256 - (rgb / 65536) * 256, rgb - (rgb / 256) * 256, 255)
    call SetTextTagVisibility(t, true)
    return (W3S_VIS_TEXT_DX - 0.5 * W3S_VIS_CHAR_W * I2R(StringLength(s))) * size / 0.026
endfunction

function W3S_VisText takes texttag t, string s, integer rgb returns real
    return W3S_VisTextSized(t, s, rgb, 0.026)
endfunction

function W3S_VisInit takes nothing returns nothing
    local integer i = 0
    set w3s_vis_timer = CreateTimer()
    loop
        exitwhen i >= W3S_VIS_MARKS * W3S_VIS_RINGS
        set w3s_vis_ring[i] = W3S_VisNewImage(W3S_VIS_RING_FILE, W3S_VisRingR(i - (i / W3S_VIS_RINGS) * W3S_VIS_RINGS), 1)
        set i = i + 1
    endloop
    set i = 0
    loop
        exitwhen i >= W3S_VIS_MARKS
        set w3s_vis_label[i] = W3S_VisNewText()
        set w3s_vis_rk[i] = -1
        set i = i + 1
    endloop
    set i = 0
    loop
        exitwhen i >= W3S_VIS_LINES * W3S_VIS_DOTS
        set w3s_vis_dot[i] = W3S_VisNewText()
        set i = i + 1
    endloop
    set i = 0
    loop
        exitwhen i >= W3S_VIS_LINES
        set w3s_vis_end[2 * i] = W3S_VisNewImage(W3S_VIS_RING_FILE, W3S_VIS_END_R, 1)
        set w3s_vis_end[2 * i + 1] = W3S_VisNewImage(W3S_VIS_RING_FILE, 2.0 * W3S_VIS_END_R, 1)
        set w3s_vis_name[i] = W3S_VisNewText()
        set w3s_vis_larea[i] = -1
        set i = i + 1
    endloop
    set i = 0
    loop
        exitwhen i >= W3S_VIS_AREAS
        set w3s_vis_arear[i] = 75.0 + 50.0 * I2R(i / 3)  // 75, 125, ... 325
        set w3s_vis_area[i] = W3S_VisNewImage(W3S_VIS_AREA_FILE, w3s_vis_arear[i], 2)
        set i = i + 1
    endloop
endfunction

function W3S_VisAlive takes unit u returns boolean
    return u != null and GetUnitTypeId(u) != 0 and not IsUnitType(u, UNIT_TYPE_DEAD)
endfunction

function W3S_VisHideMark takes integer k returns nothing
    if w3s_vis_rk[k] >= 0 then
        call W3S_VisShow(w3s_vis_ring[k * W3S_VIS_RINGS + w3s_vis_rk[k]], false)
        set w3s_vis_rk[k] = -1
    endif
    call SetTextTagVisibility(w3s_vis_label[k], false)
    set w3s_vis_mark[k] = 0
endfunction

function W3S_VisHideLine takes integer k returns nothing
    local integer j = 0
    loop
        exitwhen j >= w3s_vis_ndot[k]
        call SetTextTagVisibility(w3s_vis_dot[k * W3S_VIS_DOTS + j], false)
        set j = j + 1
    endloop
    set w3s_vis_ndot[k] = 0
    call W3S_VisShow(w3s_vis_end[w3s_vis_endk[k]], false)
    call SetTextTagVisibility(w3s_vis_name[k], false)
    if w3s_vis_larea[k] >= 0 then
        call W3S_VisShow(w3s_vis_area[w3s_vis_larea[k]], false)
        set w3s_vis_areaused[w3s_vis_larea[k]] = false
        set w3s_vis_larea[k] = -1
    endif
    set w3s_vis_src[k] = 0
endfunction

// the dots of line k from (x, y) to (tx, ty): one per ~60 of length, up to W3S_VIS_DOTS
function W3S_VisDots takes integer k, real x, real y, real tx, real ty returns nothing
    local real dx = tx - x
    local real dy = ty - y
    local integer n = R2I(SquareRoot(dx * dx + dy * dy) / 60.0)
    local integer j = 0
    local real f
    if n > W3S_VIS_DOTS then
        set n = W3S_VIS_DOTS
    endif
    loop
        exitwhen j >= W3S_VIS_DOTS
        if j < n then
            set f = I2R(j + 1) / I2R(n + 1)
            call SetTextTagPos(w3s_vis_dot[k * W3S_VIS_DOTS + j], x + dx * f + w3s_vis_dotdx[k], y + dy * f, 0.0)
            if j >= w3s_vis_ndot[k] then
                call SetTextTagVisibility(w3s_vis_dot[k * W3S_VIS_DOTS + j], true)
            endif
        elseif j < w3s_vis_ndot[k] then
            call SetTextTagVisibility(w3s_vis_dot[k * W3S_VIS_DOTS + j], false)
        endif
        set j = j + 1
    endloop
    set w3s_vis_ndot[k] = n
endfunction

// every 10 ms of game time while markers are shown: keep them on their units
function W3S_VisTick takes nothing returns nothing
    local integer i = 0
    local unit u
    local unit v
    local real x
    local real y
    local real tx
    local real ty
    loop
        exitwhen i >= w3s_vis_nmark
        if w3s_vis_mark[i] != 0 then
            set u = W3S_Unit(w3s_vis_mark[i])
            if W3S_VisAlive(u) then
                set x = GetUnitX(u)
                set y = GetUnitY(u)
                if w3s_vis_rk[i] >= 0 then
                    call SetImagePosition(w3s_vis_ring[i * W3S_VIS_RINGS + w3s_vis_rk[i]], x, y, 0.0)
                endif
                call SetTextTagPos(w3s_vis_label[i], x + w3s_vis_ldx[i], y + w3s_vis_ldy[i], 0.0)
            else
                call W3S_VisHideMark(i)
            endif
        endif
        set i = i + 1
    endloop
    set i = 0
    loop
        exitwhen i >= w3s_vis_nline
        if w3s_vis_src[i] != 0 then
            set u = W3S_Unit(w3s_vis_src[i])
            if W3S_VisAlive(u) then
                set x = GetUnitX(u)
                set y = GetUnitY(u)
                set tx = w3s_vis_x[i]
                set ty = w3s_vis_y[i]
                if w3s_vis_shape[i] == 1 then
                    set v = W3S_Unit(w3s_vis_dst[i])
                    if W3S_VisAlive(v) then
                        set tx = GetUnitX(v)
                        set ty = GetUnitY(v)
                        set w3s_vis_x[i] = tx
                        set w3s_vis_y[i] = ty
                    endif
                elseif w3s_vis_shape[i] == 2 then
                    set tx = x
                    set ty = y
                endif
                if w3s_vis_shape[i] != 2 then
                    call W3S_VisDots(i, x, y, tx, ty)
                endif
                if w3s_vis_larea[i] >= 0 then
                    call SetImagePosition(w3s_vis_area[w3s_vis_larea[i]], tx, ty, 0.0)
                else
                    call SetImagePosition(w3s_vis_end[w3s_vis_endk[i]], tx, ty, 0.0)
                endif
                call SetTextTagPos(w3s_vis_name[i], x + w3s_vis_ndx[i], y + 60.0, 150.0)
            else
                call W3S_VisHideLine(i)
            endif
        endif
        set i = i + 1
    endloop
    set u = null
    set v = null
endfunction

function W3S_VisStart takes nothing returns nothing
    if not w3s_vis_on then
        set w3s_vis_on = true
        call TimerStart(w3s_vis_timer, 0.01, true, function W3S_VisTick)
    endif
endfunction

// op 80: hide every marker (the video sends the markers of each step anew)
function W3S_VisClear takes nothing returns nothing
    local integer i = 0
    loop
        exitwhen i >= w3s_vis_nmark
        call W3S_VisHideMark(i)
        set i = i + 1
    endloop
    set i = 0
    loop
        exitwhen i >= w3s_vis_nline
        call W3S_VisHideLine(i)
        set i = i + 1
    endloop
    set i = 0
    loop
        exitwhen i >= W3S_VIS_AREAS
        if w3s_vis_areaused[i] then
            call W3S_VisShow(w3s_vis_area[i], false)
            set w3s_vis_areaused[i] = false
        endif
        set i = i + 1
    endloop
    set w3s_vis_nmark = 0
    set w3s_vis_nline = 0
    call W3S_VisStart()
endfunction

// op 81: a ring (if ring != 0) and a label (letter "ABE"[letter], number) under a unit
function W3S_VisMark takes integer hid, integer rgb, integer ring, integer letter, integer number returns boolean
    local integer k = w3s_vis_nmark
    local unit u = W3S_Unit(hid)
    local real c
    local integer rk = 0
    if k >= W3S_VIS_MARKS or not W3S_VisAlive(u) then
        set u = null
        return false
    endif
    set c = BlzGetUnitCollisionSize(u)
    set u = null
    if c >= 40.0 then
        set rk = 2
    elseif c >= 24.0 then
        set rk = 1
    endif
    set w3s_vis_nmark = k + 1
    set w3s_vis_mark[k] = hid
    set w3s_vis_rk[k] = -1
    if ring != 0 then
        set w3s_vis_rk[k] = rk
        call W3S_VisColor(w3s_vis_ring[k * W3S_VIS_RINGS + rk], rgb)
        call W3S_VisShow(w3s_vis_ring[k * W3S_VIS_RINGS + rk], true)
    endif
    set w3s_vis_ldy[k] = -50.0 - W3S_VisRingR(rk)
    set w3s_vis_ldx[k] = W3S_VisText(w3s_vis_label[k], SubString("ABE", letter, letter + 1) + I2S(number), rgb)
    return true
endfunction

// the free area ring closest in size to r (-1: none left)
function W3S_VisTakeArea takes real r returns integer
    local integer i = 0
    local integer best = -1
    loop
        exitwhen i >= W3S_VIS_AREAS
        if not w3s_vis_areaused[i] then
            if best < 0 or RAbsBJ(w3s_vis_arear[i] - r) < RAbsBJ(w3s_vis_arear[best] - r) then
                set best = i
            endif
        endif
        set i = i + 1
    endloop
    if best >= 0 then
        set w3s_vis_areaused[best] = true
    endif
    return best
endfunction

// op 82: an order: a dotted line from a unit to a point (shape 0) or a unit (1), or a mark at the
// unit (2); a small ring at the end, or a ring of radius r (a spell's area); a spell's name
function W3S_VisLine takes integer hid, integer rgb, integer shape, real x, real y, integer dst, integer abil, integer r returns boolean
    local integer k = w3s_vis_nline
    local integer j = 0
    if k >= W3S_VIS_LINES or hid == 0 then
        return false
    endif
    set w3s_vis_nline = k + 1
    set w3s_vis_src[k] = hid
    set w3s_vis_shape[k] = shape
    set w3s_vis_dst[k] = dst
    set w3s_vis_x[k] = x
    set w3s_vis_y[k] = y
    set w3s_vis_ndot[k] = 0
    set w3s_vis_endk[k] = 2 * k
    if shape == 1 then
        set w3s_vis_endk[k] = 2 * k + 1
    endif
    loop
        exitwhen j >= W3S_VIS_DOTS
        set w3s_vis_dotdx[k] = W3S_VisTextSized(w3s_vis_dot[k * W3S_VIS_DOTS + j], ".", rgb, 0.05)
        call SetTextTagVisibility(w3s_vis_dot[k * W3S_VIS_DOTS + j], false)
        set j = j + 1
    endloop
    set w3s_vis_larea[k] = -1
    if r > 0 then
        set w3s_vis_larea[k] = W3S_VisTakeArea(I2R(r))
    endif
    if w3s_vis_larea[k] >= 0 then
        call W3S_VisColor(w3s_vis_area[w3s_vis_larea[k]], rgb)
        call W3S_VisShow(w3s_vis_area[w3s_vis_larea[k]], true)
    else
        call W3S_VisColor(w3s_vis_end[w3s_vis_endk[k]], rgb)
        call W3S_VisShow(w3s_vis_end[w3s_vis_endk[k]], true)
    endif
    if abil != 0 then
        set w3s_vis_ndx[k] = W3S_VisText(w3s_vis_name[k], GetObjectName(abil), rgb)
    endif
    return true
endfunction

// op 83: a ring of radius r at a point (e.g. a scenario's target area)
function W3S_VisArea takes real x, real y, integer r, integer rgb returns boolean
    local integer k = W3S_VisTakeArea(I2R(r))
    if k < 0 then
        return false
    endif
    call SetImagePosition(w3s_vis_area[k], x, y, 0.0)
    call W3S_VisColor(w3s_vis_area[k], rgb)
    call W3S_VisShow(w3s_vis_area[k], true)
    return true
endfunction

// Command layout (integers): op, then op-specific arguments. Coordinates are sent + 65536.
//  1 point order     hid order x y
//  2 target order    hid order target_hid
//  3 immediate order hid order            (also train / research / upgrade with order = type id)
//  4 build           hid unittype x y
//  5 learn skill     hid ability
//  6 target tree     hid order dest_hid
//  7 item order      hid order item_slot x y target_hid
// 90 set resources   player gold lumber   (debug)
// 80 video: clear markers
// 81 video: mark     hid rgb ring letter number
// 82 video: order    hid rgb shape x y target_hid ability radius
// 83 video: area     x y radius rgb
// 84 video: camera distance (zoom), over one step
// 91 spawn unit      player unittype x y  (debug)
// 99 restart game
// A build order at (x, y), or else at the first spot nearby where the building fits: rings of
// spots 64, 128, ... 768 away, 8 a ring up to 256, 16 beyond (a policy's point is a 48-unit bin;
// half its builds were refused where the building did not fit. On Echo Isles, with spots learned
// on a flat duel map, rings up to 256 took a quarter of undead's builds: its ziggurats 8 of 67,
// off the blight; a night elf altar 1 of 25).
function W3S_Build takes unit u, integer t, real x, real y returns boolean
    local integer r = 0
    local integer a
    local integer n
    local real d
    if IssueBuildOrderById(u, t, x, y) then
        return true
    endif
    loop
        set r = r + 1
        exitwhen r > 12
        set d = 64.0 * r
        set n = 8
        if r > 4 then
            set n = 16
        endif
        set a = 0
        loop
            exitwhen a >= n
            if IssueBuildOrderById(u, t, x + d * Cos(a * 6.283185 / n), y + d * Sin(a * 6.283185 / n)) then
                return true
            endif
            set a = a + 1
        endloop
    endloop
    return false
endfunction

// the built-in AI takes over an agent's player mid-game (demonstrations from states a policy
// reached: the AI's melee scripts build toward target counts, so they carry on from any state).
// Its orders are recorded from then on (W3S_CFG_RECORD_ORDERS), and agent commands to it refused.
function W3S_MeleeAI takes player p returns nothing
    local race r = GetPlayerRace(p)
    if r == RACE_HUMAN then
        call PickMeleeAI(p, "human.ai", null, null)
    elseif r == RACE_ORC then
        call PickMeleeAI(p, "orc.ai", null, null)
    elseif r == RACE_UNDEAD then
        call PickMeleeAI(p, "undead.ai", null, null)
    elseif r == RACE_NIGHTELF then
        call PickMeleeAI(p, "elf.ai", null, null)
    endif
    call ShareEverythingWithTeamAI(p)
    set r = null
endfunction

function W3S_StartAI takes integer i returns boolean
    if i < 0 or i >= bj_MAX_PLAYERS or not w3s_agent[i] then
        return false
    endif
    if GetPlayerController(Player(i)) != MAP_CONTROL_COMPUTER then
        return false
    endif
    set w3s_agent[i] = false
    set w3s_shadow[i] = false
    if w3s_capply and not w3s_scripted[i] then  // (no longer the agents' commands' player)
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 34)
        call GetPlayerTechMaxAllowed(w3s_np, 0 - (i + 1))
    endif
    if w3s_cobs then  // (the shim writes the players' records)
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 20)
        call GetPlayerTechMaxAllowed(w3s_np, 0 - (i + 1))
    endif
    call W3S_MeleeAI(Player(i))
    return true
endfunction

// the built-in AI advises an agent's player from now on: its orders are recorded and undone
// (W3S_Issued, W3S_ShadowRestore); the agent keeps playing
function W3S_ShadowAI takes integer i returns boolean
    if i < 0 or i >= bj_MAX_PLAYERS or not w3s_agent[i] or w3s_shadow[i] then
        return false
    endif
    if GetPlayerController(Player(i)) != MAP_CONTROL_COMPUTER then
        return false
    endif
    set w3s_shadow[i] = true
    set w3s_anyshadow = true
    call W3S_MeleeAI(Player(i))
    return true
endfunction

// a purchase under way: the unit's (one each), tried every step until it is done or `ttl` steps have passed
function W3S_AddBuy takes unit u, unit shop, integer item, integer ttl returns nothing
    local integer i = 0
    loop
        exitwhen i >= w3s_nbuy or w3s_buy_u[i] == u
        set i = i + 1
    endloop
    if i >= w3s_nbuy then
        if w3s_nbuy >= 32 then
            return
        endif
        set w3s_nbuy = w3s_nbuy + 1
    endif
    set w3s_buy_u[i] = u
    set w3s_buy_shop[i] = shop
    set w3s_buy_item[i] = item
    set w3s_buy_ttl[i] = ttl
endfunction

function W3S_DropBuy takes integer i returns nothing
    set w3s_nbuy = w3s_nbuy - 1
    set w3s_buy_u[i] = w3s_buy_u[w3s_nbuy]
    set w3s_buy_shop[i] = w3s_buy_shop[w3s_nbuy]
    set w3s_buy_item[i] = w3s_buy_item[w3s_nbuy]
    set w3s_buy_ttl[i] = w3s_buy_ttl[w3s_nbuy]
    set w3s_buy_u[w3s_nbuy] = null
    set w3s_buy_shop[w3s_nbuy] = null
endfunction

function W3S_ForgetBuy takes unit u returns nothing
    local integer i = 0
    loop
        exitwhen i >= w3s_nbuy
        if w3s_buy_u[i] == u then
            call W3S_DropBuy(i)
            return
        endif
        set i = i + 1
    endloop
endfunction

// a shop's sale to its player's unit u in reach (it needs no right-click: a worker's right-click on a tavern could leave
// the tavern serving none of the player's units, ~half the purchases never went through, 2026-10-21)
function W3S_Sell takes unit u, unit shop, integer id returns boolean
    return IssueNeutralImmediateOrderById(GetOwningPlayer(u), shop, id)
endfunction

// (a unit sent to buy walks to the shop; the sale goes through once it is in reach)
function W3S_BuyPending takes nothing returns nothing
    local integer i = 0
    local unit u
    loop
        exitwhen i >= w3s_nbuy
        set u = w3s_buy_u[i]
        set w3s_buy_ttl[i] = w3s_buy_ttl[i] - 1
        if u == null or IsUnitType(u, UNIT_TYPE_DEAD) or GetUnitTypeId(w3s_buy_shop[i]) == 0 or w3s_buy_ttl[i] < 0 then
            call W3S_DropBuy(i)
        elseif IsUnitInRange(u, w3s_buy_shop[i], W3S_BUY_RANGE) and W3S_Sell(u, w3s_buy_shop[i], w3s_buy_item[i]) then
            call W3S_DropBuy(i)
        else
            // (sent on foot to a shop it could not see: a right-click on it once it is seen, so it arrives as a
            // customer; arriving by a move, ~half the purchases never went through, a right-click beside it no help)
            // (no right-click: a worker's on a tavern left it beside it, the tavern then serving none of its player's units)
            set i = i + 1
        endif
    endloop
    set u = null
endfunction

function W3S_PickEnum takes nothing returns nothing
    local item it = GetEnumItem()
    local real dx
    local real dy
    if not IsItemOwned(it) and IsItemVisible(it) and GetWidgetLife(it) > 0.405 and (w3s_pick_free or GetItemType(it) == ITEM_TYPE_POWERUP) and IsVisibleToPlayer(GetItemX(it), GetItemY(it), GetOwningPlayer(w3s_pick_u)) then
        set dx = GetItemX(it) - GetUnitX(w3s_pick_u)
        set dy = GetItemY(it) - GetUnitY(w3s_pick_u)
        if dx * dx + dy * dy < w3s_pick_d then
            set w3s_pick_d = dx * dx + dy * dy
            set w3s_pick_best = it
        endif
    endif
    set it = null
endfunction

// op 9: the hero picks up the nearest item lying within r that its player sees (a powerup, or with a free slot in
// its inventory): a right-click on it
function W3S_PickUp takes unit u, real r returns boolean
    local rect area = Rect(GetUnitX(u) - r, GetUnitY(u) - r, GetUnitX(u) + r, GetUnitY(u) + r)
    local boolean ok = false
    set w3s_pick_u = u
    set w3s_pick_best = null
    set w3s_pick_d = r * r
    set w3s_pick_free = UnitInventoryCount(u) < UnitInventorySize(u)
    call EnumItemsInRect(area, null, function W3S_PickEnum)
    if w3s_pick_best != null then
        set ok = IssueTargetOrderById(u, 851971, w3s_pick_best)
    endif
    call RemoveRect(area)
    set area = null
    set w3s_pick_best = null
    set w3s_pick_u = null
    return ok
endfunction

// op 11 (--full-vocab): as op 9, the item lying nearest a point (w3s_pick_x, w3s_pick_y) rather than the hero
function W3S_PickAtEnum takes nothing returns nothing
    local item it = GetEnumItem()
    local real dx
    local real dy
    if not IsItemOwned(it) and IsItemVisible(it) and GetWidgetLife(it) > 0.405 and (w3s_pick_free or GetItemType(it) == ITEM_TYPE_POWERUP) and IsVisibleToPlayer(GetItemX(it), GetItemY(it), GetOwningPlayer(w3s_pick_u)) then
        set dx = GetItemX(it) - w3s_pick_x
        set dy = GetItemY(it) - w3s_pick_y
        if dx * dx + dy * dy < w3s_pick_d then
            set w3s_pick_d = dx * dx + dy * dy
            set w3s_pick_best = it
        endif
    endif
    set it = null
endfunction

function W3S_PickUpAt takes unit u, real x, real y, real r returns boolean
    local rect area = Rect(x - r, y - r, x + r, y + r)
    local boolean ok = false
    set w3s_pick_u = u
    set w3s_pick_x = x
    set w3s_pick_y = y
    set w3s_pick_best = null
    set w3s_pick_d = r * r
    set w3s_pick_free = UnitInventoryCount(u) < UnitInventorySize(u)
    call EnumItemsInRect(area, null, function W3S_PickAtEnum)
    if w3s_pick_best != null then
        set ok = IssueTargetOrderById(u, 851971, w3s_pick_best)
    endif
    call RemoveRect(area)
    set area = null
    set w3s_pick_best = null
    set w3s_pick_u = null
    return ok
endfunction

// op 10 (--full-vocab): the item in a slot let go of: on the ground at a point, or to a unit (given to one of the player's,
// sold to a shop that buys items)
function W3S_DropItem takes unit u, integer slot, real x, real y, unit t returns boolean
    local item it = UnitItemInSlot(u, slot)
    local boolean ok = false
    if it != null then
        if t != null then
            set ok = UnitDropItemTarget(u, it, t)
        else
            set ok = UnitDropItemPoint(u, it, x, y)
        endif
    endif
    set it = null
    return ok
endfunction

function W3S_ClearItem takes nothing returns nothing
    call RemoveItem(GetEnumItem())
endfunction

function W3S_ClearCreeps takes real x, real y, real r returns nothing
    local group g = CreateGroup()
    local unit u
    call GroupEnumUnitsInRange(g, x, y, r, null)
    loop
        set u = FirstOfGroup(g)
        exitwhen u == null
        call GroupRemoveUnit(g, u)
        if GetOwningPlayer(u) == Player(PLAYER_NEUTRAL_AGGRESSIVE) then
            call KillUnit(u)  // (not RemoveUnit: the harness drops a unit on its death; a removed one stayed reported)
        endif
    endloop
    call DestroyGroup(g)
    set g = null
    // the items its creeps dropped as they died (the map's drop triggers): a scenario's cleared camp is no free loot
    set w3s_clear_rect = Rect(x - r, y - r, x + r, y + r)
    call EnumItemsInRect(w3s_clear_rect, null, function W3S_ClearItem)
    call RemoveRect(w3s_clear_rect)
    set w3s_clear_rect = null
endfunction

// late-game starts: w3s_near, the living unit of type t1, t2 or t3 nearest (x, y) within r, player p's (p < 0:
// anyone's). (An enumeration: a hidden unit, the gold mine under an entangled one, is not met.)
function W3S_Nearest takes integer t1, integer t2, integer t3, integer p, real x, real y, real r returns nothing
    local group g = CreateGroup()
    local unit u
    local integer t
    local real d
    local real best = r * r
    set w3s_near = null
    call GroupEnumUnitsInRange(g, x, y, r, null)
    loop
        set u = FirstOfGroup(g)
        exitwhen u == null
        call GroupRemoveUnit(g, u)
        set t = GetUnitTypeId(u)
        if (t == t1 or t == t2 or t == t3) and not IsUnitType(u, UNIT_TYPE_DEAD) and (p < 0 or GetPlayerId(GetOwningPlayer(u)) == p) then
            set d = (GetUnitX(u) - x) * (GetUnitX(u) - x) + (GetUnitY(u) - y) * (GetUnitY(u) - y)
            if d <= best then
                set best = d
                set w3s_near = u
            endif
        endif
    endloop
    call DestroyGroup(g)
    set g = null
endfunction

// op 77 (late-game starts): a unit as it was in another game (w3s_placed): a building complete, hit points and mana per
// mille of the maximum (hit points 0: full), a hero at its level and experience (its player's free first hero used up).
// "ugol": the gold mine nearest the point haunted for the player, its gold kept (as the melee start's); "egol": the
// player's tree nearest it entangles it (the night elves' start's instant entangle). p: the real player.
function W3S_Place takes integer p, integer t, real x, real y, integer hp, integer mana, integer level, integer xp returns boolean
    local unit u
    local boolean ok = false
    set w3s_placed = null
    if t == 'ugol' or t == 'egol' then
        call W3S_Nearest('ngol', 'ngol', 'ngol', -1, x, y, 400.0)
        set u = w3s_near
        if u != null and t == 'ugol' then
            set w3s_placed = BlightGoldMineForPlayerBJ(u, Player(p))
            set ok = w3s_placed != null
        elseif u != null then
            call W3S_Nearest('etol', 'etoa', 'etoe', p, GetUnitX(u), GetUnitY(u), 1200.0)
            set ok = w3s_near != null and IssueTargetOrder(w3s_near, "entangleinstant", u)
        endif
        set u = null
        set w3s_near = null
        return ok
    endif
    set u = CreateUnit(Player(p), t, x, y, 270.0)
    if u == null then
        return false
    endif
    set w3s_placed = u
    if IsUnitType(u, UNIT_TYPE_HERO) then
        if level > 1 then
            call SetHeroLevel(u, level, false)
        endif
        if xp > GetHeroXP(u) then  // (the way to its next level as it was)
            call SetHeroXP(u, xp, false)
        endif
        call SetPlayerState(Player(p), PLAYER_STATE_RESOURCE_HERO_TOKENS, 0)
    endif
    if hp > 0 then
        call SetUnitState(u, UNIT_STATE_LIFE, RMaxBJ(GetUnitState(u, UNIT_STATE_MAX_LIFE) * I2R(hp) / 1000.0, 1.0))
    endif
    if GetUnitState(u, UNIT_STATE_MAX_MANA) > 0.0 then
        call SetUnitState(u, UNIT_STATE_MANA, GetUnitState(u, UNIT_STATE_MAX_MANA) * I2R(mana) / 1000.0)
    endif
    if w3s_agent[p] then
        call RemoveGuardPosition(u)  // (an agent's unit: no AI guard post to walk back to)
    endif
    set u = null
    return true
endfunction

// op 78: the unit placed last (op 77): 1 learns the skill `id` (with a point its level gave it), 2 gets the item `id`,
// 3 dies (a hero its altar may revive)
function W3S_Placed takes integer what, integer id returns boolean
    local integer before
    if w3s_placed == null or GetUnitTypeId(w3s_placed) == 0 then
        return false
    elseif what == 1 then
        set id = W3S_Skill(w3s_placed, id)
        set before = GetUnitAbilityLevel(w3s_placed, id)
        call SelectHeroSkill(w3s_placed, id)
        return GetUnitAbilityLevel(w3s_placed, id) > before
    elseif what == 2 then
        return UnitAddItemById(w3s_placed, id) != null
    elseif what == 3 then
        call KillUnit(w3s_placed)
        return true
    endif
    return false
endfunction

function W3S_ApplyOne takes integer at returns integer
    local integer op = w3s_cmd[at]
    local unit u = W3S_Unit(w3s_cmd[at + 1])
    local unit s
    local boolean ok = false
    local integer n = 1
    local integer a
    local integer was
    if op == 1 then
        set n = 5
        if W3S_Owned(u) then
            set ok = IssuePointOrderById(u, w3s_cmd[at + 2], I2R(w3s_cmd[at + 3] - 65536), I2R(w3s_cmd[at + 4] - 65536))
        endif
    elseif op == 2 then
        set n = 4
        if W3S_Owned(u) then
            set ok = IssueTargetOrderById(u, w3s_cmd[at + 2], W3S_Unit(w3s_cmd[at + 3]))
        endif
    elseif op == 3 then
        set n = 3
        if W3S_Owned(u) then
            set ok = IssueImmediateOrderById(u, w3s_cmd[at + 2])
        endif
    elseif op == 4 then
        set n = 5
        if W3S_Owned(u) then
            set ok = W3S_Build(u, w3s_cmd[at + 2], I2R(w3s_cmd[at + 3] - 65536), I2R(w3s_cmd[at + 4] - 65536))
        endif
    elseif op == 5 then
        // a skill learned (through the code the hero has now: W3S_Skill); ok when its level rose (a learn the game
        // ignored, a skill at its last level or one the hero's level does not allow yet, had read accepted; the shim's
        // cmd_apply alike)
        set n = 3
        if W3S_Owned(u) and GetHeroSkillPoints(u) > 0 then
            set a = W3S_Skill(u, w3s_cmd[at + 2])
            set was = GetUnitAbilityLevel(u, a)
            call SelectHeroSkill(u, a)
            set ok = GetUnitAbilityLevel(u, a) > was
        endif
    elseif op == 6 then
        set n = 4
        if W3S_Owned(u) then
            set ok = IssueTargetOrderById(u, w3s_cmd[at + 2], LoadDestructableHandle(w3s_ht, w3s_cmd[at + 3], 0))
        endif
    elseif op == 7 then
        set n = 7
        if W3S_Owned(u) then
            // (an item's use ends a purchase under way, whatever the answer: a town portal's point use answers False and
            // acts, and an escape during a buy walk had left the purchase pending at home; play.BCAgent._end_buy)
            call W3S_ForgetBuy(u)
            if w3s_cmd[at + 6] != 0 then
                set ok = UnitUseItemTarget(u, UnitItemInSlot(u, w3s_cmd[at + 3]), W3S_Unit(w3s_cmd[at + 6]))
            elseif w3s_cmd[at + 4] != 0 then
                set ok = UnitUseItemPoint(u, UnitItemInSlot(u, w3s_cmd[at + 3]), I2R(w3s_cmd[at + 4] - 65536), I2R(w3s_cmd[at + 5] - 65536))
            else
                set ok = UnitUseItem(u, UnitItemInSlot(u, w3s_cmd[at + 3]))
            endif
        endif
    elseif op == 8 then
        // buy from a neutral building (a shop's item, a tavern's hero, a camp's mercenary) for the unit's player:
        // at once when the unit is in reach, else the unit walks to it and the purchase is tried every step until
        // it goes through, at most W3S_BUY_STEPS (W3S_BuyPending)
        set n = 4
        set s = W3S_Unit(w3s_cmd[at + 2])
        if W3S_Owned(u) and s != null then
            if IsUnitInRange(u, s, W3S_BUY_RANGE) and W3S_Sell(u, s, w3s_cmd[at + 3]) then
                set ok = true
            else
                set ok = IssuePointOrderById(u, 851986, GetUnitX(s), GetUnitY(s))  // (a walk there: a shop in the fog can't be
                // targeted, and a worker's right-click on a tavern could leave the tavern serving none of its player's units)
                if ok then
                    call W3S_AddBuy(u, s, w3s_cmd[at + 3], W3S_BUY_STEPS)
                endif
            endif
        endif
    elseif op == 9 then
        // a hero picks up the nearest item lying within a radius (W3S_PickUp)
        set n = 3
        if W3S_Owned(u) then
            set ok = W3S_PickUp(u, I2R(w3s_cmd[at + 2]))
        endif
    elseif op == 10 then
        // the item of a slot dropped at a point, given or sold to a unit (W3S_DropItem)
        set n = 6
        set s = null
        if w3s_cmd[at + 5] != 0 then
            set s = W3S_Unit(w3s_cmd[at + 5])
        endif
        if W3S_Owned(u) and (w3s_cmd[at + 5] == 0 or s != null) then
            set ok = W3S_DropItem(u, w3s_cmd[at + 2], I2R(w3s_cmd[at + 3] - 65536), I2R(w3s_cmd[at + 4] - 65536), s)
        endif
    elseif op == 11 then
        // a hero picks up the item lying nearest a point within a radius (W3S_PickUpAt)
        set n = 5
        if W3S_Owned(u) then
            set ok = W3S_PickUpAt(u, I2R(w3s_cmd[at + 2] - 65536), I2R(w3s_cmd[at + 3] - 65536), I2R(w3s_cmd[at + 4]))
        endif
    elseif op == 12 then
        // a neutral building's ability at a point for the unit's player (the goblin laboratory's reveal), the unit within
        // its reach, else the unit walks there
        set n = 6
        set s = W3S_Unit(w3s_cmd[at + 2])
        if W3S_Owned(u) and s != null then
            if IsUnitInRange(u, s, W3S_BUY_RANGE) then
                set ok = IssueNeutralPointOrderById(GetOwningPlayer(u), s, w3s_cmd[at + 3], I2R(w3s_cmd[at + 4] - 65536), I2R(w3s_cmd[at + 5] - 65536))
            else
                set ok = IssuePointOrderById(u, 851986, GetUnitX(s), GetUnitY(s))
            endif
        endif
    elseif op == 87 then
        // take gold and lumber from a player (an income tax; < 0: give), what it has now less them: a sale the step
        // before stays paid (an absolute set had undone it: the taxed side's walk-and-buy purchases came free)
        set n = 4
        set s = null
        call SetPlayerState(Player(W3S_Real(w3s_cmd[at + 1])), PLAYER_STATE_RESOURCE_GOLD, IMaxBJ(0, GetPlayerState(Player(W3S_Real(w3s_cmd[at + 1])), PLAYER_STATE_RESOURCE_GOLD) - (w3s_cmd[at + 2] - 65536)))
        call SetPlayerState(Player(W3S_Real(w3s_cmd[at + 1])), PLAYER_STATE_RESOURCE_LUMBER, IMaxBJ(0, GetPlayerState(Player(W3S_Real(w3s_cmd[at + 1])), PLAYER_STATE_RESOURCE_LUMBER) - (w3s_cmd[at + 3] - 65536)))
        set ok = true
    elseif op == 90 then
        set n = 4
        call SetPlayerState(Player(W3S_Real(w3s_cmd[at + 1])), PLAYER_STATE_RESOURCE_GOLD, w3s_cmd[at + 2])
        call SetPlayerState(Player(W3S_Real(w3s_cmd[at + 1])), PLAYER_STATE_RESOURCE_LUMBER, w3s_cmd[at + 3])
        set ok = true
    elseif op == 92 then
        // queue a spawn for the next restart: player, type, x, y, facing, hp per mille, hero level
        set n = 8
        if w3s_nqs < 64 then
            set w3s_qs_player[w3s_nqs] = w3s_cmd[at + 1]
            set w3s_qs_type[w3s_nqs] = w3s_cmd[at + 2]
            set w3s_qs_x[w3s_nqs] = I2R(w3s_cmd[at + 3] - 65536)
            set w3s_qs_y[w3s_nqs] = I2R(w3s_cmd[at + 4] - 65536)
            set w3s_qs_facing[w3s_nqs] = I2R(w3s_cmd[at + 5])
            set w3s_qs_hp[w3s_nqs] = w3s_cmd[at + 6]
            set w3s_qs_level[w3s_nqs] = w3s_cmd[at + 7]
            set w3s_qs_nskill[w3s_nqs] = 0
            set w3s_nqs = w3s_nqs + 1
            set ok = true
        endif
    elseif op == 93 then
        // the spawn queued last learns a skill when it spawns: ability code
        set n = 2
        if w3s_nqs > 0 and w3s_qs_nskill[w3s_nqs - 1] < W3S_QS_SKILLS then
            set w3s_qs_skill[(w3s_nqs - 1) * W3S_QS_SKILLS + w3s_qs_nskill[w3s_nqs - 1]] = w3s_cmd[at + 1]
            set w3s_qs_nskill[w3s_nqs - 1] = w3s_qs_nskill[w3s_nqs - 1] + 1
            set ok = true
        endif
    elseif op == 94 then
        set n = 2
        set ok = W3S_StartAI(W3S_Real(w3s_cmd[at + 1]))
    elseif op == 95 then
        set n = 2
        set ok = W3S_ShadowAI(W3S_Real(w3s_cmd[at + 1]))
    elseif op == 91 then
        set n = 5
        set u = CreateUnit(Player(W3S_Real(w3s_cmd[at + 1])), w3s_cmd[at + 2], I2R(w3s_cmd[at + 3] - 65536), I2R(w3s_cmd[at + 4] - 65536), 270.0)
        set ok = u != null
        if ok and w3s_agent[W3S_Real(w3s_cmd[at + 1])] then
            call RemoveGuardPosition(u)  // (a scenario's army: no AI guard post to walk back to, as a trained unit's)
        endif
    elseif op == 88 then
        // remove the neutral hostile units within a radius of a point (scenarios: an expansion's camp cleared)
        set n = 4
        set ok = true
        call W3S_ClearCreeps(I2R(w3s_cmd[at + 1] - 65536), I2R(w3s_cmd[at + 2] - 65536), I2R(w3s_cmd[at + 3]))
    elseif op == 89 then
        // a hero at a level (scenarios): player, type, x, y, level; its skill points left for its player to spend
        set n = 6
        set u = CreateUnit(Player(W3S_Real(w3s_cmd[at + 1])), w3s_cmd[at + 2], I2R(w3s_cmd[at + 3] - 65536), I2R(w3s_cmd[at + 4] - 65536), 270.0)
        if u != null and w3s_cmd[at + 5] > 1 then
            call SetHeroLevel(u, w3s_cmd[at + 5], false)
        endif
        set ok = u != null
        if ok and w3s_agent[W3S_Real(w3s_cmd[at + 1])] then
            call RemoveGuardPosition(u)  // (as op 91's)
        endif
    elseif op == 74 then
        // a unit taken out of the game (late-game starts: a start's unit the captured state replaces, a creep it had
        // killed): no death, no bounty, no drop; the pass that no longer meets it writes its "R" record
        set n = 2
        if u != null and GetUnitTypeId(u) != 0 then
            call RemoveUnit(u)
            set ok = true
        endif
    elseif op == 75 then
        // a gold mine's gold (late-game starts): unit, gold; 0: it collapses (killed, as a mine mined out; its gold 0
        // first: an entangled mine killed with gold left gave its gold mine back, and that was entangled again). It
        // counts as complete: an entangled mine a tree entangled at once (op 77's "egol") has no construction finish
        set n = 3
        if u != null and GetUnitTypeId(u) != 0 then
            call SaveBoolean(w3s_ht, GetHandleId(u), 1, false)
            call SetResourceAmount(u, w3s_cmd[at + 2])
            if w3s_cmd[at + 2] <= 0 then
                call KillUnit(u)
            endif
            set ok = true
        endif
    elseif op == 76 then
        // a player's research at a level (late-game starts): player, tech, level; the answer: it has that level now
        set n = 4
        call SetPlayerTechResearched(Player(W3S_Real(w3s_cmd[at + 1])), w3s_cmd[at + 2], w3s_cmd[at + 3])
        set ok = GetPlayerTechCount(Player(W3S_Real(w3s_cmd[at + 1])), w3s_cmd[at + 2], true) >= w3s_cmd[at + 3]
    elseif op == 77 then
        // a unit as it was in another game (late-game starts, W3S_Place): player, type, x, y, hit points and mana per
        // mille, hero level and experience
        set n = 9
        set ok = W3S_Place(W3S_Real(w3s_cmd[at + 1]), w3s_cmd[at + 2], I2R(w3s_cmd[at + 3] - 65536), I2R(w3s_cmd[at + 4] - 65536), w3s_cmd[at + 5], w3s_cmd[at + 6], w3s_cmd[at + 7], w3s_cmd[at + 8])
    elseif op == 78 then
        // the unit placed last (op 77) learns a skill, gets an item or dies (W3S_Placed): what, code
        set n = 3
        set ok = W3S_Placed(w3s_cmd[at + 1], w3s_cmd[at + 2])
    elseif op == 80 then
        set n = 1
        call W3S_VisClear()
        set ok = true
    elseif op == 81 then
        set n = 6
        set ok = W3S_VisMark(w3s_cmd[at + 1], w3s_cmd[at + 2], w3s_cmd[at + 3], w3s_cmd[at + 4], w3s_cmd[at + 5])
    elseif op == 82 then
        set n = 9
        set ok = W3S_VisLine(w3s_cmd[at + 1], w3s_cmd[at + 2], w3s_cmd[at + 3], I2R(w3s_cmd[at + 4] - 65536), I2R(w3s_cmd[at + 5] - 65536), w3s_cmd[at + 6], w3s_cmd[at + 7], w3s_cmd[at + 8])
    elseif op == 83 then
        set n = 5
        set ok = W3S_VisArea(I2R(w3s_cmd[at + 1] - 65536), I2R(w3s_cmd[at + 2] - 65536), w3s_cmd[at + 3], w3s_cmd[at + 4])
    elseif op == 84 then
        set n = 2
        // local camera only (videos): zoom out to keep split groups in view; far clipping pushed out,
        // and the camera may go past the map's edge (fights there stay in the middle of the view)
        call SetCameraField(CAMERA_FIELD_FARZ, 10000.0, 0.0)
        call SetCameraBounds(GetRectMinX(bj_mapInitialPlayableArea) - 1500.0, GetRectMinY(bj_mapInitialPlayableArea) - 1500.0, GetRectMaxX(bj_mapInitialPlayableArea) + 1500.0, GetRectMaxY(bj_mapInitialPlayableArea) + 1500.0, GetRectMinX(bj_mapInitialPlayableArea) - 1500.0, GetRectMaxY(bj_mapInitialPlayableArea) + 1500.0, GetRectMaxX(bj_mapInitialPlayableArea) + 1500.0, GetRectMinY(bj_mapInitialPlayableArea) - 1500.0)
        call SetCameraField(CAMERA_FIELD_TARGET_DISTANCE, I2R(w3s_cmd[at + 1]), W3S_CFG_STEP_S)
        set ok = true
    elseif op == 96 then
        set n = 3
        // local camera only: watching / videos, no effect on the simulation; a pan over one step
        // keeps frame-by-frame video smooth
        call PanCameraToTimed(I2R(w3s_cmd[at + 1] - 65536), I2R(w3s_cmd[at + 2] - 65536), W3S_CFG_STEP_S)
        set ok = true
    elseif op == 97 then
        set n = 1
        set w3s_end = true
        set ok = true
    elseif op == 98 then
        set n = 1
        set w3s_full = true
        set ok = true
    elseif op == 99 then
        set n = 1
        set w3s_restart = true
        set ok = true
    else
        set n = 1000000
    endif
    if ok then
        set w3s_cres[w3s_ncres] = 1
        if op == 1 or op == 2 or op == 3 or op == 4 or op == 6 or op == 9 then
            call W3S_ForgetBuy(u)  // (another order: its purchase under way given up; it had gone on, and bought later)
        endif
        if (op == 1 or op == 2 or op == 3 or op == 4 or op == 6) and w3s_shadow[GetPlayerId(GetOwningPlayer(u))] then
            call SaveInteger(w3s_lo, GetHandleId(u), 0, op)
            call SaveInteger(w3s_lo, GetHandleId(u), 1, w3s_cmd[at + 2])
            call SaveInteger(w3s_lo, GetHandleId(u), 2, w3s_cmd[at + 3])
            call SaveInteger(w3s_lo, GetHandleId(u), 3, w3s_cmd[at + 4])
            call SaveReal(w3s_lo, GetHandleId(u), 4, TimerGetElapsed(w3s_clock))
            if op == 4 and w3s_npb < 64 then
                set w3s_pb_u[w3s_npb] = u
                set w3s_npb = w3s_npb + 1
            endif
        endif
    else
        set w3s_cres[w3s_ncres] = 0
    endif
    set w3s_ncres = w3s_ncres + 1
    set u = null
    set s = null
    return n
endfunction

function W3S_ApplyChunk takes nothing returns boolean
    local integer done = 0
    loop
        exitwhen w3s_cursor >= w3s_ncmd or done >= 50
        set w3s_cursor = w3s_cursor + W3S_ApplyOne(w3s_cursor)
        set done = done + 1
    endloop
    return false
endfunction

function W3S_ReadCommands takes nothing returns nothing
    local integer i = 0
    local integer n
    set w3s_ncmd = W3S_Mbox(-1)  // the step sync (w3shim)
    if w3s_ncmd > 8000 then
        set w3s_ncmd = 8000
    endif
    set n = w3s_ncmd
    set w3s_quiet = true  // (the orders given now are the agents')
    call W3S_BuyPending()
    if w3s_capply then
        // the shim applies them all (-1), or says how many integers W3S_ApplyOne may read here (past n: what the
        // array holds there, which the steps the shim applied did not write)
        if not w3s_anyshadow and w3s_nbuy == 0 then
            set n = GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 35)
        else
            set n = GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 38)
        endif
        if n < 0 then
            set w3s_quiet = false
            return
        endif
    endif
    loop
        exitwhen i >= n
        set w3s_cmd[i] = W3S_Mbox(i + 1)
        set i = i + 1
    endloop
    set w3s_cursor = 0
    loop
        exitwhen w3s_cursor >= w3s_ncmd
        set i = w3s_cursor
        call TriggerEvaluate(w3s_act_trig)
        exitwhen w3s_cursor == i
    endloop
    set w3s_quiet = false
endfunction

//===========================================================================
// game result: melee rules (a player is defeated when its team has no structures left),
// but without removing players or showing dialogs, so the session stays alive.

function W3S_CountDecisiveEnum takes nothing returns nothing
    local unit u = GetEnumUnit()
    local integer p = GetPlayerId(GetOwningPlayer(u))
    if p < bj_MAX_PLAYERS and not IsUnitType(u, UNIT_TYPE_DEAD) and GetUnitTypeId(u) != 0 then
        if IsUnitType(u, UNIT_TYPE_TOWNHALL) then
            set w3s_halls[p] = w3s_halls[p] + 1
        elseif not IsUnitType(u, UNIT_TYPE_STRUCTURE) then
            set w3s_mobile[p] = w3s_mobile[p] + 1
        endif
    endif
    set u = null
endfunction

function W3S_CountDecisive takes nothing returns nothing
    local integer i = 0
    loop
        exitwhen i >= bj_MAX_PLAYERS
        set w3s_halls[i] = 0
        set w3s_mobile[i] = 0
        set i = i + 1
    endloop
    call ForGroup(w3s_all, function W3S_CountDecisiveEnum)
endfunction

function W3S_CheckResult takes nothing returns nothing
    local integer i = 0
    local integer j
    local integer alive = 0
    local boolean allied = true
    local player p
    if w3s_over then
        return
    endif
    if w3s_cobs and not w3s_ccheck then  // (the shim's, from the counts of its pass; the time limit here)
        set w3s_over = GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 21) == 1
        if W3S_CFG_MAX_GAME_S > 0 and not w3s_over and TimerGetElapsed(w3s_clock) >= W3S_CFG_MAX_GAME_S then
            call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 22)
            set w3s_over = true
        endif
        return
    endif
    if w3s_cser == 1 then
        // (counted in W3S_CPass)
    elseif W3S_CFG_VICTORY == 1 then
        call W3S_CountAlive()
    elseif W3S_CFG_VICTORY == 3 then
        call W3S_CountDecisive()
    endif
    loop
        exitwhen i >= bj_MAX_PLAYERS or W3S_CFG_VICTORY == 2
        set p = Player(i)
        if w3s_result[i] == 0 and GetPlayerSlotState(p) == PLAYER_SLOT_STATE_PLAYING and not IsPlayerObserver(p) and W3S_Active(i) then
            if W3S_CFG_VICTORY == 0 and MeleeGetAllyStructureCount(p) <= 0 then
                set w3s_result[i] = 2
            elseif W3S_CFG_VICTORY == 3 and (MeleeGetAllyStructureCount(p) <= 0 or (w3s_halls[i] <= 0 and w3s_mobile[i] <= 0)) then
                // melee, and also defeated with no town hall and no units left (nothing to rebuild with)
                set w3s_result[i] = 2
            elseif W3S_CFG_VICTORY == 1 and w3s_participant[i] and w3s_alive[i] <= 0 then
                set w3s_result[i] = 2
            endif
        endif
        set i = i + 1
    endloop
    // victory: all undefeated players are mutually allied
    set i = 0
    loop
        exitwhen i >= bj_MAX_PLAYERS
        if w3s_result[i] == 0 and GetPlayerSlotState(Player(i)) == PLAYER_SLOT_STATE_PLAYING and not IsPlayerObserver(Player(i)) and W3S_Active(i) then
            set alive = alive + 1
            set j = 0
            loop
                exitwhen j >= bj_MAX_PLAYERS
                if j != i and w3s_result[j] == 0 and GetPlayerSlotState(Player(j)) == PLAYER_SLOT_STATE_PLAYING and not IsPlayerObserver(Player(j)) and W3S_Active(j) then
                    if not PlayersAreCoAllied(Player(i), Player(j)) then
                        set allied = false
                    endif
                endif
                set j = j + 1
            endloop
        endif
        set i = i + 1
    endloop
    if W3S_CFG_VICTORY != 2 and (alive == 0 or allied) then
        set w3s_over = true
        set i = 0
        loop
            exitwhen i >= bj_MAX_PLAYERS
            if w3s_result[i] == 0 and GetPlayerSlotState(Player(i)) == PLAYER_SLOT_STATE_PLAYING and not IsPlayerObserver(Player(i)) and W3S_Active(i) then
                set w3s_result[i] = 1
            endif
            set i = i + 1
        endloop
    endif
    if W3S_CFG_MAX_GAME_S > 0 and not w3s_over and TimerGetElapsed(w3s_clock) >= W3S_CFG_MAX_GAME_S then
        set w3s_over = true
        set i = 0
        loop
            exitwhen i >= bj_MAX_PLAYERS
            if w3s_result[i] == 0 and GetPlayerSlotState(Player(i)) == PLAYER_SLOT_STATE_PLAYING and not IsPlayerObserver(Player(i)) and W3S_Active(i) then
                set w3s_result[i] = 3
            endif
            set i = i + 1
        endloop
    endif
    if w3s_ccheck then  // the shim's own check, then the harness's results for it to compare
        if GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 21) != 1 and W3S_CFG_MAX_GAME_S > 0 and TimerGetElapsed(w3s_clock) >= W3S_CFG_MAX_GAME_S then
            call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 22)
        endif
        set i = 0
        loop
            exitwhen i >= bj_MAX_PLAYERS
            call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 26)
            call GetPlayerTechMaxAllowed(w3s_np, 0 - (w3s_result[i] + 1))
            set i = i + 1
        endloop
        call GetPlayerTechMaxAllowed(w3s_np, W3S_MBOX - 27)
        if w3s_over then
            call GetPlayerTechMaxAllowed(w3s_np, 0 - 2)
        else
            call GetPlayerTechMaxAllowed(w3s_np, 0 - 1)
        endif
    endif
    set p = null
endfunction

//===========================================================================
// scenarios: remove everything, spawn the configured units; reset = do it again

function W3S_SpawnUnit takes integer p, integer unitType, real x, real y, real facing, integer hp returns nothing
    local unit u = CreateUnit(Player(p), unitType, x, y, facing)
    if hp > 0 then
        call BlzSetUnitMaxHP(u, hp)
        call SetUnitState(u, UNIT_STATE_LIFE, I2R(hp))
    endif
    call RemoveGuardPosition(u)
    call GroupAddUnit(w3s_all, u)
    call W3S_Track(u)
    set w3s_participant[p] = true
    set u = null
endfunction

// A queued spawn (op 92): hit points scaled to `permille` of the unit's own maximum (heroes
// included), heroes raised to `level`.
function W3S_SpawnQueued takes integer i returns nothing
    local unit u = CreateUnit(Player(w3s_qs_player[i]), w3s_qs_type[i], w3s_qs_x[i], w3s_qs_y[i], w3s_qs_facing[i])
    local integer hp
    local integer j
    if u == null then
        return
    endif
    if w3s_qs_level[i] > 1 and IsUnitType(u, UNIT_TYPE_HERO) then
        call SetHeroLevel(u, w3s_qs_level[i], false)
    endif
    set j = 0
    loop
        exitwhen j >= w3s_qs_nskill[i]
        call SelectHeroSkill(u, W3S_Skill(u, w3s_qs_skill[i * W3S_QS_SKILLS + j]))
        set j = j + 1
    endloop
    if w3s_qs_hp[i] > 0 then
        set hp = R2I(GetUnitState(u, UNIT_STATE_MAX_LIFE) * I2R(w3s_qs_hp[i]) / 1000.0 + 0.5)
        if hp < 1 then
            set hp = 1
        endif
        call BlzSetUnitMaxHP(u, hp)
        call SetUnitState(u, UNIT_STATE_LIFE, I2R(hp))
    endif
    call RemoveGuardPosition(u)
    call GroupAddUnit(w3s_all, u)
    call W3S_Track(u)
    set w3s_participant[w3s_qs_player[i]] = true
    set u = null
endfunction

function W3S_ScenarioSpawn takes nothing returns nothing
    local integer i = 0
    // @SCENARIO_SPAWN@
    loop
        exitwhen i >= w3s_nqs
        call W3S_SpawnQueued(i)
        set i = i + 1
    endloop
    set w3s_nqs = 0
endfunction

function W3S_RemoveEnum takes nothing returns nothing
    local unit u = GetEnumUnit()
    call FlushChildHashtable(w3s_ht, GetHandleId(u))
    call RemoveUnit(u)
    set u = null
endfunction

function W3S_ClearTree takes nothing returns nothing
    local destructable d = GetEnumDestructable()
    local real dx = GetDestructableX(d) - W3S_CFG_CLEAR_X
    local real dy = GetDestructableY(d) - W3S_CFG_CLEAR_Y
    if dx * dx + dy * dy <= W3S_CFG_CLEAR_R * W3S_CFG_CLEAR_R then
        call RemoveDestructable(d)
    endif
    set d = null
endfunction

function W3S_ScenarioSetup takes nothing returns nothing
    local integer i = 0
    call ForGroup(w3s_all, function W3S_RemoveEnum)
    call GroupClear(w3s_all)
    loop
        exitwhen i >= bj_MAX_PLAYERS
        set w3s_participant[i] = false
        set w3s_result[i] = 0
        set i = i + 1
    endloop
    call W3S_ScenarioSpawn()
    set w3s_nev = 0
endfunction

function W3S_ScenarioReset takes nothing returns nothing
    call W3S_ScenarioSetup()
    set w3s_full = true
    set w3s_nremoved = 0
    set w3s_seq = 0
    set w3s_first = true
    set w3s_over = false
    set w3s_ncres = 0
    call TimerStart(w3s_clock, 1000000.0, false, null)
endfunction

//===========================================================================
// melee restart in the running game (W3S_CFG_MELEE_RESET): a new game without relaunching the
// process (a launch took 6-10 s, a two-minute game at speed 3.5 s)

function W3S_Upgrade takes integer id returns nothing
    set w3s_upgrades[w3s_nupgrades] = id
    set w3s_nupgrades = w3s_nupgrades + 1
endfunction

function W3S_InitUpgrades takes nothing returns nothing
    // @UPGRADES@
endfunction

function W3S_RestoreTree takes nothing returns nothing
    local destructable d = GetEnumDestructable()
    if GetDestructableLife(d) <= 0.0 then
        call DestructableRestoreLife(d, GetDestructableMaxLife(d), false)
    endif
    set d = null
endfunction

function W3S_RememberMine takes nothing returns nothing
    local unit u = GetEnumUnit()
    if GetUnitTypeId(u) == 'ngol' then
        call SaveInteger(w3s_ht, GetHandleId(u), 9, GetResourceAmount(u))
    endif
    set u = null
endfunction

// the starting resources, after every initialization of the map (its rules may change them)
function W3S_RememberStart takes nothing returns nothing
    local integer i = 0
    call ForGroup(w3s_all, function W3S_RememberMine)
    loop
        exitwhen i >= bj_MAX_PLAYERS
        set w3s_start_gold[i] = GetPlayerState(Player(i), PLAYER_STATE_RESOURCE_GOLD)
        set w3s_start_lumber[i] = GetPlayerState(Player(i), PLAYER_STATE_RESOURCE_LUMBER)
        set i = i + 1
    endloop
endfunction

function W3S_MeleeResetPlayer takes integer i returns nothing
    local player p = Player(i)
    local integer k = 0
    local integer n
    set w3s_result[i] = 0
    if GetPlayerSlotState(p) == PLAYER_SLOT_STATE_PLAYING then
        call SetPlayerState(p, PLAYER_STATE_RESOURCE_GOLD, w3s_start_gold[i])
        call SetPlayerState(p, PLAYER_STATE_RESOURCE_LUMBER, w3s_start_lumber[i])
        call SetPlayerState(p, PLAYER_STATE_RESOURCE_HERO_TOKENS, bj_MELEE_STARTING_HERO_TOKENS)  // the first hero: free
        loop
            exitwhen k >= w3s_nupgrades
            set n = GetPlayerTechCount(p, w3s_upgrades[k], true)
            if n > 0 then
                call BlzDecPlayerTechResearched(p, w3s_upgrades[k], n)
            endif
            set k = k + 1
        endloop
        set bj_meleeTwinkedHeroes[i] = 0  // the items melee gives the first heroes
    endif
    set p = null
endfunction

// every unit goes but the gold mines (refilled): the built-in AI's towns hold on to their mines,
// and with new ones its economy and attacks stalled
function W3S_MeleeResetEnum takes nothing returns nothing
    local unit u = GetEnumUnit()
    if GetUnitTypeId(u) == 'ngol' and not IsUnitType(u, UNIT_TYPE_DEAD) then
        call SetResourceAmount(u, LoadInteger(w3s_ht, GetHandleId(u), 9))
        call GroupAddUnit(w3s_group, u)
    else
        call FlushChildHashtable(w3s_ht, GetHandleId(u))
        call RemoveUnit(u)
    endif
    set u = null
endfunction

function W3S_KeepEnum takes nothing returns nothing
    call GroupAddUnit(w3s_all, GetEnumUnit())
endfunction

// the starting units of the current game's players (W3S_CFG_PAIRS; the map's main calls it in
// place of MeleeStartingUnits, which makes every player's)
function W3S_StartingUnits takes nothing returns nothing
    local integer i = 2 * w3s_pair
    local player p
    loop
        exitwhen i >= 2 * w3s_pair + 2
        set p = Player(i)
        if GetPlayerSlotState(p) == PLAYER_SLOT_STATE_PLAYING then
            call MeleeStartingUnitsForPlayer(GetPlayerRace(p), p, GetStartLocationLoc(GetPlayerStartLocation(p)), true)
        endif
        set i = i + 1
    endloop
    set p = null
endfunction

function W3S_SweepEnum takes nothing returns nothing
    call RemoveUnit(GetEnumUnit())
endfunction

function W3S_SweepItem takes nothing returns nothing
    call RemoveItem(GetEnumItem())
endfunction

function W3S_RegrowTree takes nothing returns nothing  // (also the ones half cut: a tree's life is its lumber)
    local destructable d = GetEnumDestructable()
    if GetDestructableLife(d) <= 0.0 then
        call DestructableRestoreLife(d, GetDestructableMaxLife(d), false)
    else
        call SetDestructableLife(d, GetDestructableMaxLife(d))
    endif
    set d = null
endfunction

// The next game of this load, for the next two players (W3S_CFG_PAIRS), in three ticks of the game
// as a load has them: (1) nothing of the last game stays (its units, corpses and items; the trees
// regrow, the blight goes); (2) a tick later, when the engine has put back the gold mines from under
// the haunted and entangled ones it removed, those go too, and the map makes its mines and creeps
// and the new players' starting units, and the built-in AI starts; (3) another tick later, when the
// starting units have settled (the undead's mine haunted, the night elves' entangled), the first
// step. No game time passes between them.
function W3S_PairClear takes nothing returns nothing
    local integer i = 2 * w3s_pair
    call PauseTimer(w3s_timer)
    loop
        exitwhen i >= 2 * w3s_pair + 2
        if not w3s_agent[i] then
            call PauseCompAI(Player(i), true)  // (its script goes on without units otherwise)
        endif
        set i = i + 1
    endloop
    call ForGroup(w3s_all, function W3S_SweepEnum)
    call GroupClear(w3s_all)
    call GroupClear(w3s_group)
    call GroupEnumUnitsInRect(w3s_group, GetWorldBounds(), null)  // (what was no longer tracked: corpses)
    call ForGroup(w3s_group, function W3S_SweepEnum)
    call GroupClear(w3s_group)
    call EnumItemsInRect(bj_mapInitialPlayableArea, null, function W3S_SweepItem)
    call EnumDestructablesInRect(bj_mapInitialPlayableArea, null, function W3S_RegrowTree)
    call SetBlightRect(Player(2 * w3s_pair), bj_mapInitialPlayableArea, false)  // (the undead's blight outlives its buildings)
    call SetBlightRect(Player(2 * w3s_pair + 1), bj_mapInitialPlayableArea, false)
endfunction

function W3S_MeleeReset takes nothing returns nothing
    local integer i = 0
    if W3S_CFG_OBS_FULL then
        call GroupClear(w3s_corpses)
        call FlushParentHashtable(w3s_cht)
        set w3s_cht = InitHashtable()
        set w3s_ncids = 0
    endif
    if W3S_CFG_PAIRS > 1 then
        call W3S_PairClear()
        return  // (W3S_PairMake and the first step follow, a tick apart: see W3S_PairClear)
    else
        call GroupClear(w3s_group)
        call ForGroup(w3s_all, function W3S_MeleeResetEnum)
        call GroupClear(w3s_all)
        call ForGroup(w3s_group, function W3S_KeepEnum)
        call GroupClear(w3s_group)
        call EnumDestructablesInRect(bj_mapInitialPlayableArea, null, function W3S_RestoreTree)
        call ExecuteFunc(W3S_CFG_MELEE_RESET)  // the map's creeps
        loop
            exitwhen i >= bj_MAX_PLAYERS
            call W3S_MeleeResetPlayer(i)
            set i = i + 1
        endloop
        call MeleeStartingUnits()  // town halls and workers (undead: the haunted mine on the new mine)
        call SetFloatGameState(GAME_STATE_TIME_OF_DAY, bj_MELEE_STARTING_TOD)
        // the built-in AI anew: kept running, its engine state still held the old game's towns and
        // attack groups (an army that never left its base, an AI building 39 buildings at 14 supply)
        call ExecuteFunc("W3S_StartingAI")
    endif
    set w3s_nev = 0
    set w3s_niss = 0
    set w3s_full = true
    set w3s_nremoved = 0
    set w3s_seq = 0
    set w3s_first = true
    set w3s_over = false
    set w3s_ncres = 0
    call TimerStart(w3s_clock, 1000000.0, false, null)
endfunction

// Scripted opponent: idle units attack-move to the nearest enemy.
function W3S_ScriptedUnit takes unit u returns nothing
    local unit best = null
    local unit v
    local real bd = 1000000000.0
    local real d
    local integer i = 0
    loop
        exitwhen i >= w3s_nunits
        set v = w3s_units[i]
        if v != null and IsUnitEnemy(v, GetOwningPlayer(u)) and not IsUnitType(v, UNIT_TYPE_DEAD) and GetPlayerId(GetOwningPlayer(v)) < bj_MAX_PLAYERS then
            set d = (GetUnitX(v) - GetUnitX(u)) * (GetUnitX(v) - GetUnitX(u)) + (GetUnitY(v) - GetUnitY(u)) * (GetUnitY(v) - GetUnitY(u))
            if d < bd then
                set bd = d
                set best = v
            endif
        endif
        set i = i + 1
    endloop
    if best != null then
        call IssuePointOrderById(u, 851983, GetUnitX(best), GetUnitY(best))
    endif
    set best = null
    set v = null
endfunction

function W3S_ScriptedChunk takes nothing returns boolean
    local unit u
    local integer stop = w3s_cursor + 10
    if stop > w3s_nunits then
        set stop = w3s_nunits
    endif
    loop
        exitwhen w3s_cursor >= stop
        set u = w3s_units[w3s_cursor]
        if w3s_scripted[GetPlayerId(GetOwningPlayer(u))] and not IsUnitType(u, UNIT_TYPE_DEAD) and GetUnitCurrentOrder(u) == 0 and not IsUnitType(u, UNIT_TYPE_STRUCTURE) then
            call W3S_ScriptedUnit(u)
        endif
        set w3s_cursor = w3s_cursor + 1
    endloop
    set u = null
    return false
endfunction

function W3S_RunScripted takes nothing returns nothing
    local integer before
    local trigger t
    if W3S_CFG_SCRIPTED_MASK == 0 then
        return
    endif
    set w3s_nunits = 0
    set w3s_cursor = 0
    call ForGroup(w3s_all, function W3S_EnumAdd)
    set t = CreateTrigger()
    call TriggerAddCondition(t, Condition(function W3S_ScriptedChunk))
    loop
        exitwhen w3s_cursor >= w3s_nunits
        set before = w3s_cursor
        call TriggerEvaluate(t)
        exitwhen w3s_cursor == before
    endloop
    call DestroyTrigger(t)
    set t = null
endfunction

//===========================================================================
// step

// the agent's last order to a unit again (W3S_ShadowRestore); false: none, or the game refused it
function W3S_Reissue takes unit u, integer cur returns boolean
    local integer h = GetHandleId(u)
    local integer op
    local integer o
    local unit u2
    local boolean ok
    if not HaveSavedInteger(w3s_lo, h, 0) then
        return false
    endif
    set op = LoadInteger(w3s_lo, h, 0)
    set o = LoadInteger(w3s_lo, h, 1)
    if op == 1 then
        return IssuePointOrderById(u, o, I2R(LoadInteger(w3s_lo, h, 2) - 65536), I2R(LoadInteger(w3s_lo, h, 3) - 65536))
    elseif op == 2 then
        return IssueTargetOrderById(u, o, W3S_Unit(LoadInteger(w3s_lo, h, 2)))
    elseif op == 3 then
        return o < W3S_TYPE_CODE and IssueImmediateOrderById(u, o)  // (never a building's training again)
    elseif op == 4 then  // on its way to build (no building of it yet: W3S_ShadowBuilt), for at most 60 s
        return TimerGetElapsed(w3s_clock) - LoadReal(w3s_lo, h, 4) < 60.0 and W3S_Build(u, o, I2R(LoadInteger(w3s_lo, h, 2) - 65536), I2R(LoadInteger(w3s_lo, h, 3) - 65536))
    elseif op == 8 then  // building it (human, orc; the undead's and night elves' are done at the start)
        set u2 = W3S_Unit(LoadInteger(w3s_lo, h, 2))
        set ok = u2 != null and LoadBoolean(w3s_ht, GetHandleId(u2), 1) and IssueTargetOrderById(u, 852024, u2)  // repair
        set u2 = null
        return ok
    elseif op == 6 then
        return IssueTargetOrderById(u, o, LoadDestructableHandle(w3s_ht, LoadInteger(w3s_lo, h, 2), 0))
    endif
    return false
endfunction

// the advisor's orders of this instant undone (a 0 s timer: they have been carried out). An order's
// cost: what its player held at its event less what it held at its next event (or now).
function W3S_ShadowRestore takes nothing returns nothing
    local integer i = w3s_nun - 1
    local integer p
    local unit u
    set w3s_quiet = true
    set p = 0
    loop
        exitwhen p >= bj_MAX_PLAYERS
        set w3s_un_g[p] = GetPlayerState(Player(p), PLAYER_STATE_RESOURCE_GOLD)
        set w3s_un_l[p] = GetPlayerState(Player(p), PLAYER_STATE_RESOURCE_LUMBER)
        set p = p + 1
    endloop
    loop
        exitwhen i < 0
        set u = w3s_un_u[i]
        set p = GetPlayerId(GetOwningPlayer(u))
        if GetUnitTypeId(u) != 0 and not IsUnitType(u, UNIT_TYPE_DEAD) then
            if w3s_un_kind[i] == 3 then  // a hero skill: unlearned, the point back
                if GetUnitAbilityLevel(u, w3s_un_order[i]) > 1 then
                    call DecUnitAbilityLevel(u, w3s_un_order[i])
                else
                    call UnitRemoveAbility(u, w3s_un_order[i])
                endif
                call UnitModifySkillPoints(u, 1)
            elseif IsUnitType(u, UNIT_TYPE_STRUCTURE) then
                if w3s_un_order[i] >= W3S_TYPE_CODE then
                    if w3s_un_g[p] < w3s_un_gold[i] or w3s_un_l[p] < w3s_un_lumber[i] then
                        call IssueImmediateOrderById(u, 851976)  // cancel: the last thing queued, its cost back
                    endif
                elseif w3s_un_order[i] == 852082 then  // townbellon: workers to militia
                    call IssueImmediateOrderById(u, 852083)  // townbelloff
                elseif w3s_un_order[i] == 852099 then  // battlestations: peons into the burrows
                    call IssueImmediateOrderById(u, 852113)  // standdown
                else
                    call W3S_Reissue(u, w3s_un_cur[i])  // (a rally point: the agent's, if it set one)
                endif
            elseif not W3S_Reissue(u, w3s_un_cur[i]) then
                call IssueImmediateOrderById(u, 851972)  // stop
            endif
        endif
        set w3s_un_g[p] = w3s_un_gold[i]
        set w3s_un_l[p] = w3s_un_lumber[i]
        set w3s_un_u[i] = null
        set i = i - 1
    endloop
    set w3s_nun = 0
    set w3s_quiet = false
    set u = null
endfunction

function W3S_ShadowUndo takes unit u, integer order, integer kind returns nothing
    local player p = GetOwningPlayer(u)
    if w3s_nun >= 400 then
        return
    endif
    set w3s_un_u[w3s_nun] = u
    set w3s_un_order[w3s_nun] = order
    set w3s_un_kind[w3s_nun] = kind
    set w3s_un_cur[w3s_nun] = GetUnitCurrentOrder(u)
    set w3s_un_gold[w3s_nun] = GetPlayerState(p, PLAYER_STATE_RESOURCE_GOLD)
    set w3s_un_lumber[w3s_nun] = GetPlayerState(p, PLAYER_STATE_RESOURCE_LUMBER)
    set w3s_nun = w3s_nun + 1
    if w3s_nun == 1 then
        call TimerStart(w3s_un_timer, 0.0, false, function W3S_ShadowRestore)
    endif
    set p = null
endfunction

// the agent's worker on its way to build, or building (human, orc: the building waits without it)
function W3S_Builder takes unit u returns boolean
    local integer op = LoadInteger(w3s_lo, GetHandleId(u), 0)
    if op == 4 then
        return TimerGetElapsed(w3s_clock) - LoadReal(w3s_lo, GetHandleId(u), 4) < 60.0
    endif
    return op == 8 and LoadBoolean(w3s_ht, LoadInteger(w3s_lo, GetHandleId(u), 2), 1)
endfunction

// a unit the advisor gave an order that moves it (not one that spends or builds): undone at the
// next step, before the observation (W3S_ShadowSettle), once: undone at once, a unit the advisor
// orders again and again (a fight, a repair) lost every attack swing and a worker its trips
function W3S_ShadowTouch takes unit u returns nothing
    local integer h = GetHandleId(u)
    if LoadInteger(w3s_lo, h, 7) == w3s_seq + 1 or w3s_ntu >= 400 then
        return
    endif
    call SaveInteger(w3s_lo, h, 7, w3s_seq + 1)
    set w3s_tu_u[w3s_ntu] = u
    set w3s_ntu = w3s_ntu + 1
endfunction

function W3S_ShadowSettle takes nothing returns nothing
    local integer i = 0
    local unit u
    set w3s_quiet = true
    loop
        exitwhen i >= w3s_ntu
        set u = w3s_tu_u[i]
        if GetUnitTypeId(u) != 0 and not IsUnitType(u, UNIT_TYPE_DEAD) then
            if IsUnitType(u, UNIT_TYPE_STRUCTURE) then
                call W3S_Reissue(u, 0)  // (a rally point: the agent's, if it set one)
            elseif not W3S_Reissue(u, 0) then
                call IssueImmediateOrderById(u, 851972)  // stop
            endif
        endif
        set w3s_tu_u[i] = null
        set i = i + 1
    endloop
    set w3s_ntu = 0
    set w3s_quiet = false
    set u = null
endfunction

// (W3S_CFG_OBS_FULL) a corpse: a dead unit (not a hero, a building, a summon or an image) lies until it decays (~90 s)
// or is used (raise dead, cannibalize, a meat wagon), and the harness's own pass drops it at its death. Event 106 (the
// unit, its x and y) at its death; then each step W3S_CorpseEnum: 108 (the unit, the seers that see its place, as the
// units' visibility bits) when that changed, 107 (the unit) when it is gone: alive again, hidden, or (W3S_CorpseSweep) no
// longer met by ForGroup, which skips a removed unit (a corpse decayed or used: no 107 had ever come, the corpses stayed
// in the observation for obsfull.CORPSE_SECONDS and their handle ids went to new units meanwhile)
function W3S_CorpseAdd takes unit u returns nothing
    if IsUnitType(u, UNIT_TYPE_HERO) or IsUnitType(u, UNIT_TYPE_STRUCTURE) or IsUnitType(u, UNIT_TYPE_SUMMONED) or IsUnitIllusion(u) then
        return
    endif
    call GroupAddUnit(w3s_corpses, u)
    call SaveInteger(w3s_cht, GetHandleId(u), 0, -1)
    if w3s_ncids < 8000 then
        set w3s_cids[w3s_ncids] = GetHandleId(u)
        set w3s_ncids = w3s_ncids + 1
    endif
    call W3S_Ev(106, GetHandleId(u), R2I(GetUnitX(u)), R2I(GetUnitY(u)))
endfunction

function W3S_CorpseEnum takes nothing returns nothing
    local unit u = GetEnumUnit()
    local integer hid = GetHandleId(u)
    local integer bits = 0
    local integer k = 0
    local real x
    local real y
    if GetUnitTypeId(u) == 0 or not IsUnitType(u, UNIT_TYPE_DEAD) or IsUnitHidden(u) then
        call GroupRemoveUnit(w3s_corpses, u)
        call FlushChildHashtable(w3s_cht, hid)
        call W3S_Ev(107, hid, 0, 0)
        set u = null
        return
    endif
    call SaveInteger(w3s_cht, hid, 1, w3s_seq + 1)  // (met this step: W3S_CorpseSweep)
    set x = GetUnitX(u)
    set y = GetUnitY(u)
    loop
        exitwhen k >= w3s_nseer
        if IsVisibleToPlayer(x, y, w3s_seer_p[k]) then
            set bits = bits + w3s_seer_bit[k]
        endif
        set k = k + 1
    endloop
    if w3s_full or LoadInteger(w3s_cht, hid, 0) != bits then
        call SaveInteger(w3s_cht, hid, 0, bits)
        call W3S_Ev(108, hid, bits, 0)
    endif
    set u = null
endfunction

// (after W3S_CorpseEnum's pass) the corpses it did not meet this step: removed from the game, 107 each
function W3S_CorpseSweep takes nothing returns nothing
    local integer i = 0
    local integer hid
    loop
        exitwhen i >= w3s_ncids
        set hid = w3s_cids[i]
        if HaveSavedInteger(w3s_cht, hid, 0) and LoadInteger(w3s_cht, hid, 1) == w3s_seq + 1 then
            set i = i + 1
        else
            if HaveSavedInteger(w3s_cht, hid, 0) then  // (not 107 already: W3S_CorpseEnum's flush)
                call FlushChildHashtable(w3s_cht, hid)
                call W3S_Ev(107, hid, 0, 0)
            endif
            set w3s_ncids = w3s_ncids - 1
            set w3s_cids[i] = w3s_cids[w3s_ncids]
        endif
    endloop
endfunction

function W3S_Step takes nothing returns nothing
    if w3s_first then
        call W3S_CSerInit()
    endif
    call W3S_RunScripted()
    if w3s_ntu > 0 then
        call W3S_ShadowSettle()  // (the units as the agents left them, in the observation)
    endif
    if w3s_cser == 1 then
        call W3S_CPass()
    endif
    call W3S_CheckResult()
    if W3S_CFG_OBS_FULL then
        call ForGroup(w3s_corpses, function W3S_CorpseEnum)
        call W3S_CorpseSweep()
    endif
    call W3S_WriteObs()
    set w3s_first = false
    set w3s_seq = w3s_seq + 1
    call W3S_ReadCommands()
    if w3s_vis_on then
        call W3S_VisTick()  // new markers: in place before the next frame is drawn
    endif
    if w3s_end then
        // end the game normally so the engine finalises the replay (LastReplay.w3g)
        set w3s_end = false
        call PauseTimer(w3s_timer)
        call EndGame(false)
        return
    endif
    if w3s_restart then
        set w3s_restart = false
        if W3S_CFG_SCENARIO then
            call W3S_ScenarioReset()
        elseif W3S_CFG_MELEE_RESET != "" and (W3S_CFG_PAIRS <= 1 or w3s_pair + 1 < W3S_CFG_PAIRS) then
            call W3S_MeleeReset()
            // the new game's first observation right away, as after a load: a step later the workers
            // were on their way, the built-in AI had spent its first gold, and the agent had lost its
            // first orders (a policy that opens with an altar then never built one)
            call ExecuteFunc("W3S_StepNow")
        else
            call PauseTimer(w3s_timer)
            call RestartGame(false)
        endif
    endif
endfunction

// W3S_CFG_PAIRS: a game's units as its first step finds them, the same after a load and for a later
// pair of players: what an enumeration gives (not the hidden ones: the gold mine under an entangled
// one; not one being removed: the mine the undead's haunted one replaced), with nothing recorded of
// how they were made (the entangled mine's "construction")
function W3S_Retrack takes nothing returns nothing
    if W3S_CFG_PAIRS <= 1 then
        return
    endif
    call GroupClear(w3s_all)
    call FlushParentHashtable(w3s_ht)
    set w3s_ht = InitHashtable()
    call FlushParentHashtable(w3s_lo)
    set w3s_lo = InitHashtable()
    call GroupClear(w3s_group)
    call GroupEnumUnitsInRect(w3s_group, GetWorldBounds(), null)
    call ForGroup(w3s_group, function W3S_AddUnit)
    call GroupClear(w3s_group)
    set w3s_nev = 0
    set w3s_niss = 0
endfunction

function W3S_FirstStep takes nothing returns nothing
    call W3S_RememberStart()
    call W3S_InitUpgrades()
    call W3S_Retrack()
    call W3S_Step()
    call TimerStart(w3s_timer, W3S_CFG_STEP_S, true, function W3S_Step)
endfunction

function W3S_StepAgain takes nothing returns nothing
    call W3S_Retrack()
    call W3S_Step()
    call TimerStart(w3s_timer, W3S_CFG_STEP_S, true, function W3S_Step)
endfunction

// (2) of W3S_PairClear
function W3S_PairMake takes nothing returns nothing
    call GroupClear(w3s_group)
    call GroupEnumUnitsInRect(w3s_group, GetWorldBounds(), null)
    call ForGroup(w3s_group, function W3S_SweepEnum)
    call GroupClear(w3s_group)
    set w3s_pair = w3s_pair + 1
    call ExecuteFunc("W3S_DuelMines")
    call ExecuteFunc(W3S_CFG_MELEE_RESET)  // the map's creeps
    call W3S_StartingUnits()
    call SetFloatGameState(GAME_STATE_TIME_OF_DAY, bj_MELEE_STARTING_TOD)
    call W3S_Seers()
    call ExecuteFunc("W3S_StartingAI")
    set w3s_nev = 0
    set w3s_niss = 0
    set w3s_full = true
    set w3s_nremoved = 0
    set w3s_seq = 0
    set w3s_first = true
    set w3s_over = false
    set w3s_ncres = 0
    call TimerStart(w3s_clock, 1000000.0, false, null)
    call TimerStart(w3s_timer, 0.0, false, function W3S_StepAgain)
endfunction

function W3S_StepNow takes nothing returns nothing
    call PauseTimer(w3s_timer)
    if W3S_CFG_PAIRS > 1 then
        call TimerStart(w3s_timer, 0.0, false, function W3S_PairMake)
    else
        call TimerStart(w3s_timer, 0.0, false, function W3S_StepAgain)
    endif
endfunction

//===========================================================================
// events

function W3S_OnDeath takes nothing returns boolean
    call W3S_Ev(1, GetHandleId(GetTriggerUnit()), W3S_Hid(GetKillingUnit()), GetUnitTypeId(GetTriggerUnit()))
    if W3S_CFG_OBS_FULL then
        call W3S_CorpseAdd(GetTriggerUnit())
    endif
    return false
endfunction

// an advised player's building started: its builder (the agent's build order of that type there)
// builds it now (op 8), or is done with it
function W3S_ShadowBuilt takes unit s returns nothing
    local integer i = 0
    local unit w
    local integer h
    loop
        exitwhen i >= w3s_npb
        set w = w3s_pb_u[i]
        set h = GetHandleId(w)
        if GetUnitTypeId(w) == 0 or IsUnitType(w, UNIT_TYPE_DEAD) or LoadInteger(w3s_lo, h, 0) != 4 or TimerGetElapsed(w3s_clock) - LoadReal(w3s_lo, h, 4) >= 60.0 then
            set w3s_npb = w3s_npb - 1  // (no longer on its way to build)
            set w3s_pb_u[i] = w3s_pb_u[w3s_npb]
            set w3s_pb_u[w3s_npb] = null
        elseif GetOwningPlayer(w) == GetOwningPlayer(s) and LoadInteger(w3s_lo, h, 1) == GetUnitTypeId(s) and RAbsBJ(I2R(LoadInteger(w3s_lo, h, 2) - 65536) - GetUnitX(s)) < 320.0 and RAbsBJ(I2R(LoadInteger(w3s_lo, h, 3) - 65536) - GetUnitY(s)) < 320.0 then
            call SaveInteger(w3s_lo, h, 0, 8)
            call SaveInteger(w3s_lo, h, 2, GetHandleId(s))
            set w3s_npb = w3s_npb - 1
            set w3s_pb_u[i] = w3s_pb_u[w3s_npb]
            set w3s_pb_u[w3s_npb] = null
            set w = null
            return
        else
            set i = i + 1
        endif
    endloop
    set w = null
endfunction

function W3S_OnConstructStart takes nothing returns boolean
    local unit u = GetConstructingStructure()
    call SaveBoolean(w3s_ht, GetHandleId(u), 1, true)
    call W3S_Track(u)
    if w3s_shadow[GetPlayerId(GetOwningPlayer(u))] then
        call W3S_ShadowBuilt(u)
    endif
    call W3S_Ev(2, GetHandleId(u), GetUnitTypeId(u), 0)
    set u = null
    return false
endfunction

function W3S_OnConstructFinish takes nothing returns boolean
    local unit u = GetConstructedStructure()
    call SaveBoolean(w3s_ht, GetHandleId(u), 1, false)
    call W3S_Ev(3, GetHandleId(u), GetUnitTypeId(u), 0)
    set u = null
    return false
endfunction

function W3S_OnConstructCancel takes nothing returns boolean
    call W3S_Ev(4, GetHandleId(GetCancelledStructure()), 0, 0)
    return false
endfunction

function W3S_OnTrainStart takes nothing returns boolean
    call W3S_Ev(5, GetHandleId(GetTriggerUnit()), GetTrainedUnitType(), 0)
    return false
endfunction

function W3S_OnTrainFinish takes nothing returns boolean
    call W3S_Track(GetTrainedUnit())
    if w3s_agent[GetPlayerId(GetOwningPlayer(GetTrainedUnit()))] or w3s_scripted[GetPlayerId(GetOwningPlayer(GetTrainedUnit()))] then
        call RemoveGuardPosition(GetTrainedUnit())  // (a computer slot's new unit gets an AI guard post where it was
        // made, and the engine attack-moves it back there from anywhere: 1,209 times in 18 games, engine notes)
    endif
    if w3s_shadow[GetPlayerId(GetOwningPlayer(GetTrainedUnit()))] then
        call SaveReal(w3s_lo, GetHandleId(GetTrainedUnit()), 9, TimerGetElapsed(w3s_clock))
    endif
    call W3S_Ev(6, GetHandleId(GetTriggerUnit()), GetHandleId(GetTrainedUnit()), GetUnitTypeId(GetTrainedUnit()))
    return false
endfunction

function W3S_OnTrainCancel takes nothing returns boolean
    call W3S_Ev(7, GetHandleId(GetTriggerUnit()), GetTrainedUnitType(), 0)
    return false
endfunction

function W3S_OnResearchStart takes nothing returns boolean
    call W3S_Ev(8, GetHandleId(GetTriggerUnit()), GetResearched(), 0)
    return false
endfunction

function W3S_OnResearchFinish takes nothing returns boolean
    call W3S_Ev(9, GetHandleId(GetTriggerUnit()), GetResearched(), GetPlayerTechCount(GetOwningPlayer(GetTriggerUnit()), GetResearched(), true))
    return false
endfunction

function W3S_OnResearchCancel takes nothing returns boolean
    call W3S_Ev(10, GetHandleId(GetTriggerUnit()), GetResearched(), 0)
    return false
endfunction

function W3S_OnUpgradeStart takes nothing returns boolean
    call SaveBoolean(w3s_ht, GetHandleId(GetTriggerUnit()), 2, true)
    call W3S_Ev(11, GetHandleId(GetTriggerUnit()), GetUnitTypeId(GetTriggerUnit()), 0)
    return false
endfunction

function W3S_OnUpgradeFinish takes nothing returns boolean
    call SaveBoolean(w3s_ht, GetHandleId(GetTriggerUnit()), 2, false)
    call W3S_Ev(12, GetHandleId(GetTriggerUnit()), GetUnitTypeId(GetTriggerUnit()), 0)
    return false
endfunction

function W3S_OnUpgradeCancel takes nothing returns boolean
    call SaveBoolean(w3s_ht, GetHandleId(GetTriggerUnit()), 2, false)
    call W3S_Ev(13, GetHandleId(GetTriggerUnit()), GetUnitTypeId(GetTriggerUnit()), 0)
    return false
endfunction

function W3S_OnHeroLevel takes nothing returns boolean
    call W3S_Ev(14, GetHandleId(GetTriggerUnit()), GetHeroLevel(GetTriggerUnit()), 0)
    return false
endfunction

function W3S_OnSpell takes nothing returns boolean
    local integer k = 0
    local integer bits = 0
    local real x
    local real y
    call W3S_Ev(15, GetHandleId(GetTriggerUnit()), GetSpellAbilityId(), W3S_Hid(GetSpellTargetUnit()))
    if W3S_CFG_OBS_FULL then  // (the spell's point, and the seers that see it: an area spell in progress, obsfull.py)
        set x = GetSpellTargetX()
        set y = GetSpellTargetY()
        loop
            exitwhen k >= w3s_nseer
            if IsVisibleToPlayer(x, y, w3s_seer_p[k]) then
                set bits = bits + w3s_seer_bit[k]
            endif
            set k = k + 1
        endloop
        call W3S_Ev(104, GetHandleId(GetTriggerUnit()), R2I(x), R2I(y))
        call W3S_Ev(109, GetHandleId(GetTriggerUnit()), GetSpellAbilityId(), bits)
    endif
    return false
endfunction

function W3S_OnSummon takes nothing returns boolean
    call W3S_Track(GetSummonedUnit())
    if w3s_agent[GetPlayerId(GetOwningPlayer(GetSummonedUnit()))] or w3s_scripted[GetPlayerId(GetOwningPlayer(GetSummonedUnit()))] then
        call RemoveGuardPosition(GetSummonedUnit())  // (as a trained unit's)
    endif
    call W3S_Ev(17, GetHandleId(GetSummoningUnit()), GetHandleId(GetSummonedUnit()), GetUnitTypeId(GetSummonedUnit()))
    return false
endfunction

function W3S_OnReviveFinish takes nothing returns boolean
    local unit u = GetRevivingUnit()
    if u != null and (w3s_agent[GetPlayerId(GetOwningPlayer(u))] or w3s_scripted[GetPlayerId(GetOwningPlayer(u))]) then
        call RemoveGuardPosition(u)  // (a computer slot's revived hero: no guard post to walk back to; bug finder 2026-11-05)
    endif
    set u = null
    return false
endfunction

function W3S_OnSell takes nothing returns boolean
    local unit u = GetSoldUnit()
    if u != null and (w3s_agent[GetPlayerId(GetOwningPlayer(u))] or w3s_scripted[GetPlayerId(GetOwningPlayer(u))]) then
        call RemoveGuardPosition(u)  // (a tavern's hero or a mercenary bought by a computer slot: as a trained unit's)
    endif
    set u = null
    return false
endfunction

function W3S_OnItemPickup takes nothing returns boolean
    local item it = GetManipulatedItem()
    local integer seen = w3s_seq - LoadInteger(w3s_ht, GetHandleId(it), 9)
    local integer ground = 0
    if HaveSavedInteger(w3s_ht, GetHandleId(it), 9) and seen >= 0 and seen <= 2 then
        set ground = 1  // (it lay on the ground the last steps: not a purchase)
    endif
    call RemoveSavedInteger(w3s_ht, GetHandleId(it), 9)
    call W3S_Ev(18, GetHandleId(GetTriggerUnit()), GetItemTypeId(it), ground)
    set it = null
    return false
endfunction

// an order (or hero skill) of a built-in AI player, recorded for the next observation; of an
// advisor (W3S_ShadowAI) also undone
function W3S_Issued takes unit u, integer order, integer kind, real x, real y, integer target returns nothing
    local integer p = GetPlayerId(GetOwningPlayer(u))
    local integer k = w3s_niss * 6
    if p >= bj_MAX_PLAYERS or w3s_scripted[p] then
        return
    endif
    if w3s_agent[p] then
        if not w3s_shadow[p] or w3s_quiet then
            return
        endif
        // the engine's own orders (fullgame.features.DROPPED_ORDERS: a worker going back to its mine or
        // home with its load, autocasts) are no advice: undone, a harvester was stopped again and again
        if order == 851974 or order == 852660 or order == 852017 or order == 852020 or order == 852157 or order == 852131 then
            return
        endif
        if HaveSavedReal(w3s_lo, GetHandleId(u), 9) then  // trained this instant: the engine sends it to the rally point
            if LoadReal(w3s_lo, GetHandleId(u), 9) == TimerGetElapsed(w3s_clock) then
                call RemoveSavedReal(w3s_lo, GetHandleId(u), 9)
                return
            endif
            call RemoveSavedReal(w3s_lo, GetHandleId(u), 9)
        endif
        if kind == 3 or order >= W3S_TYPE_CODE or order == 852082 or order == 852099 or W3S_Builder(u) then
            call W3S_ShadowUndo(u, order, kind)  // spends, builds, sticks, or stops a building: undone at once
        else
            call W3S_ShadowTouch(u)
        endif
    endif
    if w3s_niss >= 1300 or GetPlayerController(Player(p)) != MAP_CONTROL_COMPUTER then
        return
    endif
    set w3s_iss[k] = GetHandleId(u)
    set w3s_iss[k + 1] = order
    set w3s_iss[k + 2] = kind
    set w3s_iss[k + 3] = R2I(x)
    set w3s_iss[k + 4] = R2I(y)
    set w3s_iss[k + 5] = target
    set w3s_niss = w3s_niss + 1
endfunction

function W3S_OnIssuedOrder takes nothing returns boolean
    call W3S_Issued(GetTriggerUnit(), GetIssuedOrderId(), 0, 0.0, 0.0, 0)
    return false
endfunction

function W3S_OnIssuedPoint takes nothing returns boolean
    call W3S_Issued(GetTriggerUnit(), GetIssuedOrderId(), 1, GetOrderPointX(), GetOrderPointY(), 0)
    return false
endfunction

function W3S_OnIssuedTarget takes nothing returns boolean
    local widget w = GetOrderTarget()
    local integer id = 0
    if GetOrderTargetUnit() != null then
        set id = GetHandleId(GetOrderTargetUnit())
    elseif GetOrderTargetDestructable() != null then
        set id = GetHandleId(GetOrderTargetDestructable())
    elseif GetOrderTargetItem() != null then
        set id = GetHandleId(GetOrderTargetItem())
    endif
    call W3S_Issued(GetTriggerUnit(), GetIssuedOrderId(), 2, GetWidgetX(w), GetWidgetY(w), id)
    set w = null
    return false
endfunction

function W3S_OnHeroSkill takes nothing returns boolean
    call W3S_Issued(GetTriggerUnit(), GetLearnedSkill(), 3, 0.0, 0.0, 0)
    return false
endfunction

function W3S_Reg takes playerunitevent e, code c returns nothing
    local trigger t = CreateTrigger()
    local integer i = 0
    loop
        exitwhen i >= bj_MAX_PLAYER_SLOTS
        call TriggerRegisterPlayerUnitEvent(t, Player(i), e, null)
        set i = i + 1
    endloop
    call TriggerAddCondition(t, Condition(c))
    set t = null
endfunction

//===========================================================================
// setup

function W3S_Configure takes nothing returns nothing
    local integer i = 0
    if w3s_configured then
        return
    endif
    set w3s_configured = true
    loop
        exitwhen i >= bj_MAX_PLAYERS
        set w3s_agent[i] = ModuloInteger(W3S_CFG_AGENT_MASK / W3S_Pow2(i), 2) == 1
        set w3s_scripted[i] = ModuloInteger(W3S_CFG_SCRIPTED_MASK / W3S_Pow2(i), 2) == 1
        set i = i + 1
    endloop
    call W3S_Seers()
endfunction

// Melee AI for computer players that are not controlled by an agent. Agent and scripted
// computer players get no AI and no AI guard positions (their units would stay tethered to them).
function W3S_StartingAI takes nothing returns nothing
    local integer index = 0
    local player p
    local race r
    call W3S_Configure()
    loop
        set p = Player(index)
        if w3s_agent[index] or w3s_scripted[index] then
            call RemoveAllGuardPositions(p)
        endif
        set index = index + 1
        exitwhen index == bj_MAX_PLAYERS
    endloop
    set index = 0
    loop
        set p = Player(index)
        if GetPlayerSlotState(p) == PLAYER_SLOT_STATE_PLAYING and GetPlayerController(p) == MAP_CONTROL_COMPUTER and not w3s_agent[index] and not w3s_scripted[index] and W3S_Active(index) then
            set r = GetPlayerRace(p)
            if r == RACE_HUMAN then
                call PickMeleeAI(p, "human.ai", null, null)
            elseif r == RACE_ORC then
                call PickMeleeAI(p, "orc.ai", null, null)
            elseif r == RACE_UNDEAD then
                call PickMeleeAI(p, "undead.ai", null, null)
                call RecycleGuardPosition(bj_ghoul[index])
            elseif r == RACE_NIGHTELF then
                call PickMeleeAI(p, "elf.ai", null, null)
            endif
            call ShareEverythingWithTeamAI(p)
        endif
        set index = index + 1
        exitwhen index == bj_MAX_PLAYERS
    endloop
    set p = null
endfunction

// Replaces MeleeInitVictoryDefeat: results are tracked by W3S_CheckResult.
function W3S_InitVictoryDefeat takes nothing returns nothing
endfunction

// seeded games (GameSetup.seed): the neutral passive player's units that are not buildings (critters) go
// before the harness starts. Their wandering is not replayed alike (two seeded games apart from ~5 s), and
// they get in the way of workers and armies: GRPO's branches replay a game's commands
function W3S_RemoveCrittersEnum takes nothing returns nothing
    local unit u = GetEnumUnit()
    if GetOwningPlayer(u) == Player(PLAYER_NEUTRAL_PASSIVE) and not IsUnitType(u, UNIT_TYPE_STRUCTURE) then
        call RemoveUnit(u)
    endif
    set u = null
endfunction

function W3S_RemoveCritters takes nothing returns nothing
    local group g = CreateGroup()
    call GroupEnumUnitsInRect(g, GetWorldBounds(), null)
    call ForGroup(g, function W3S_RemoveCrittersEnum)
    call DestroyGroup(g)
    set g = null
endfunction

function W3S_Init takes nothing returns nothing
    local trigger t
    local region r
    set w3s_ht = InitHashtable()
    set w3s_lo = InitHashtable()
    set w3s_un_timer = CreateTimer()
    call W3S_InitHeroAbilities()
    set w3s_group = CreateGroup()
    set w3s_all = CreateGroup()
    if W3S_CFG_OBS_FULL then
        set w3s_corpses = CreateGroup()
        set w3s_cht = InitHashtable()
    endif
    call W3S_VisInit()
    call W3S_Configure()
    call GroupEnumUnitsInRect(w3s_group, GetWorldBounds(), null)
    call ForGroup(w3s_group, function W3S_AddUnit)
    call GroupClear(w3s_group)
    set r = CreateRegion()
    call RegionAddRect(r, GetWorldBounds())
    set t = CreateTrigger()
    call TriggerRegisterEnterRegion(t, r, null)
    call TriggerAddCondition(t, Condition(function W3S_OnEnter))
    set w3s_clock = CreateTimer()
    call TimerStart(w3s_clock, 1000000.0, false, null)
    set w3s_timer = CreateTimer()
    set w3s_ser_trig = CreateTrigger()
    call TriggerAddCondition(w3s_ser_trig, Condition(function W3S_SerChunk))
    set w3s_act_trig = CreateTrigger()
    call TriggerAddCondition(w3s_act_trig, Condition(function W3S_ApplyChunk))
    call W3S_Reg(EVENT_PLAYER_UNIT_DEATH, function W3S_OnDeath)
    call W3S_Reg(EVENT_PLAYER_UNIT_CONSTRUCT_START, function W3S_OnConstructStart)
    call W3S_Reg(EVENT_PLAYER_UNIT_CONSTRUCT_FINISH, function W3S_OnConstructFinish)
    call W3S_Reg(EVENT_PLAYER_UNIT_CONSTRUCT_CANCEL, function W3S_OnConstructCancel)
    call W3S_Reg(EVENT_PLAYER_UNIT_TRAIN_START, function W3S_OnTrainStart)
    call W3S_Reg(EVENT_PLAYER_UNIT_TRAIN_FINISH, function W3S_OnTrainFinish)
    call W3S_Reg(EVENT_PLAYER_UNIT_TRAIN_CANCEL, function W3S_OnTrainCancel)
    call W3S_Reg(EVENT_PLAYER_UNIT_RESEARCH_START, function W3S_OnResearchStart)
    call W3S_Reg(EVENT_PLAYER_UNIT_RESEARCH_FINISH, function W3S_OnResearchFinish)
    call W3S_Reg(EVENT_PLAYER_UNIT_RESEARCH_CANCEL, function W3S_OnResearchCancel)
    call W3S_Reg(EVENT_PLAYER_UNIT_UPGRADE_START, function W3S_OnUpgradeStart)
    call W3S_Reg(EVENT_PLAYER_UNIT_UPGRADE_FINISH, function W3S_OnUpgradeFinish)
    call W3S_Reg(EVENT_PLAYER_UNIT_UPGRADE_CANCEL, function W3S_OnUpgradeCancel)
    call W3S_Reg(EVENT_PLAYER_HERO_LEVEL, function W3S_OnHeroLevel)
    call W3S_Reg(EVENT_PLAYER_UNIT_SPELL_EFFECT, function W3S_OnSpell)
    call W3S_Reg(EVENT_PLAYER_UNIT_SUMMON, function W3S_OnSummon)
    call W3S_Reg(EVENT_PLAYER_HERO_REVIVE_FINISH, function W3S_OnReviveFinish)
    call W3S_Reg(EVENT_PLAYER_UNIT_SELL, function W3S_OnSell)
    call W3S_Reg(EVENT_PLAYER_UNIT_PICKUP_ITEM, function W3S_OnItemPickup)
    if W3S_CFG_RECORD_ORDERS then
        call W3S_Reg(EVENT_PLAYER_UNIT_ISSUED_ORDER, function W3S_OnIssuedOrder)
        call W3S_Reg(EVENT_PLAYER_UNIT_ISSUED_POINT_ORDER, function W3S_OnIssuedPoint)
        call W3S_Reg(EVENT_PLAYER_UNIT_ISSUED_TARGET_ORDER, function W3S_OnIssuedTarget)
        call W3S_Reg(EVENT_PLAYER_HERO_SKILL, function W3S_OnHeroSkill)
    endif
    if W3S_CFG_SCENARIO then
        if W3S_CFG_CLEAR_R > 0.0 then
            call EnumDestructablesInRect(bj_mapInitialPlayableArea, null, function W3S_ClearTree)
        endif
        call W3S_ScenarioSetup()
        call SetCameraPosition(W3S_CFG_CLEAR_X, W3S_CFG_CLEAR_Y) // local camera: for watching only
    endif
    call EnumDestructablesInRect(bj_mapInitialPlayableArea, null, function W3S_RegTree)
    set t = null
    set r = null
    // first observation at game time 0, then every step
    call TimerStart(w3s_timer, 0.0, false, function W3S_FirstStep)
endfunction
