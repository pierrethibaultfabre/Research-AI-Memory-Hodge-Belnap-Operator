# =============================================================================
# File: adventure_world.py
#
# Description:
#   Colossal Cave Adventure (1977) harness: real-game substrate with
#   non-destructive do() interventions, the deep gated treasure chain,
#   and value iteration on lifted states.
#
# This file is part of the code supplement to the paper
# "One Operator, Four Faculties" (P02).
#
# Author: Pierre-Thibault Fabre <pierre-thibault@cercle.digital>
# Published: 2026-08-06 11:00 (UTC+09:00)
#
# License: MIT License (SPDX-License-Identifier: MIT). This file is
# released under the MIT License; the full text, including the copyright
# notice, is in the LICENSE file in this directory.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
# =============================================================================

"""Colossal Cave Adventure (1977) harness -- the real-game substrate of the bridge benches.

Requires the pure-Python `adventure` package (pip install adventure>=1.7), a faithful port of the
original 1977 game (141 rooms). Interventions do() are NON-DESTRUCTIVE: an action is first executed
on a deepcopy of the full game state (`_verify`), so the agent can test outcomes without committing.

THE DEEP CHAIN. The benches use the game's deep gated treasure chain: at the bird room (13) the bird
can only be caught while NOT holding the rod; the passage from the snake room (19) toward the deep
treasure room (29) opens only after the bird is freed (which drives the snake off, flipping
snake.prop). So the full Markov state for this chain is (room, hold:rod, hold:bird, hold:cage,
prop:snake) -- the ORACLE_FLAGS -- while the flat room id is NOT Markov: the same (room, action)
pair has different outcomes depending on hidden bits.

ISOLATION SKELETON. To isolate the state-representation question from the (separate, established)
exploration problem of REACHING the chain, the benches force the navigation skeleton ISO_CHAIN
(13 -> 19 -> 29) via an `advance` macro -- EXCEPT the 19->29 leg, which stays GATED by the REAL game
state (snake.prop != 0): only the affordance chain is left to the agent. The agent starts at the
bird room holding cage+rod.

VALUE ITERATION. `_value_iterate` runs VI on the learned lifted transition graph T[(s,a)] = s', with
goal reward at terminal states and R-max optimism for states that still have untried candidate
actions (directed exploration).
"""

import copy
import os

import numpy as np

DIRS = ["north", "south", "east", "west", "up", "down", "in", "out"]

GOAL_OBJ = os.environ.get("GOAL_OBJ", "jewelry")     # deep treasure (room 29), gated by the bird->snake chain
GAMMA, R_GOAL, R_MAX, EPS = 0.9, 100.0, 30.0, 0.08
ORACLE_FLAGS = ("hold:rod", "hold:bird", "hold:cage", "prop:snake")  # the necessary bits (oracle arm only)
ISO_CHAIN = [13, 19, 29]              # bird room -> snake room -> treasure room (the forced skeleton)


# --------------------------------------------------------------------------- opening + scoring
def _open_game(seed=1977):
    # The game's OWN RNG (dwarf movement etc.) must be seeded, or runs are not reproducible across
    # processes: Game(None) seeds from OS entropy. Fixed canonical seed = one frozen world instance;
    # the benches' exploration variance comes from their own explicit per-seed RNGs.
    from adventure.game import Game
    from adventure import load_advent_dat
    g = Game(seed); load_advent_dat(g); g.start(); g.do_command(["no"])
    # the ONLY given context: start in the world holding the standard starting gear, lamp lit. (Picking up
    # the lamp/keys is itself in the action space; we pre-do it only to start inside the lit cave quickly.)
    for c in [["enter", "building"], ["take", "lamp"], ["take", "keys"], ["take", "food"], ["take", "bottle"],
              ["go", "out"], ["go", "south"], ["go", "south"], ["go", "south"],
              ["unlock", "grate"], ["go", "down"], ["light", "lamp"]]:
        g.do_command(c)
    return g


def _score(g):
    # compute_score returns a (score, maxscore) tuple; the benches use score DELTAS only.
    try:
        return int(g.compute_score(for_score_command=True)[0])
    except Exception:
        return 0


# --------------------------------------------------------------------------- perception + do()
def _prose(g):
    return (g.loc.long_description or g.loc.short_description or "").replace("\n", " ").strip()


def _objects_here(g):
    """Objects PRESENT in the room (the game lists these separately from the room prose)."""
    out = []
    try:
        for o in g.objects_here:
            nm = getattr(o, "names", None)
            if nm and not getattr(o, "is_toting", False):
                out.append(nm[0].lower())
    except Exception:
        pass
    return out


def _inv_names(g):
    return {o.names[0].lower() for o in g.inventory if getattr(o, "names", None)}


def _verify(g, cmd):
    """The non-destructive do(): execute cmd on a DEEPCOPY. Returns (g2, moved?, score-delta) or None
    (invalid / lethal)."""
    try:
        g2 = copy.deepcopy(g); base = _score(g); g2.do_command(cmd)
    except Exception:
        return None
    if g2.is_dead:
        return None
    return g2, (g2.loc.n != g.loc.n), (_score(g2) - base)


def _acquires(g, cmd, target):
    """do() the cmd on a COPY; did `target` enter the inventory? (the acquisition signal, no truth told)."""
    try:
        g2 = copy.deepcopy(g)
        g2.do_command(cmd)
    except Exception:
        return False
    return target in _inv_names(g2)


def _discover_negative_precondition(g, target_cmd, target_obj, verbose=False):
    """The interventional lever: target_cmd should acquire target_obj but does NOT. do() = drop each HELD
    object and re-test; the held object whose removal ENABLES the acquisition is the negative precondition.
    Returns its name or None. Nothing is told to the agent -- it toggles its own state and reads the world's
    reproducible response."""
    if _acquires(g, target_cmd, target_obj):
        return "already"                                  # no constraint -- works as-is
    for o in list(g.inventory):
        nm = o.names[0].lower() if getattr(o, "names", None) else None
        if nm is None:
            continue
        g2 = copy.deepcopy(g)
        g2.do_command(["drop", nm])                       # do(): remove this held object
        enabled = _acquires(g2, target_cmd, target_obj)   # re-test the affordance
        if verbose:
            print(f"      do(drop {nm}) then {' '.join(target_cmd)} -> acquires {target_obj}: {enabled}")
        if enabled:
            return nm                                     # removing nm enables the acquisition
    return None


# --------------------------------------------------------------------------- predicates (the lift)
def _hold(g, name):
    return name in _inv_names(g)


def _prop(g, name):
    o = getattr(g, name, None)
    return None if o is None or not hasattr(o, "prop") else int(o.prop)


def _pred_value(g, flag):
    """A flag is 'kind:name'. hold: -> bool ; prop: -> int bucket. Returns a hashable value (or None)."""
    kind, name = flag.split(":", 1)
    if kind == "hold":
        return bool(_hold(g, name))
    if kind == "prop":
        v = _prop(g, name)
        return None if v is None else (v != 0)        # bucket: base vs changed (generic, not puzzle-specific)
    return None


def _state_key(g, flags):
    """The lifted Markov state = (room, the values of the ACTIVE flags). flat arm passes flags=() -> room only."""
    fv = tuple((f, _pred_value(g, f)) for f in sorted(flags))
    return (g.loc.n, fv)


# --------------------------------------------------------------------------- value iteration over lifted states
_ALL_ACTIONS = []                                      # filled lazily with every action tuple ever seen


def _value_iterate(T, terminals, has_untried, sweeps=60):
    """VI on the lifted graph T[(s,a)]=s' ; R_GOAL at terminal states ; R-max optimism for states that still
    have UNTRIED candidate actions (directed exploration)."""
    states = set()
    for (s, a), s2 in T.items():
        states.add(s); states.add(s2)
    states |= terminals
    V = {s: 0.0 for s in states}
    for _ in range(sweeps):
        for s in states:
            if s in terminals:
                V[s] = R_GOAL
                continue
            best = 0.0
            for a in _ALL_ACTIONS:
                if (s, a) in T:
                    best = max(best, GAMMA * V.get(T[(s, a)], 0.0))
            if has_untried.get(s, False):
                best = max(best, GAMMA * R_MAX)        # optimistic frontier
            V[s] = best
    return V


# --------------------------------------------------------------------------- isolation skeleton
def _iso_setup():
    """Start at the bird room (13) holding cage+rod: the deep chain from here is
    drop-rod -> catch-bird -> (go to 19) -> free-bird -> (go to 29) -> take treasure."""
    g = _open_game()
    for nm in ("cage", "rod"):
        o = getattr(g, nm, None)
        if o is not None:
            o.is_toting = True; o.rooms = []
    g.loc = g.rooms[ISO_CHAIN[0]]
    return g


def _iso_advance(g, idx):
    """Forced navigation to the next skeleton room (reaching, out of scope) -- EXCEPT the 19->29 leg, which is
    GATED by the REAL game state (snake.prop != 0, i.e. the snake must have been driven off by free-bird). So
    the only thing the agent must get right is the AFFORDANCE chain, not the walking."""
    if idx >= len(ISO_CHAIN) - 1:
        return g, idx
    nxt = ISO_CHAIN[idx + 1]
    if nxt == 29 and (_prop(g, "snake") in (None, 0)):
        return g, idx                                     # gate: snake not driven off -> passage blocked (real)
    g.loc = g.rooms[nxt]
    return g, idx + 1


def _iso_candidates(g):
    """Affordances the flags gate (drop/catch/free on present+held) + take(present) + the forced `advance` macro.
    No go-dirs: navigation is the advance scaffold so the test is purely the affordance value field."""
    # sorted(): _inv_names returns a set of strings, whose iteration order is hash-randomised per
    # process; candidate order feeds exploration tie-breaks and must be process-independent.
    held = sorted(_inv_names(g)); objs = list(dict.fromkeys(list(held) + _objects_here(g)))
    acts = [("take", o) for o in _objects_here(g) if o not in held]
    for v in ("drop", "catch", "free"):
        for o in objs:
            acts.append((v, o))
    acts.append(("advance",))
    return list(dict.fromkeys(acts))
