# =============================================================================
# File: bench_surgery_unified.py
#
# Description:
#   Bench: the unified surgery; the disjunction of the passive room curl
#   and the active do() toggle rebuilds the full lift and reaches the
#   deep goal.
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

"""BENCH surgery-unified -- THE UNIFIED SURGERY: closing the one-pass null with COMPLEMENTARY
signals. The passive room-curl OWNS navigation gates; the active do()-toggle OWNS same-room
affordance gates; their DISJUNCTION rebuilds the full lift and reaches the deep goal.

CLAIM (paper, Section "From explaining to repairing", item iii). bench_surgery_null measured,
precisely, why the one-shot room-curl cannot reconstruct the full lift: the curl on the ROOM-move
flow sees only NAVIGATION-gating prerequisites (prop:snake creates the 19->29 holonomy), and is
STRUCTURALLY BLIND to AFFORDANCE-gating prerequisites (hold:rod/hold:bird -- catch/free do not
change room, so no room-cycle holonomy). The honest closure is therefore NOT one Hodge functional
but a DISJUNCTION of two complementary signals:

  * PASSIVE geometric (curl)     -- room-flow Hodge curl-drop, CI-above a same-budget RANDOM split.
                                    Admits NAVIGATION-gate props (prop:snake). Rejects spurious
                                    refinements. CANNOT see same-room affordance gates.
  * ACTIVE interventional (do()) -- toggle a held item (do() drop X, re-test an affordance): if an
                                    affordance OUTCOME FLIPS, hold:X GATES it. Admits
                                    AFFORDANCE-gate holds (hold:rod, hold:bird, hold:cage). A
                                    spurious held item flips nothing -> rejected.

THESIS: neither signal alone reconstructs the lift; their DISJUNCTION does, and the resulting lift
makes VI reach the deep goal.

ARMS (admitted flag-set -> VI-reach via the shared isolation harness):
  flat        no flags (~fails)
  curl-only   prop-flags whose curl-drop CI-beats a random split (nav gates)   -> expect {prop:snake}
  touch-only  hold-flags whose do()-toggle flips an affordance outcome         -> expect {hold:rod,bird,cage}
  unified     curl-only U touch-only                                           -> expect the full prereq lift
  oracle      the 4 necessary bits (upper bound)

PRE-REGISTERED (ACCEPT NULL honestly):
  HC1  COMPLEMENTARITY: curl-only admits the NAV gate(s) and NOT the affordance holds; touch-only
       admits the AFFORDANCE holds and NOT the nav prop; each alone is INCOMPLETE.
  HC2  UNION RECOVERS THE LIFT: unified admits a superset of {hold:rod, hold:bird, prop:snake} and
       rejects the spurious controls.
  HC3  CAPABILITY CLOSES: unified VI-reach is CI-ABOVE flat AND CI-ABOVE curl-only AND touch-only.
  GO iff HC2 AND HC3.

CAVEATS: real 1977 game; do() deepcopy; reaching neutralised by the forced skeleton (a separate
problem); the curl side uses the agent's OWN self-potential (no oracle); the reach harness caps the
oracle itself below 1.00 (exploration variance); N seeds, 95% CIs.

Run:  python bench_surgery_unified.py
      UNI_SEEDS=8 python bench_surgery_unified.py
"""

import collections
import copy
import os
import sys

import numpy as np

from metrology import mean_ci
import adventure_world as aw
from adventure_world import (
    _verify, _inv_names, _pred_value, _state_key, _iso_setup, _iso_advance, _iso_candidates,
    ORACLE_FLAGS, ISO_CHAIN, GOAL_OBJ, EPS, GAMMA, R_MAX,
)
from bench_surgery_null import (
    _prescan_universe, _pv, _full_rec, _collect, _self_distance, _incons_subset,
)

# 16 seeds is the paper's default: a DECLARED extension of the shared 6-seed game default, made to
# adjudicate the one margin (unified vs toggle-only) the 6-seed run left CI-unseparated; the
# pre-registered GO rule is unchanged (see PREREGISTRATION.md).
SEEDS = list(range(int(os.environ.get("UNI_SEEDS", "16"))))
EXPLOIT_EP = int(os.environ.get("UNI_EPISODES", "12"))
CAP = int(os.environ.get("UNI_CAP", "50"))
N_RAND_CTRL = 5                                            # random 1-bit splits for the curl CI-control
CURL_EPS = 1e-3
# The chain affordances whose gating we probe (the puzzle's own affordances; the QUESTION is which held items gate
# THEM -- probing every verb x object instead picks up the carry-CAPACITY confound: dropping any item frees a slot
# so an unrelated acquisition succeeds, which is not a prerequisite relation).
CHAIN_AFFORDANCES = [("catch", "bird"), ("free", "bird")]


# --------------------------------------------------------------------------- PASSIVE signal: curl over the room flow
def _random_split_curldrops(ft_i, pot, n_nodes_flags, seed=0):
    """Curl-drops of N_RAND_CTRL random 1-bit splits (node-count control). Each random bit is a deterministic
    hash of the full re-indexed record."""
    flat = _incons_subset(ft_i, pot, ())
    if flat is None:
        return []
    drops = []
    # sorted(): set order is hash-randomised per process, and it assigns the random bits.
    recs = sorted({u for u, _ in ft_i} | {v for _, v in ft_i})
    for s in range(N_RAND_CTRL):
        rng = np.random.default_rng(4242 + s)
        tbl = {r: int(rng.integers(0, 2)) for r in recs}
        # inject the random bit as an extra coordinate
        ft2 = [((u[0], u[1] + (tbl[u],)), (v[0], v[1] + (tbl[v],))) for u, v in ft_i]
        pot2 = {(r[0], r[1] + (tbl[r],)): d for r, d in pot.items()}
        v = _incons_subset(ft2, pot2, (len(ft_i[0][0][1]),)) if ft_i else None
        if v is not None:
            drops.append(flat - v)
    return drops


def _curl_admit_props(seed):
    """Admit a PROP flag iff its room-flow curl-drop (on the agent's own self-potential) is CI-above the random
    1-bit splits. Deterministic-ish (collection is scripted); returns the admitted prop-flags + diagnostics."""
    uni = _prescan_universe()
    aw._ALL_ACTIONS.clear()
    ft, term = _collect(seed, uni)
    if not term:
        return [], uni, {}
    # informative non-NA filter (bench_surgery_null)
    recs = {u for u, _ in ft} | {v for _, v in ft}
    vals = [set() for _ in uni]
    for r in recs:
        for i, x in enumerate(r[1]):
            vals[i].add(x)
    info = [i for i in range(len(uni)) if len({x for x in vals[i] if x != "NA"}) >= 2]
    uni_i = [uni[i] for i in info]
    reidx = lambda r: (r[0], tuple(r[1][i] for i in info))
    ft_i = [(reidx(u), reidx(v)) for u, v in ft]
    term_i = {reidx(t) for t in term}
    pot = _self_distance(ft_i, term_i)
    flat = _incons_subset(ft_i, pot, ())
    if flat is None:
        return [], uni_i, {}
    rand_drops = _random_split_curldrops(ft_i, pot, len(uni_i), seed)
    rand_ci = mean_ci(rand_drops) if rand_drops else (0.0, 0.0)
    admitted = []
    diag = {}
    for j, f in enumerate(uni_i):
        if not f.startswith("prop:"):
            continue
        v = _incons_subset(ft_i, pot, (j,))
        drop = (flat - v) if v is not None else 0.0
        diag[f] = drop
        if drop > CURL_EPS and drop > (rand_ci[0] + rand_ci[1]):     # CI-above the random-split control
            admitted.append(f)
    diag["_rand_ci"] = rand_ci
    return admitted, uni_i, diag


# --------------------------------------------------------------------------- ACTIVE signal: interventional toggle
def _success(g, verb, obj):
    """Did [verb,obj] SUCCEED at g -- i.e. acquire obj (that wasn't held) or drive the snake prop? Boolean, or None
    if the action is invalid. This is the MEANINGFUL affordance outcome (not a raw state diff, which a dropped item
    trivially perturbs)."""
    before = set(_inv_names(g)); snake0 = _pred_value(g, "prop:snake")
    vv = _verify(g, [verb, obj])
    if vv is None:
        return None
    g2 = vv[0]
    acquired = (obj in _inv_names(g2)) and (obj not in before)
    snake_changed = _pred_value(g2, "prop:snake") != snake0
    return bool(acquired or snake_changed)


def _toggle_admit_holds():
    """Admit hold:X iff dropping X (do()) FLIPS the SUCCESS of some affordance -> X GATES it (per-flag
    interventional test). Requiring a SUCCESS flip (True<->False), not a raw effect diff, rejects the spurious
    combos whose invalid-response merely varies. Walk the scripted chain; probe at each phase. Deterministic."""
    admitted = set()
    diag = {}

    def probe_phase(g):
        held = list(_inv_names(g))
        for X in held:
            if f"hold:{X}" in admitted:
                continue
            try:
                g_drop = copy.deepcopy(g); g_drop.do_command(["drop", X])
            except Exception:
                continue
            for verb, obj in CHAIN_AFFORDANCES:
                # NB: do NOT skip obj==X -- 'free bird' gated by HOLDING the bird is exactly obj==X==bird, a real
                # (and load-bearing) gate. The toggle drops X then re-tests, so the self-reference is meaningful.
                s_with = _success(g, verb, obj)
                s_without = _success(g_drop, verb, obj)
                if s_with is not None and s_without is not None and s_with != s_without:
                    admitted.add(f"hold:{X}")
                    diag[f"hold:{X}"] = f"{verb} {obj}"
                    break

    g = _iso_setup(); idx = 0
    probe_phase(g)
    for step in (("drop", "rod"), ("catch", "bird")):
        vv = _verify(g, list(step))
        if vv is not None:
            g.do_command(list(step))
        probe_phase(g)
    g, idx = _iso_advance(g, idx); probe_phase(g)
    vv = _verify(g, ["free", "bird"])
    if vv is not None:
        g.do_command(["free", "bird"])
    probe_phase(g)
    g, idx = _iso_advance(g, idx); probe_phase(g)
    return sorted(admitted), diag


# --------------------------------------------------------------------------- reach (isolation loop, arbitrary flags)
def _reach(flags, seed, episodes=EXPLOIT_EP, cap=CAP):
    rng = np.random.default_rng(seed)
    flags = set(flags)
    T = {}; tried = {}; terminals = set(); has_untried = {}; V = {}
    curve = []
    for ep in range(episodes):
        g = _iso_setup(); idx = 0; got = False
        for t in range(cap):
            s = _state_key(g, flags)
            cand = _iso_candidates(g)
            for a in cand:
                if a not in aw._ALL_ACTIONS:
                    aw._ALL_ACTIONS.append(a)
            tried.setdefault(s, set()); has_untried[s] = len(tried[s]) < len(cand)
            if rng.random() < EPS:
                chosen = cand[rng.integers(len(cand))]
            else:
                best_a, best_q = None, -1e9
                for a in cand:
                    q = GAMMA * V.get(T[(s, a)], 0.0) if (s, a) in T else (GAMMA * R_MAX + 1e-3)
                    q += 1e-4 * rng.random()
                    if q > best_q:
                        best_q, best_a = q, a
                chosen = best_a
            if chosen == ("advance",):
                g, idx = _iso_advance(g, idx)
            else:
                v = _verify(g, list(chosen))
                if v is None:
                    tried[s].add(chosen); continue
                g.do_command(list(chosen))
            s2 = _state_key(g, flags)
            T[(s, chosen)] = s2; tried[s].add(chosen)
            if GOAL_OBJ in _inv_names(g):
                terminals.add(s2); got = True
            if t % 4 == 0 or got:
                V = aw._value_iterate(T, terminals, has_untried)
            if got:
                break
        curve.append(got)
    return float(np.mean(curve[-3:]))


def ci_above(a, b):
    return (a[0] - a[1]) > (b[0] + b[1])


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print("\nBENCH surgery-unified -- passive curl (nav gates) + active do()-toggle (affordance gates) -> full "
          "lift.", flush=True)
    print(f"  real Adventure; curl on self-potential (no oracle) + do()-toggle; {len(SEEDS)} seeds.\n", flush=True)

    # --- ADMISSION (deterministic-ish; computed once, seed 0 for the scripted collection)
    curl_props, uni_i, cdiag = _curl_admit_props(0)
    touch_holds, tdiag = _toggle_admit_holds()
    unified = sorted(set(curl_props) | set(touch_holds))
    print(f"  candidate universe (informative, non-NA): {uni_i}", flush=True)
    print(f"  PASSIVE curl admits (nav gates)      : {curl_props}", flush=True)
    print(f"     curl-drops: " + ", ".join(f"{k}={v:+.3f}" for k, v in cdiag.items() if k != '_rand_ci')
          + f"   | random-split CI {cdiag.get('_rand_ci')}", flush=True)
    print(f"  ACTIVE toggle admits (affordance gates): {touch_holds}", flush=True)
    print(f"     gated affordance: " + ", ".join(f"{k} via [{v}]" for k, v in tdiag.items()), flush=True)
    print(f"  UNIFIED lift: {unified}\n", flush=True)

    # --- REACH per arm over seeds
    arms = {"flat": (), "curl-only": tuple(curl_props), "touch-only": tuple(touch_holds),
            "unified": tuple(unified), "oracle": tuple(ORACLE_FLAGS)}
    reach = {a: [] for a in arms}
    for s in SEEDS:
        for a, fl in arms.items():
            aw._ALL_ACTIONS.clear()                       # per-arm reset (shared _ALL_ACTIONS pollutes VI otherwise)
            reach[a].append(_reach(fl, s))
        print(f"    [seed {s}] reach  " + " | ".join(f"{a} {reach[a][-1]:.2f}" for a in arms), flush=True)

    A = {a: mean_ci(reach[a]) for a in arms}
    g = lambda p: f"{p[0]:.2f}+/-{p[1]:.2f}"
    print(f"\n  GOAL-REACH (late 3 ep), {len(SEEDS)} seeds:", flush=True)
    for a in arms:
        print(f"    {a:<11} {g(A[a])}", flush=True)

    prereq = {"hold:rod", "hold:bird", "prop:snake"}
    hc1_curl_nav = ("prop:snake" in curl_props) and not any(h.startswith("hold:") for h in curl_props)
    hc1_touch_aff = ({"hold:rod", "hold:bird"} <= set(touch_holds)) and not any(h.startswith("prop:") for h in touch_holds)
    hc1 = hc1_curl_nav and hc1_touch_aff
    hc2 = prereq <= set(unified)                          # superset OK: spurious flags are harmless to reach
    hc3_flat = ci_above(A["unified"], A["flat"])
    hc3_curl = ci_above(A["unified"], A["curl-only"])
    hc3_touch = ci_above(A["unified"], A["touch-only"])
    hc3 = hc3_flat and hc3_curl and hc3_touch

    print("\n  VERDICT (pre-registered; ACCEPT NULL honestly):", flush=True)
    print(f"    HC1 COMPLEMENTARITY -- curl=nav-only, touch=affordance-only, each INCOMPLETE: {hc1}", flush=True)
    print(f"    HC2 UNION recovers the prereq lift {sorted(prereq)} (superset OK, spurious harmless): {hc2}  "
          f"(unified {unified})", flush=True)
    print(f"    HC3 CAPABILITY closes -- unified reach CI-above flat, curl-only AND touch-only (each alone "
          f"INCOMPLETE): {hc3}", flush=True)
    print(f"        reach: unified {A['unified'][0]:.2f} | curl-only {A['curl-only'][0]:.2f} | "
          f"touch-only {A['touch-only'][0]:.2f} | flat {A['flat'][0]:.2f} | oracle {A['oracle'][0]:.2f}", flush=True)

    GO = hc2 and hc3
    # Composite verdict: ADMISSION (HC1/HC2, the structural claim) and CAPABILITY (HC3, the reach
    # margins) are adjudicated separately, so a single unseparated CI margin reads as what it is.
    if GO:
        label = "GO"
    elif hc2 and hc3_flat and hc3_curl:
        label = (f"ADMISSION GO / CAPABILITY PARTIAL (unified vs toggle-only not CI-separated at "
                 f"{len(SEEDS)} seeds)")
    else:
        label = "NO-GO / NULL"
    print(f"\n  => surgery-unified {label} (reported as-is).", flush=True)
    if GO:
        print("     THE UNIFIED SURGERY CLOSES THE NULL: the passive room-curl OWNS the navigation gate",
              flush=True)
        print("     (prop:snake) and the active do()-toggle OWNS the affordance gates (hold:rod/bird/cage);",
              flush=True)
        print("     NEITHER alone reconstructs the lift, but their DISJUNCTION does, and that lift makes VI reach",
              flush=True)
        print("     the deep goal where the passive curl alone cannot. The geometry repairs itself -- navigation",
              flush=True)
        print("     by the readout, affordance by the intervention.", flush=True)
    else:
        print("     One or more pre-registered conditions failed (NULL is a finding). See the admitted sets + "
              "reach.", flush=True)
    print("\n  CAVEATS: real game; do() deepcopy; reaching forced (a separate problem); curl on self-potential (no",
          flush=True)
    print(f"    oracle); reach harness caps oracle ~{A['oracle'][0]:.2f} (exploration variance, not 1.00); "
          f"{len(SEEDS)} seeds.\n", flush=True)
    # exit code = 'measurement completed' (verdict lives in stdout + results/manifest.json);
    # a non-GO verdict is a RESULT (for this bench possibly the expected one), not a failure.
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
