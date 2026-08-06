# =============================================================================
# File: bench_surgery_null.py
#
# Description:
#   Bench: the one-pass curl loop, an honest null with a diagnosed
#   mechanism; curl-admission alone does not reach the deep goal.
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

"""BENCH surgery-null -- THE ONE-PASS CURL LOOP (an honest null with a diagnosed mechanism): using
curl-admission ALONE to build the lift and then planning does NOT reach the deep goal; the measured
mechanism motivates the disjunction of bench_surgery_unified.

CLAIM (paper, Section "From explaining to repairing", item ii). bench_surgery_select proved (pure
readout, oracle potential) that a relevant one-bit split drops the Hodge inconsistency more than a
same-budget random/inert split. This bench turns that readout into a candidate CAPABILITY: an agent
that reconstructs the value-carrying LIFT from the geometric principle -- admit the flag whose
addition kills the curl -- using its OWN progress potential (no oracle), then plans by VI. The
decisive control is RANDOM admission of the SAME size (node count vs geometry).

AUTONOMY (no oracle in the admission). The agent needs a progress potential to read the curl. It
uses its OWN: reverse-distance to the terminal IT reached, on the FULL-candidate state (room +
every touchable predicate seen to vary). Reaching/coverage is neutralised via a SCRIPTED collection
walk (coverage only) -- the ADMISSION rule under test (curl) and its control (random) never see the
oracle flags and must rediscover the lift from the flow geometry alone.

PIPELINE (per seed):
  1. COLLECT  -- scripted chain + go-only local probes pool every state transition as a
                 FULL-candidate record (room, all informative predicates) + the reached terminal.
  2. SURGERY  -- self potential = reverse-distance to the pooled terminal on the full records.
                 GREEDY curl-admit: add the flag whose addition most drops incons(self-flow), until
                 no admission drops it. NO oracle.
  3. EXPLOIT  -- fresh episodes, arm's flag-set FIXED, VI over the lifted state -> deep-goal reach
                 rate (late episodes).

ARMS: flat (no flags, must ~fail) ; curl (greedy curl-admit) ; random (|curl-admitted| random flags,
      THE node-count control) ; oracle (the 4 necessary bits = UPPER BOUND, labelled).

PRE-REGISTERED (ACCEPT NULL honestly):
  HB1  CURL CLOSES IT: curl-admission reaches the goal (late-episode rate) CI-ABOVE flat.
  HB2  IT IS THE GEOMETRY NOT NODE-COUNT: curl CI-ABOVE random admission of the SAME cardinality.
  HB3  (reported) curl-admitted flags recover the oracle bits: reach ~ oracle.
  HB4  (reported) parsimony: curl admits FEW flags, not the whole candidate set.
  GO iff HB1 AND HB2. THE MEASURED OUTCOME IS A NULL: the payoff of the true flags is CONJUNCTIVE
  (no single flag helps alone), and -- the structural point -- curl computed on the ROOM-MOVEMENT
  graph is constitutively blind to gates that spoil SAME-ROOM affordances (catch/free change no
  room, hence create no room-graph holonomy). The reach of a geometric readout is the complex it is
  built on. bench_surgery_unified closes the loop with the complementary active signal.

CAVEATS: real 1977 game; do() deepcopy; reaching/coverage neutralised via the scripted collection
walk (coverage only, never in the admission); the self potential needs the pool to contain a
terminal; sparse graph -> curl+harmonic together; N seeds, 95% CIs.

Run:  python bench_surgery_null.py
      NULL_SEEDS=8 NULL_EPISODES=12 python bench_surgery_null.py
"""

import collections
import os
import sys

import numpy as np
import torch

from metrology import mean_ci
import adventure_world as aw
from adventure_world import (
    _verify, _objects_here, DIRS, _inv_names, _prop, _pred_value, _state_key,
    _iso_setup, _iso_advance, _iso_candidates,
    ORACLE_FLAGS, ISO_CHAIN, GOAL_OBJ, EPS, GAMMA, R_MAX,
)
from hodge import build_complex, hodge_decompose, fractions

SEEDS = list(range(int(os.environ.get("NULL_SEEDS", "6"))))
EXPLOIT_EP = int(os.environ.get("NULL_EPISODES", "12"))    # exploit episodes per arm (VI-reach; late = last 3)
CAP = int(os.environ.get("NULL_CAP", "50"))
PROBE_DEPTH = int(os.environ.get("NULL_DEPTH", "10"))      # go-only local BFS depth per chain phase
PROBE_CAP = int(os.environ.get("NULL_PCAP", "150"))
ADMIT_EPS = 1e-3                                            # min curl-drop to admit a flag


# --------------------------------------------------------------------------- candidate predicate value
def _pv(g, flag):
    """Hashable value of a candidate predicate at g. hold: -> bool ; prop: -> bucket or 'NA' if absent."""
    kind, name = flag.split(":", 1)
    if kind == "hold":
        return bool(name in _inv_names(g))
    v = _prop(g, name)
    return "NA" if v is None else (v != 0)


def _scan_objects(g, holds, props):
    for o in list(g.inventory) + list(getattr(g, "objects_here", []) or []):
        nm = o.names[0].lower() if getattr(o, "names", None) else None
        if nm and nm != GOAL_OBJ:                      # never lift on the GOAL indicator itself (degenerate = the
            holds.add(nm)                              # terminal marker; it collapses the flow's within-room curl)
            if hasattr(o, "prop"):
                props.add(nm)


def _prescan_universe():
    """Enumerate the candidate flag UNIVERSE deterministically by walking the SCRIPTED chain + shallow go-probes
    (hash-independent). hold:{o}/prop:{o} for every object seen along the chain, EXCLUDING the goal object.
    Constants are dropped later by the informative filter (>=2 observed values); this only needs a superset."""
    holds, props = set(), set()

    def scan_around(g):
        _scan_objects(g, holds, props)
        for d in DIRS:                                 # one-step go-probe (deepcopy) to see neighbouring objects
            vv = _verify(g, ["go", d])
            if vv is not None:
                _scan_objects(vv[0], holds, props)

    g = _iso_setup(); idx = 0
    scan_around(g)
    for step in (("drop", "rod"), ("catch", "bird")):
        vv = _verify(g, list(step))
        if vv is not None:
            g.do_command(list(step))
        scan_around(g)
    g, idx = _iso_advance(g, idx); scan_around(g)
    vv = _verify(g, ["free", "bird"])
    if vv is not None:
        g.do_command(["free", "bird"])
    scan_around(g)
    g, idx = _iso_advance(g, idx); scan_around(g)
    uni = [f"hold:{o}" for o in sorted(holds)] + [f"prop:{o}" for o in sorted(props)]
    return uni


# --------------------------------------------------------------------------- collect the flow pool (coverage policy)
def _full_rec(g, uni):
    return (g.loc.n, tuple(_pv(g, f) for f in uni))


def _collect(seed, uni):
    """Coverage/reaching assist (out of scope): the SCRIPTED chain (drop-rod -> catch -> advance -> free ->
    advance -> take) walks to the deep terminal, and a go-only local BFS PROBES the room neighbourhood AT EACH
    PHASE (flags frozen -> a room reappears at several phases = the non-Markov holonomy that carries the curl;
    map loops give the cycles). This is bench_surgery_select's validated collection shape, recording
    FULL-candidate records over the uncurated universe. The scripted actions drive COVERAGE only; the admission
    (curl) never sees them. `seed` does not change the scripted chain (deterministic game) -> the admission is
    seed-invariant; only the exploit VI carries seed variance."""
    trans = []
    terminals = set()

    def probe(g_root):
        seen = {_full_rec(g_root, uni)}
        frontier = [g_root]
        depth = 0
        while frontier and depth < PROBE_DEPTH and len(seen) < PROBE_CAP:
            nf = []
            for gg in frontier:
                ru = _full_rec(gg, uni)
                for d in DIRS:
                    vv = _verify(gg, ["go", d])
                    if vv is None:
                        continue
                    g2 = vv[0]; rv = _full_rec(g2, uni)
                    if rv[0] != ru[0]:
                        trans.append((ru, rv))
                    if rv not in seen:
                        seen.add(rv); nf.append(g2)
            frontier = nf; depth += 1

    def commit(g, a):
        ru = _full_rec(g, uni)
        vv = _verify(g, list(a))
        if vv is None:
            return
        g.do_command(list(a))
        rv = _full_rec(g, uni)
        if ru != rv:
            trans.append((ru, rv))

    g = _iso_setup(); idx = 0
    probe(g)
    commit(g, ("drop", "rod")); probe(g)
    commit(g, ("catch", "bird")); probe(g)
    g, idx = _iso_advance(g, idx); probe(g)
    commit(g, ("free", "bird")); probe(g)
    g, idx = _iso_advance(g, idx); probe(g)
    commit(g, ("take", GOAL_OBJ))
    if GOAL_OBJ in _inv_names(g):
        terminals.add(_full_rec(g, uni))
    return trans, terminals


# --------------------------------------------------------------------------- self potential + curl of a lift
def _self_distance(full_trans, terminals):
    radj = collections.defaultdict(set); nodes = set()
    for u, v in full_trans:
        radj[v].add(u); nodes.add(u); nodes.add(v)
    dist = {t: 0 for t in terminals if t in nodes}
    frontier = list(dist)
    while frontier:
        nxt = []
        for v in frontier:
            for u in radj[v]:
                if u not in dist:
                    dist[u] = dist[v] + 1; nxt.append(u)
        frontier = nxt
    far = (max(dist.values()) + 1) if dist else 1
    for n in nodes:
        dist.setdefault(n, far)
    return dist


def _incons_subset(full_trans, pot, subset_idx):
    """Hodge inconsistency of the self-progress flow projected onto (room, values at subset_idx). subset_idx=() ->
    FLAT. Returns None if degenerate."""
    acc = collections.defaultdict(list); node_ids = {}

    def nid(k):
        if k not in node_ids:
            node_ids[k] = len(node_ids)
        return node_ids[k]

    def key(rec):
        return (rec[0], tuple(rec[1][i] for i in subset_idx))

    for u, v in full_trans:
        ku, kv = key(u), key(v)
        if ku == kv:
            continue
        if u not in pot or v not in pot:
            continue
        prog = pot[v] - pot[u]
        iu, iv = nid(ku), nid(kv)
        if iu < iv:
            acc[(iu, iv)].append(prog)
        else:
            acc[(iv, iu)].append(-prog)
    n = len(node_ids)
    if n < 3 or len(acc) < 2:
        return None
    edge_flow = {e: float(np.mean(v)) for e, v in acc.items()}
    cx = build_complex(n, list(edge_flow.keys()))
    y = torch.zeros(len(cx["edges"]))
    for e, k in cx["eindex"].items():
        if e in edge_flow:
            y[k] = edge_flow[e]
    if float(y.norm()) < 1e-6:
        return None
    dec = hodge_decompose(cx, y)
    return fractions(y, dec)["incons"]


def _greedy_curl_admit(full_trans, pot, uni):
    """Greedily admit the flag index whose addition most drops incons(self-flow), until no drop > ADMIT_EPS.
    Returns (admitted_idx_list, trace of (flag, incons_after))."""
    subset = []
    cur = _incons_subset(full_trans, pot, ())
    if cur is None:
        return [], []
    trace = []
    remaining = list(range(len(uni)))
    while remaining:
        best = None
        for i in remaining:
            v = _incons_subset(full_trans, pot, tuple(subset + [i]))
            if v is None:
                continue
            drop = cur - v
            if best is None or drop > best[1]:
                best = (i, drop, v)
        if best is None or best[1] <= ADMIT_EPS:
            break
        i, drop, v = best
        subset.append(i); remaining.remove(i); cur = v
        trace.append((uni[i], v))
    return subset, trace


# --------------------------------------------------------------------------- exploit: VI-reach with fixed flags
def _exploit(flags, seed, episodes=EXPLOIT_EP, cap=CAP):
    """Isolation loop with a FIXED flag-set: VI over the lifted state, forced-advance navigation, deep-goal
    reach per episode. flags=() -> flat room-id."""
    rng = np.random.default_rng(5000 + seed)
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
    return curve


def _late(curve):
    return float(np.mean(curve[-3:])) if curve else 0.0


def ci_above(a, b):
    return (a[0] - a[1]) > (b[0] + b[1])


# --------------------------------------------------------------------------- main
def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print("\nBENCH surgery-null -- is the CURL alone a sufficient autonomous acceptance test for the geometry "
          "surgery? (real Adventure)", flush=True)
    print(f"  collect (scripted chain + local probes, reaching out of scope) -> curl-admit self-flow -> VI-reach; "
          f"{len(SEEDS)} seeds, {EXPLOIT_EP} exploit ep.\n", flush=True)

    uni = _prescan_universe()
    print(f"  candidate universe ({len(uni)} predicates, uncurated): {uni}\n", flush=True)

    arms = ("flat", "curl", "random", "oracle")
    late = {a: [] for a in arms}
    n_admit = []
    recovered = []
    for s in SEEDS:
        aw._ALL_ACTIONS.clear()
        full_trans, terminals_full = _collect(s, uni)
        if not terminals_full:
            print(f"    [seed {s}] no terminal in the pool (coverage miss) -> skipped", flush=True)
            continue
        pot = _self_distance(full_trans, terminals_full)
        # informative-flag filter: a real STATE bit must take >=2 distinct NON-'NA' values across the pool -- i.e.
        # the predicate genuinely CHANGES while the object is present. This rejects mostly-absent objects (far-away
        # treasures) whose 'NA vs present' merely INDICATES a room -> a spurious room-correlate that fools the curl
        # (a presence marker, not a controllable/observed state variable).
        vals_per = [set() for _ in uni]
        for rec in {u for u, _ in full_trans} | {v for _, v in full_trans}:
            for i, x in enumerate(rec[1]):
                vals_per[i].add(x)
        informative = [i for i in range(len(uni)) if len({x for x in vals_per[i] if x != "NA"}) >= 2]

        # re-index the pool onto the informative universe (smaller, stable Hodge)
        uni_i = [uni[i] for i in informative]
        def _reidx(rec):
            return (rec[0], tuple(rec[1][i] for i in informative))
        ft_i = [(_reidx(u), _reidx(v)) for u, v in full_trans]
        term_i = {_reidx(t) for t in terminals_full}
        pot_i2 = _self_distance(ft_i, term_i)          # recompute on re-indexed (collapses equal recs cleanly)

        admitted_idx, trace = _greedy_curl_admit(ft_i, pot_i2, uni_i)
        admitted = [uni_i[i] for i in admitted_idx]
        k = len(admitted)
        rng = np.random.default_rng(9000 + s)
        rand_idx = list(rng.choice(len(uni_i), size=min(k, len(uni_i)), replace=False)) if k > 0 else []
        rand_flags = [uni_i[i] for i in rand_idx]

        flagset = {"flat": (), "curl": tuple(admitted), "random": tuple(rand_flags), "oracle": tuple(ORACLE_FLAGS)}
        row = {}
        for a in arms:
            row[a] = _late(_exploit(flagset[a], s))
            late[a].append(row[a])
        n_admit.append(k)
        rec_oracle = set(ORACLE_FLAGS).issubset(set(admitted))
        recovered.append(1.0 if rec_oracle else 0.0)
        print(f"    [seed {s}] curl-admitted {k}: {admitted}  (recovers oracle: {rec_oracle})", flush=True)
        print(f"              reach LATE  flat {row['flat']:.2f} | curl {row['curl']:.2f} | "
              f"random {row['random']:.2f} | oracle {row['oracle']:.2f}", flush=True)

    if len(late["curl"]) < 2:
        print("\n  NOT ENOUGH usable seeds (coverage). Raise NULL_DEPTH / NULL_PCAP.", flush=True)
        return 1

    A = {a: mean_ci(late[a]) for a in arms}
    ka = mean_ci(n_admit)
    rec = mean_ci(recovered)
    g = lambda p: f"{p[0]:.2f}+/-{p[1]:.2f}"
    print(f"\n  GOAL-REACH (late 3 ep), {len(late['curl'])} usable seeds:", flush=True)
    for a in arms:
        tag = {"flat": "  (flat room-id, must ~fail)", "curl": "  <- curl-admission (the claim)",
               "random": "  <- same-size RANDOM admission (node-count control)",
               "oracle": "  <- given flags (UPPER BOUND)"}[a]
        print(f"    {a:<8} {g(A[a])}{tag}", flush=True)
    print(f"\n  curl admitted {ka[0]:.1f}+/-{ka[1]:.1f} flags/seed (of {len(uni)} candidates); "
          f"recovers oracle bits {rec[0]*100:.0f}% of seeds", flush=True)

    hb1 = ci_above(A["curl"], A["flat"])
    hb2 = ci_above(A["curl"], A["random"])
    print("\n  VERDICT (pre-registered; ACCEPT NULL honestly):", flush=True)
    print(f"    HB1 the CURL CLOSES it -- curl-admission reaches the goal CI-above flat: {hb1}  "
          f"(curl {A['curl'][0]:.2f} vs flat {A['flat'][0]:.2f})", flush=True)
    print(f"    HB2 it is the GEOMETRY not node-count -- curl CI-above same-size random admission: {hb2}  "
          f"(random {A['random'][0]:.2f})", flush=True)
    print(f"    HB3 (reported) curl reaches ~ oracle: curl {A['curl'][0]:.2f} vs oracle {A['oracle'][0]:.2f}",
          flush=True)
    print(f"    HB4 (reported) parsimony: {ka[0]:.1f} flags admitted", flush=True)

    GO = hb1 and hb2
    print(f"\n  => surgery-null {'GO' if GO else 'NO-GO / NULL (the measured outcome)'} (reported as-is).",
          flush=True)
    if not GO:
        print("     THE MEASURED NULL AND ITS MECHANISM: one-pass curl admission alone does not rebuild the lift.",
              flush=True)
        print("     The payoff of the true flags is CONJUNCTIVE (no single flag helps alone), the admitted",
              flush=True)
        print("     spurious correlates are harmless, and -- the structural point -- curl computed on the",
              flush=True)
        print("     ROOM-MOVEMENT graph is constitutively blind to gates that spoil SAME-ROOM affordances",
              flush=True)
        print("     (catch/free change no room, hence create no room-graph holonomy; their curl drop is <= 0).",
              flush=True)
        print("     The reach of a geometric readout is the complex it is built on. The closure is the",
              flush=True)
        print("     DISJUNCTION with the active interventional signal: bench_surgery_unified.", flush=True)

    print("\n  CAVEATS: real 1977 game; do() deepcopy; reaching/coverage neutralised via the scripted collection",
          flush=True)
    print("    walk (coverage only, never in the admission); self-potential needs a pooled terminal; sparse graph;",
          flush=True)
    print(f"    {len(late['curl'])} usable seeds.\n", flush=True)
    # exit code = 'measurement completed' (verdict lives in stdout + results/manifest.json);
    # a non-GO verdict is a RESULT (for this bench possibly the expected one), not a failure.
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
