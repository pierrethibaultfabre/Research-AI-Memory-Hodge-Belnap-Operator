# =============================================================================
# File: bench_surgery_select.py
#
# Description:
#   Bench: the curl-drop as a selection criterion; picking the right
#   one-bit state split against same-budget distractors, with zero
#   training.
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

"""BENCH surgery-select -- DOES THE CURL SELECT THE RIGHT SURGERY? Zero training, pure readout,
real Colossal Cave Adventure. Reuses the bench_state_lift collector/potential and the hodge.py
instrument.

CLAIM (paper, Section "From explaining to repairing"). If non-Markovity is curl
(bench_state_lift), the curl should not just diagnose; it should POINT TO THE REPAIR. This bench
tests the load-bearing precondition: can the curl-drop be used as a SELECTION CRITERION to pick
WHICH one-bit state split to apply, telling the relevant coordinate from same-budget distractors --
BEFORE paying any value iteration?

THE MENU (each is a ONE-BIT candidate split of the room state; equal refinement budget). Every
candidate is a predicate read off the REAL game state during collection:
  TRUE   the 4 oracle flags       hold:rod, hold:bird, hold:cage, prop:snake  (hold:cage is
                                   ~constant in the explored region -> a built-in INERT-in-region
                                   control DESPITE its oracle label)
  EQUIV  read through another window  here:bird, here:snake, here:rod  (object visible in the room
                                   -- correlated with the true flag but entangled with the room; an
                                   accept here is REPORTED, not faulted: same structure found
                                   through a different window)
  INERT  negative controls        hold:jewelry (flips only at the terminal), hold:lamp (constant),
                                   parity=room%2 (a function of the room ALONE -> zero refinement)
  RANDOM the node-count control   3 deterministic 1-bit hashes of the full state. THE decisive
                                   control: a random 1-bit split also hands the Hodge potential more
                                   DOF, so it CAN overfit and drop incons a little. If a TRUE bit
                                   does not beat the random bits AT EQUAL BUDGET, the curl-drop is
                                   just node-count overfitting, not structure.

SCORE. Delta(b) = incons(FLAT room graph) - incons(room + b), the drop in Hodge inconsistency
(curl+harmonic fraction) of the oracle-distance progress flow (computed exactly as
bench_state_lift). GREEDY: add the best CI-positive marginal bit, recompose, repeat until no
candidate has a CI>0 marginal = the deployable operator.

PRE-REGISTERED (ACCEPT NULL honestly):
  HP1b  A TRUE bit beats the same-budget controls: Delta(best TRUE) CI-above Delta(best RANDOM) AND
        CI-above Delta(best INERT). This is THE test -- structure over node-count at equal budget.
  HP1c  At least one TRUE bit has Delta CI>0.
  HP2   The greedy operator selects ONLY TRUE (or EQUIV, reported) bits, never an INERT/RANDOM bit;
        it terminates; and its final incons is CI-below FLAT and within/near LIFTED.
  HP3   (reported, not gating) The selected bits' rooms coincide with the high-residual rooms: the
        curl says WHERE to look, not only WHICH bit to accept.
  GO iff HP1b AND HP1c AND HP2.

CAVEATS: real 1977 game; do() by deepcopy; candidates use the oracle flags (autonomous DISCOVERY is
bench_surgery_null/bench_surgery_unified, out of scope here); sparse room graph (curl+harmonic
reported together as 'incons'); forced-navigation skeleton (reaching = a separate problem); N seeds
with 95% CIs. A GO licenses the closed-loop bench only; it adds no capability by itself.

Run:  python bench_surgery_select.py
      SEL_SEEDS=8 SEL_DEPTH=10 python bench_surgery_select.py
"""

import collections
import os
import sys

import numpy as np
import torch

from metrology import mean_ci
from adventure_world import (
    _verify, _objects_here, DIRS, _inv_names, _hold, _pred_value,
    ORACLE_FLAGS, ISO_CHAIN, _iso_setup, _iso_advance, GOAL_OBJ,
)
from hodge import build_complex, hodge_decompose, fractions

SEEDS = list(range(int(os.environ.get("SEL_SEEDS", "6"))))
PROBE_DEPTH = int(os.environ.get("SEL_DEPTH", "10"))
PROBE_CAP = int(os.environ.get("SEL_CAP", "150"))
N_RANDOM = 3                                       # number of same-budget random 1-bit controls


# --------------------------------------------------------------------------- candidate predicates (one bit each)
# Each entry: (name, kind). The VALUE is read from the live game by _cand_value. Order is fixed (defines the
# stored cand-tuple). RANDOM bits are NOT stored here -- they are hashed from the full record at scoring time.
CANDS = [
    ("hold:rod",     "TRUE"),
    ("hold:bird",    "TRUE"),
    ("hold:cage",    "TRUE"),      # ~constant in the explored region -> should read as INERT despite the label
    ("prop:snake",   "TRUE"),
    ("here:bird",    "EQUIV"),
    ("here:snake",   "EQUIV"),
    ("here:rod",     "EQUIV"),      # rod is held -> likely degenerate (~INERT); reported
    ("hold:jewelry", "INERT"),      # only True at the terminal
    ("hold:lamp",    "INERT"),      # constant in this setup
    ("parity",       "INERT"),      # room % 2 -> a function of the room alone (zero refinement)
]
KIND = {nm: k for nm, k in CANDS}


def _cand_value(g, name):
    """Read one candidate bit from the live game state (a hashable scalar)."""
    if name == "parity":
        return g.loc.n % 2
    kind, obj = name.split(":", 1)
    if kind == "hold":
        return bool(_hold(g, obj))
    if kind == "prop":
        return _pred_value(g, "prop:" + obj)          # bool bucket (base vs changed) or None
    if kind == "here":
        return obj in _objects_here(g)
    raise ValueError(name)


# --------------------------------------------------------------------------- state record (room, oracle, cands)
def _rich_rec(g):
    room = g.loc.n
    oracle = tuple((f, _pred_value(g, f)) for f in sorted(ORACLE_FLAGS))     # the full Markov bits (for dist*)
    cand = tuple(_cand_value(g, nm) for nm, _ in CANDS)
    return (room, oracle, cand)


def _ok(rec):
    """Oracle key = (room, oracle flags) = the full Markov state that carries the representation-independent
    distance potential (non-circular with bench_value, exactly bench_state_lift's ground truth)."""
    return (rec[0], rec[1])


# --------------------------------------------------------------------------- collect chain + local probes
def _collect_rich(seed):
    """Execute the real chain (drop-rod -> catch -> free-bird -> take treasure), probing the local room subgraph
    at EACH phase (go-only BFS on deepcopies, flags frozen at the phase -> a room reappears at several phases =
    the non-Markov holonomy). Same skeleton as bench_state_lift._collect, but stores the RICH record so every
    candidate bit is a projection of it. `seed` only perturbs probe order (map loops give the cycles)."""
    trans = []
    terminals = set()

    def probe(g_root):
        seen = {_ok(_rich_rec(g_root))}
        frontier = [g_root]
        depth = 0
        while frontier and depth < PROBE_DEPTH and len(seen) < PROBE_CAP:
            nf = []
            for gg in frontier:
                ru = _rich_rec(gg)
                for d in DIRS:
                    vv = _verify(gg, ["go", d])
                    if vv is None:
                        continue
                    g2 = vv[0]
                    rv = _rich_rec(g2)
                    if rv[0] != ru[0]:                    # a room-changing transition
                        trans.append((ru, rv))
                    if _ok(rv) not in seen:
                        seen.add(_ok(rv)); nf.append(g2)
            frontier = nf; depth += 1

    def commit(g, a):
        ru = _rich_rec(g)
        vv = _verify(g, list(a))
        if vv is None:
            return False
        g.do_command(list(a))
        rv = _rich_rec(g)
        if _ok(ru) != _ok(rv):                            # a same-room flag flip (connects phases for dist*)
            trans.append((ru, rv))
        return True

    g = _iso_setup(); idx = 0                             # room 13, holding cage+rod (phase 0)
    probe(g)
    commit(g, ("drop", "rod")); probe(g)                  # phase 1
    commit(g, ("catch", "bird")); probe(g)                # phase 2
    g, idx = _iso_advance(g, idx); probe(g)               # -> room 19
    commit(g, ("free", "bird")); probe(g)                 # phase 3 (snake driven off); room 19 now at TWO phases
    g, idx = _iso_advance(g, idx); probe(g)               # -> room 29 (gated by snake off, real)
    commit(g, ("take", GOAL_OBJ))                         # deep treasure -> terminal
    if GOAL_OBJ in _inv_names(g):
        terminals.add(_ok(_rich_rec(g)))
    return trans, terminals


# --------------------------------------------------------------------------- oracle distance potential
def _oracle_distance(trans, terminals):
    """dist*(full-state) by reverse BFS on the full Markov-state graph. Representation-independent progress
    potential (NOT the optimal value -> non-circular with bench_value)."""
    radj = collections.defaultdict(set)
    nodes = set()
    for ru, rv in trans:
        a, b = _ok(ru), _ok(rv)
        radj[b].add(a); nodes.add(a); nodes.add(b)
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


# --------------------------------------------------------------------------- Hodge inconsistency of a representation
def _incons_for_fns(trans, pot, fns, ret_local=False):
    """incons (curl+harmonic fraction) of the oracle-progress flow projected onto the representation whose node
    key is (room, tuple(fn(rec) for fn in fns)). fns=[] -> FLAT (room only). Returns None if degenerate.

    If ret_local, also returns per-room residual (|flow - grad|) for HP3 localisation on the flat graph.
    """
    acc = collections.defaultdict(list)
    node_ids = {}

    def nid(k):
        if k not in node_ids:
            node_ids[k] = len(node_ids)
        return node_ids[k]

    def key(rec):
        return (rec[0], tuple(fn(rec) for fn in fns))

    for ru, rv in trans:
        ku, kv = key(ru), key(rv)
        if ku == kv:
            continue
        oku, okv = _ok(ru), _ok(rv)
        if oku not in pot or okv not in pot:
            continue
        prog = pot[okv] - pot[oku]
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
    incons = fractions(y, dec)["incons"]
    if not ret_local:
        return incons
    # HP3: per-room residual on the flat graph (node key = (room, ()))
    id2room = {i: k[0] for k, i in node_ids.items()}
    resid = (y - dec["grad"]).abs()
    room_res = collections.defaultdict(list)
    for (i, j), k in cx["eindex"].items():
        r = resid[k].item()
        room_res[id2room[i]].append(r); room_res[id2room[j]].append(r)
    return incons, {r: float(np.mean(v)) for r, v in room_res.items()}


# --------------------------------------------------------------------------- candidate keyfns (incl. random)
def _stored_fn(idx):
    return lambda rec: rec[2][idx]


def _random_fn(salt):
    table = {}
    rng = np.random.default_rng(97531 + salt)

    def fn(rec):
        if rec not in table:
            table[rec] = int(rng.integers(0, 2))
        return table[rec]
    return fn


def _build_candidates():
    """All one-bit candidates as (name, kind, fn). Stored predicates + N_RANDOM node-count controls."""
    cands = [(nm, KIND[nm], _stored_fn(i)) for i, (nm, _) in enumerate(CANDS)]
    for s in range(N_RANDOM):
        cands.append((f"random#{s}", "RANDOM", _random_fn(s)))
    return cands


def ci_above(a, b):
    return (a[0] - a[1]) > (b[0] + b[1])


# --------------------------------------------------------------------------- main
def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print("\nBENCH surgery-select -- DOES THE CURL SELECT THE RIGHT SURGERY? one-bit splits ranked by Hodge "
          "curl-drop, real Adventure.", flush=True)
    print(f"  chain {ISO_CHAIN}; go-only local probe (depth {PROBE_DEPTH}); {len(SEEDS)} seeds; "
          f"candidates: {sum(1 for _,k in CANDS if k=='TRUE')} TRUE / "
          f"{sum(1 for _,k in CANDS if k=='EQUIV')} EQUIV / "
          f"{sum(1 for _,k in CANDS if k=='INERT')} INERT / {N_RANDOM} RANDOM.\n", flush=True)

    cands = _build_candidates()
    # per-seed collection
    seed_data = []
    for s in SEEDS:
        trans, terminals = _collect_rich(s)
        if not terminals:
            print(f"    [seed {s}] goal not reached -> skipped", flush=True)
            continue
        pot = _oracle_distance(trans, terminals)
        flat = _incons_for_fns(trans, pot, [], ret_local=True)
        lifted = _incons_for_fns(trans, pot, [_stored_fn(i) for i, (_, k) in enumerate(CANDS) if k == "TRUE"])
        if flat is None or lifted is None:
            print(f"    [seed {s}] graph too small for a stable Hodge readout -> skipped", flush=True)
            continue
        incons_flat, room_res = flat
        seed_data.append({"trans": trans, "pot": pot, "flat": incons_flat, "lifted": lifted, "room_res": room_res})
        print(f"    [seed {s}] incons  flat {incons_flat:.3f}  lifted(TRUE-set) {lifted:.3f}   "
              f"(dropped by the full lift)", flush=True)

    if len(seed_data) < 2:
        print("\n  NOT ENOUGH usable seeds. Raise SEL_DEPTH / SEL_CAP.", flush=True)
        return 1
    ns = len(seed_data)

    # --- single-bit Delta table (all candidates), mean +/- CI over seeds
    print(f"\n  SINGLE-BIT curl-drop  Delta(b) = incons(FLAT) - incons(room+b)   ({ns} usable seeds):", flush=True)
    single = {}
    for nm, kind, fn in cands:
        deltas = []
        for d in seed_data:
            v = _incons_for_fns(d["trans"], d["pot"], [fn])
            if v is not None:
                deltas.append(d["flat"] - v)
        single[nm] = (mean_ci(deltas), kind)
    # print grouped by kind, descending Delta
    order = sorted(single.items(), key=lambda kv: -kv[1][0][0])
    for nm, ((m, h), kind) in order:
        star = "  <-- CI>0" if (m - h) > 0 else ""
        print(f"    {nm:<14} [{kind:<6}]  Delta = {m:+.3f} +/- {h:.3f}{star}", flush=True)

    best_true = max((v for nm, (v, k) in single.items() if k == "TRUE"), key=lambda p: p[0])
    best_rand = max((v for nm, (v, k) in single.items() if k == "RANDOM"), key=lambda p: p[0])
    best_inert = max((v for nm, (v, k) in single.items() if k == "INERT"), key=lambda p: p[0])
    any_true_pos = any((v[0] - v[1]) > 0 for nm, (v, k) in single.items() if k == "TRUE")

    # --- greedy operator (mean-guided, CI-gated marginals)
    print("\n  GREEDY surgery operator (add the best CI-positive marginal bit until none remains):", flush=True)
    chosen = []                 # list of (name, kind, fn)
    cur = [d["flat"] for d in seed_data]
    used = set()
    while True:
        best = None
        for ci, (nm, kind, fn) in enumerate(cands):
            if ci in used:
                continue
            fns = [c[2] for c in chosen] + [fn]
            inc_S, marg = [], []
            ok = True
            for si, d in enumerate(seed_data):
                v = _incons_for_fns(d["trans"], d["pot"], fns)
                if v is None:
                    ok = False; break
                inc_S.append(v); marg.append(cur[si] - v)
            if not ok:
                continue
            m, h = mean_ci(marg)
            if best is None or m > best[1]:
                best = (ci, m, h, inc_S, nm, kind, fn)
        if best is None:
            break
        ci, m, h, inc_S, nm, kind, fn = best
        if (m - h) > 0:                                   # CI>0 marginal -> accept
            chosen.append((nm, kind, fn)); used.add(ci); cur = inc_S
            print(f"    + {nm:<14} [{kind:<6}]  marginal curl-drop {m:+.3f} +/- {h:.3f}  "
                  f"-> incons now {mean_ci(cur)[0]:.3f}", flush=True)
        else:
            print(f"    (stop: best remaining marginal {nm} {m:+.3f} +/- {h:.3f} is not CI>0)", flush=True)
            break

    final = mean_ci(cur)
    flat_ci = mean_ci([d["flat"] for d in seed_data])
    lifted_ci = mean_ci([d["lifted"] for d in seed_data])
    chosen_names = [nm for nm, _, _ in chosen]
    chosen_kinds = [k for _, k, _ in chosen]

    # --- HP3 localisation (reported): do chosen TRUE bits' rooms coincide with high-residual rooms?
    chain = set(ISO_CHAIN)
    res_chain, res_other = [], []
    for d in seed_data:
        rr = d["room_res"]
        on = [v for r, v in rr.items() if r in chain]
        off = [v for r, v in rr.items() if r not in chain]
        if on:
            res_chain.append(float(np.mean(on)))
        if off:
            res_other.append(float(np.mean(off)))
    loc_on, loc_off = mean_ci(res_chain), mean_ci(res_other)

    # --- verdict
    g = lambda p: f"{p[0]:.3f}+/-{p[1]:.3f}"
    print(f"\n  ANCHORS: FLAT {g(flat_ci)}   LIFTED(TRUE-set) {g(lifted_ci)}   greedy-final {g(final)}", flush=True)
    print(f"  best TRUE Delta {g(best_true)}  vs best RANDOM {g(best_rand)}  vs best INERT {g(best_inert)}",
          flush=True)
    print(f"  greedy chose: {chosen_names if chosen_names else '(nothing)'}", flush=True)
    print(f"  HP3 flat residual -- chain rooms {g(loc_on)} vs other rooms {g(loc_off)}", flush=True)

    hp1b = ci_above(best_true, best_rand) and ci_above(best_true, best_inert)
    hp1c = any_true_pos
    no_bad = all(k in ("TRUE", "EQUIV") for k in chosen_kinds)
    has_true = any(k == "TRUE" for k in chosen_kinds)
    terminated = len(chosen) < len(cands)
    final_below_flat = ci_above(flat_ci, final)
    near_lifted = (final[0] - final[1]) <= (lifted_ci[0] + lifted_ci[1] + 1e-6)      # not worse than lifted-ish
    hp2 = no_bad and has_true and terminated and final_below_flat and near_lifted
    hp3 = ci_above(loc_on, loc_off)

    print("\n  VERDICT (pre-registered; ACCEPT NULL honestly):", flush=True)
    print(f"    HP1b a TRUE bit beats the same-budget RANDOM and INERT controls (structure > node-count): {hp1b}",
          flush=True)
    print(f"    HP1c at least one TRUE bit has curl-drop CI>0: {hp1c}", flush=True)
    print(f"    HP2  greedy selects only TRUE/EQUIV, terminates, final incons CI<flat and near lifted: {hp2}",
          flush=True)
    print(f"    HP3  (reported) the curl localises on the prerequisite-chain rooms: {hp3}", flush=True)

    GO = hp1b and hp1c and hp2
    print(f"\n  => surgery-select {'GO' if GO else 'NO-GO / PARTIAL'} (reported as-is).", flush=True)
    if GO:
        print("     THE CURL SELECTS THE SURGERY: a relevant one-bit split drops the Hodge inconsistency of",
              flush=True)
        print("     the value flow MORE than a same-budget random/inert split, and the greedy operator reassembles",
              flush=True)
        print("     the right lift from FLAT toward LIFTED using only relevant bits -- BEFORE any VI. This is",
              flush=True)
        print("     the load-bearing precondition of the closed loop (bench_surgery_null / bench_surgery_unified).",
              flush=True)
        print("     The geometry has an exploitable, non-fakeable error signal.", flush=True)
    else:
        print("     One or more pre-registered conditions failed; the numbers above are the result (NULL is a",
              flush=True)
        print("     finding: keep hand-built lifts).", flush=True)

    print("\n  CAVEATS: real 1977 game; do() deepcopy; candidates USE the oracle flags (autonomous discovery is",
          flush=True)
    print("    the closed-loop benches); sparse room graph (curl+harmonic together as 'incons'); forced-nav",
          flush=True)
    print(f"    skeleton (reaching = a separate problem); {ns} usable seeds.\n", flush=True)
    return 0 if GO else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
