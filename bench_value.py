# =============================================================================
# File: bench_value.py
#
# Description:
#   Bench: value is the gradient (Hodge potential) of the reward flow; a
#   magnitude-matched curl field is a money-pump that changes optimal
#   behaviour.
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

"""BENCH value -- VALUE IS THE GRADIENT (Hodge potential) of the reward flow; the CURL is a
money-pump (a circulating reward no value function over states can represent).

CLAIM (paper, Section "Value is the gradient"). The value-iteration potential is the HodgeRank
potential of the reward flow: a shaping field F(s,s') = gamma*Phi(s') - Phi(s) is an exact 1-cochain
(the Ng-Harada-Russell policy-invariance theorem re-read as EXACTNESS), hence invisible to optimal
behaviour and absorbed as a potential shift V -> V - Phi; conversely, the component of a reward
perturbation that CHANGES optimal behaviour is its non-gradient (curl+harmonic) part -- a
money-pump: a loop the greedy policy gains by traversing forever.

PRE-REGISTERED (ACCEPT NULL honestly):
  HV1  A pure-gradient shaping field of matched edge-magnitude leaves optimality intact and shifts
       the value by exactly the Hodge potential.
  HV2  A magnitude-matched CURL field changes behaviour; Hodge-projecting the curl OUT restores
       invariance; behaviour is driven by the curl, not the magnitude.
  HV3  The curl LOCALISES on the injected loop (average precision of the per-triangle curl energy).
  GO iff HV1 AND HV2.

SUBSTRATE. Runtime MDPs: random connected graphs, N=12 nodes, degree ~4 (rich in triangles), one
absorbing goal, step cost, gamma=0.99. Both fields are magnitude-matched in edge L2 norm, so ONLY
conservativity differs. 10 graph seeds; the Hodge instrument is seedless; NO training term.

CAVEATS. Synthetic runtime MDP; single injected loop; discounted coboundary -> the gradient field is
only NEAR-exact (grad_frac < 1 reported); VI capped/clipped to bound the money pump.

Run: python bench_value.py
"""

import os
import sys

import torch

from metrology import mean_ci
from hodge import (
    build_complex, flow_vector, hodge_decompose, fractions, curl_per_triangle,
    pearson, average_precision,
)

torch.set_num_threads(4)

WORLDS_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "value_worlds")

N_NODES = 12
DEG = 4                      # target degree -> plenty of filled triangles for curl
GAMMA = 0.99                # near-1 -> coboundary near-exact for Hodge, yet bounds the money pump
STEP_COST = -0.05           # per-move cost -> VI proper, shortest path well-defined
GOAL_BONUS = 1.0
FIELD_NORM = 2.0            # common edge L2-norm of both shaping fields (magnitude-matched)
VI_ITERS = 400
V_CLIP = 50.0
SEEDS = list(range(10))     # graph seeds (>=10 discipline); Hodge instrument is seedless


# --------------------------------------------------------------------------- graph + MDP
def make_graph(n: int, deg: int, gen: torch.Generator):
    """Random connected undirected graph, ~deg per node. Returns (adj sets, edge list i<j, one triangle loop)."""
    # start from a random spanning tree (guarantees connectivity), then add random edges to reach the degree.
    perm = torch.randperm(n, generator=gen).tolist()
    edges = set()
    for a in range(1, n):
        b = perm[torch.randint(0, a, (1,), generator=gen).item()]
        edges.add((min(perm[a], b), max(perm[a], b)))
    target = deg * n // 2
    tries = 0
    while len(edges) < target and tries < 50 * target:
        i = torch.randint(0, n, (1,), generator=gen).item()
        j = torch.randint(0, n, (1,), generator=gen).item()
        if i != j:
            edges.add((min(i, j), max(i, j)))
        tries += 1
    edges = sorted(edges)
    adj = [set() for _ in range(n)]
    for (i, j) in edges:
        adj[i].add(j); adj[j].add(i)
    # find a triangle to host the money-pump loop
    loop = None
    for (i, j) in edges:
        common = adj[i] & adj[j]
        if common:
            k = sorted(common)[0]
            loop = (i, j, k)
            break
    return adj, edges, loop


def value_iteration(n, adj, goal, edge_reward):
    """VI backward on the graph MDP. edge_reward(s,s')-> shaping on the directed move. Returns (V, policy)."""
    V = torch.zeros(n)
    goal_t = goal
    for _ in range(VI_ITERS):
        Vn = V.clone()
        for s in range(n):
            if s == goal_t:
                Vn[s] = 0.0
                continue
            best = -1e18
            for sp in adj[s]:
                r = STEP_COST + edge_reward(s, sp) + (GOAL_BONUS if sp == goal_t else 0.0)
                q = r + GAMMA * (0.0 if sp == goal_t else V[sp])
                if q > best:
                    best = q
            Vn[s] = max(min(best, V_CLIP), -V_CLIP)
        if float((Vn - V).abs().max()) < 1e-7:
            V = Vn
            break
        V = Vn
    policy = {}
    for s in range(n):
        if s == goal_t:
            continue
        best, arg = -1e18, None
        for sp in adj[s]:
            r = STEP_COST + edge_reward(s, sp) + (GOAL_BONUS if sp == goal_t else 0.0)
            q = r + GAMMA * (0.0 if sp == goal_t else V[sp])
            if q > best:
                best, arg = q, sp
        policy[s] = arg
    return V, policy


def policy_match(pa, pb, goal, n):
    """Fraction of non-goal states where two policies agree (RAW argmax equality -- tie-sensitive, reported only)."""
    same = sum(1 for s in range(n) if s != goal and pa.get(s) == pb.get(s))
    return same / max(n - 1, 1)


def base_optimal_sets(n, adj, goal, V0, tol=1e-6):
    """For each non-goal state, the set of BASE-OPTIMAL next-moves (Q0 within tol of the max) under the base task.

    This is the tie-aware invariance instrument: Ng-Harada-Russell guarantees the shaped policy stays OPTIMAL for
    the base task, NOT that argmax tie-breaking is identical. Two equal-length shortest paths make raw argmax
    disagree while both remain optimal -- so we score 'did the shaped policy pick a base-optimal action'.
    """
    opt = {}
    for s in range(n):
        if s == goal:
            continue
        qs = {}
        for sp in adj[s]:
            qs[sp] = STEP_COST + (GOAL_BONUS if sp == goal else 0.0) + GAMMA * (0.0 if sp == goal else float(V0[sp]))
        m = max(qs.values())
        opt[s] = {sp for sp, q in qs.items() if q >= m - tol}
    return opt


def optimality_preserved(policy, opt_sets, goal, n):
    """Fraction of non-goal states where the policy picks a BASE-OPTIMAL move (the theorem's real content)."""
    ok = sum(1 for s in range(n) if s != goal and policy.get(s) in opt_sets[s])
    return ok / max(n - 1, 1)


def captured_fraction(policy, goal, n):
    """Fraction of start states whose greedy rollout never reaches the goal (caught by the money-pump loop)."""
    caught = 0
    for s0 in range(n):
        if s0 == goal:
            continue
        s, seen, ok = s0, set(), False
        for _ in range(4 * n):
            if s == goal:
                ok = True; break
            if s in seen:
                break
            seen.add(s); s = policy[s]
        if not ok:
            caught += 1
    return caught / max(n - 1, 1)


# --------------------------------------------------------------------------- fields
def edge_dict_from_flow(cx, y):
    """Directed reward dict from an antisymmetric edge-vector: F(i->j)=y_e, F(j->i)=-y_e over canonical edges."""
    d = {}
    for e, k in cx["eindex"].items():
        i, j = e
        d[(i, j)] = float(y[k]); d[(j, i)] = -float(y[k])
    return d


def scale_to_norm(y, target):
    nrm = float(y.norm()) + 1e-9
    return y * (target / nrm)


# --------------------------------------------------------------------------- per-seed evaluation
def eval_seed(seed: int):
    gen = torch.Generator().manual_seed(1000 + seed)
    adj, edges, loop = make_graph(N_NODES, DEG, gen)
    cx = build_complex(N_NODES, edges)
    goal = torch.randint(0, N_NODES, (1,), generator=gen).item()

    # base MDP
    zero = lambda s, sp: 0.0
    V0, pi0 = value_iteration(N_NODES, adj, goal, zero)
    opt0 = base_optimal_sets(N_NODES, adj, goal, V0)   # tie-aware invariance instrument

    # --- gradient field: F = gamma*Phi(s') - Phi(s), a discounted coboundary (pure gradient) ---
    Phi = torch.randn(N_NODES, generator=gen)
    Phi = Phi - Phi.mean()
    # scale Phi so the antisymmetric flow y_grad = Phi[j]-Phi[i] hits FIELD_NORM
    y_grad_raw = torch.tensor([Phi[j] - Phi[i] for (i, j) in cx["edges"]])
    scale = FIELD_NORM / (float(y_grad_raw.norm()) + 1e-9)
    Phi = Phi * scale
    grad_reward = lambda s, sp: float(GAMMA * Phi[sp] - Phi[s])
    Vg, pig = value_iteration(N_NODES, adj, goal, grad_reward)
    # Hodge read of the (antisymmetrized) gradient field
    y_grad = torch.tensor([float((GAMMA * Phi[j] - Phi[i]) - (GAMMA * Phi[i] - Phi[j])) / 2.0
                           for (i, j) in cx["edges"]])
    dec_g = hodge_decompose(cx, y_grad); fr_g = fractions(y_grad, dec_g)
    v_shift = (Vg - V0)
    mask = torch.tensor([s != goal for s in range(N_NODES)])
    corr_shift = abs(pearson(v_shift[mask], (-Phi)[mask]))   # V_shaped - V_base = -Phi (Ng et al)
    match_g = policy_match(pig, pi0, goal, N_NODES)
    opt_g = optimality_preserved(pig, opt0, goal, N_NODES)   # theorem's real content (tie-aware)

    # --- curl field: circulate +m around the loop triangle, magnitude-matched ---
    i, j, k = loop
    y_curl = torch.zeros(len(cx["edges"]))
    for (a, b) in [(i, j), (j, k), (k, i)]:
        s = 1.0 if a < b else -1.0
        y_curl[cx["eindex"][(min(a, b), max(a, b))]] += s
    y_curl = scale_to_norm(y_curl, FIELD_NORM)
    curl_dict = edge_dict_from_flow(cx, y_curl)
    curl_reward = lambda s, sp: curl_dict.get((s, sp), 0.0)
    Vc, pic = value_iteration(N_NODES, adj, goal, curl_reward)
    dec_c = hodge_decompose(cx, y_curl); fr_c = fractions(y_curl, dec_c)
    match_c = policy_match(pic, pi0, goal, N_NODES)
    opt_c = optimality_preserved(pic, opt0, goal, N_NODES)
    capture_c = captured_fraction(pic, goal, N_NODES)

    # shuffle floor for the curl field's inconsistency (permute edge values -> its null structure)
    perm = torch.randperm(len(y_curl), generator=torch.Generator().manual_seed(7000 + seed))
    fr_c_shuf = fractions(y_curl[perm], hodge_decompose(cx, y_curl[perm]))

    # --- DECISIVE control: Hodge-project OUT the curl (keep grad+harmonic), re-run VI ---
    y_proj = dec_c["grad"] + dec_c["harm"]                  # curl removed
    proj_dict = edge_dict_from_flow(cx, y_proj)
    proj_reward = lambda s, sp: proj_dict.get((s, sp), 0.0)
    Vp, pip = value_iteration(N_NODES, adj, goal, proj_reward)
    match_proj = policy_match(pip, pi0, goal, N_NODES)
    opt_proj = optimality_preserved(pip, opt0, goal, N_NODES)

    # --- HV3 localisation: does curl point at the loop triangle? ---
    ct = curl_per_triangle(cx, y_curl).abs()
    labels = torch.tensor([1.0 if set(t) == {i, j, k} else 0.0 for t in cx["tris"]])
    ap = average_precision(ct, labels) if labels.sum() > 0 else float("nan")

    return {
        "grad_frac_g": fr_g["grad_frac"], "corr_shift": corr_shift, "match_g": match_g, "opt_g": opt_g,
        "match_c": match_c, "opt_c": opt_c, "capture_c": capture_c,
        "incons_c": fr_c["incons"], "incons_c_shuf": fr_c_shuf["incons"],
        "match_proj": match_proj, "opt_proj": opt_proj, "ap_loc": ap,
        "world": {"edges": cx["edges"], "goal": goal, "loop": loop},
    }


def ci_above(a, b): return (a[0] - a[1]) > (b[0] + b[1])
def ci_below(a, b): return (a[0] + a[1]) < (b[0] - b[1])


def main() -> int:
    print("\nBENCH value -- VALUE = the GRADIENT (Hodge potential) of the reward-flow; the CURL is a money-pump.",
          flush=True)
    print(f"  runtime MDP N={N_NODES} deg~{DEG} gamma={GAMMA}; {len(SEEDS)} graph seeds; Hodge instrument seedless; "
          f"NO training term.\n", flush=True)

    rows = [eval_seed(s) for s in SEEDS]
    os.makedirs(WORLDS_OUT, exist_ok=True)
    torch.save([r["world"] for r in rows], os.path.join(WORLDS_OUT, "graphs.pt"))

    agg = {k: mean_ci([r[k] for r in rows]) for k in
           ("grad_frac_g", "corr_shift", "match_g", "opt_g", "match_c", "opt_c", "capture_c",
            "incons_c", "incons_c_shuf", "match_proj", "opt_proj", "ap_loc")}
    g = lambda p: f"{p[0]:5.3f}+/-{p[1]:.3f}"

    print("  GRADIENT field (pure potential / conservative shaping):", flush=True)
    print(f"    grad_frac (Hodge)        {g(agg['grad_frac_g'])}   (fraction of the field that is a pure gradient)",
          flush=True)
    print(f"    |corr(V_shift, -Phi)|    {g(agg['corr_shift'])}   (value shift == the Hodge potential, Ng et al)",
          flush=True)
    print(f"    optimality preserved     {g(agg['opt_g'])}   (shaped policy still BASE-OPTIMAL -> value invisible)",
          flush=True)
    print(f"    raw argmax match         {g(agg['match_g'])}   (tie-sensitive; < opt because equal-length paths)",
          flush=True)
    print("\n  CURL field (money-pump / non-conservative, SAME edge-magnitude):", flush=True)
    print(f"    optimality preserved     {g(agg['opt_c'])}   (policy becomes SUB-optimal for base -> behavior changes)",
          flush=True)
    print(f"    raw argmax match         {g(agg['match_c'])}", flush=True)
    print(f"    captured by loop         {g(agg['capture_c'])}   (greedy policy trapped in the money pump)",
          flush=True)
    print(f"    inconsistency (curl+harm){g(agg['incons_c'])}  vs shuffle floor {g(agg['incons_c_shuf'])}",
          flush=True)
    print(f"    optimality AFTER Hodge-projecting OUT the curl    {g(agg['opt_proj'])}   (invariance RESTORED)",
          flush=True)
    print(f"    curl localisation AP on the injected loop         {g(agg['ap_loc'])}", flush=True)

    # ---- pre-registered verdict (load-bearing metric = OPTIMALITY preservation, the theorem's real content) ----
    hv1 = ci_above(agg["opt_g"], (0.99, 0.0)) and ci_above(agg["corr_shift"], (0.95, 0.0)) \
        and ci_above(agg["grad_frac_g"], (0.90, 0.0))
    hv2_behav = ci_below(agg["opt_c"], agg["opt_g"])
    hv2_incons = ci_above(agg["incons_c"], agg["incons_c_shuf"])
    hv2_restore = ci_above(agg["opt_proj"], agg["opt_c"])
    hv2 = hv2_behav and hv2_incons and hv2_restore
    hv3 = ci_above(agg["ap_loc"], (0.30, 0.0))    # chance AP ~ (#loop tris / #tris), typically << 0.3

    print("\n  VERDICT (pre-registered; ACCEPT NULL honestly):", flush=True)
    print(f"    HV1 gradient is invisible value (opt~1, corr>0.95, grad_frac>0.9): {hv1}", flush=True)
    print(f"    HV2 curl is the money pump (opt_c<opt_g, incons>floor, proj restores): {hv2}", flush=True)
    print(f"         [behav={hv2_behav} incons={hv2_incons} restore={hv2_restore}]", flush=True)
    print(f"    HV3 curl localises on the injected loop (AP>chance): {hv3}", flush=True)

    GO = hv1 and hv2
    print(f"\n  => value {'GO' if GO else 'NO-GO / PARTIAL'} (reported as-is).", flush=True)
    if GO:
        print("     VALUE joins the Hodge family: the VI value function IS the GRADIENT/POTENTIAL component of",
              flush=True)
        print("     the reward-flow Hodge decomposition (a pure gradient is invisible to behaviour -- Ng-Harada-",
              flush=True)
        print("     Russell re-read as exactness), and the CURL is a money-pump = a value-space contradiction that",
              flush=True)
        print("     NO value function can represent, localised by the SAME operator that reads time and logical",
              flush=True)
        print("     contradiction in the companion benches of this package.", flush=True)
    else:
        print("     One or more pre-registered conditions failed; see the numbers above (NULL is a result).",
              flush=True)

    print("\n  CAVEATS: synthetic runtime MDP; single injected loop; discounted coboundary -> gradient field only",
          flush=True)
    print("    NEAR-exact (grad_frac<1 reported); VI capped/clipped; 10 graph seeds; Hodge seedless; NO training.",
          flush=True)
    print("    The real-game version of this claim is bench_state_lift.py.\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
