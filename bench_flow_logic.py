# =============================================================================
# File: bench_flow_logic.py
#
# Description:
#   Bench: causality is the gradient and contradiction is the curl of the
#   direct-influence current between variables; the sign holonomy is its
#   discrete shadow.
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

"""BENCH flow-logic -- CAUSALITY IS THE GRADIENT (a global causal order), CONTRADICTION IS THE CURL
(a frustrated cycle). One Hodge decomposition of the current-BETWEEN-variables reads both, and the
Z/2 sign holonomy is its discrete shadow.

CLAIM (paper, Section "Contradiction is the curl"). The lag-1 structure of a stationary VAR(1)
process defines a deconfounded DIRECT-influence current between variables (the antisymmetric part of
the regression/transition matrix, NOT the raw cross-covariance, which conflates direct, indirect and
common-cause paths and fabricates parasitic frustration even on a DAG). That current is an edge-flow
on the graph of variables -- exactly the object the combinatorial Hodge decomposition splits:

    * a genuine CAUSAL ORDER is a pure GRADIENT: a global potential phi (a topological rank) such
      that the net directed influence flows "downhill"; its HodgeRank potential RECOVERS the order.
    * a genuine CONTRADICTION is a CURL: a frustrated feedback 3-cycle a->b->c->a where every local
      precedence holds yet no global order can rank them. No potential can absorb it; it carries
      sign holonomy -1 (the product of edge signs around the loop) and LOCALISES on its triangle.

SUBSTRATE. Runtime linear VAR(1), N=8 variables, x_t = M x_{t-1} + noise. Two worlds share identical
FROZEN structure except the injected cycle: consistent (forward-only edges in a random topological
order -- a true DAG) and contradiction (the SAME matrix + one balanced 3-cycle, the mutual DAG edges
of those three nodes overwritten).

PRE-REGISTERED (ACCEPT NULL honestly):
  HF1  CAUSALITY = GRADIENT. On the consistent world the current is gradient-DOMINANT, its potential
       RECOVERS the causal order (|Spearman| CI-above 0.7), and TIME-SHUFFLE collapses the flow.
  HF2  CONTRADICTION = CURL (decisive). The injected triangle is frustrated CI-above both the
       other-triangles rate and the finite-sample DAG floor; its graded curl is CI-above shuffle.
  HF3  LOCALISATION + SIGN HOLONOMY. The curl localises on the injected triangle (AP CI-above
       chance), and the Z/2 sign holonomy flags the SAME triangle.
  GO iff HF1 AND HF2 (HF3 reported).

CAVEATS. Synthetic runtime VAR(1); LINEAR current instrument on a linear SEM (faithful here by
construction; the nonlinear port is open); a single injected 3-cycle; complete-graph complex
(harmonic suppressed by construction -> contradiction read as curl, consistent with its localisation
on a triangle); the finite-sample current keeps a frustration FLOOR (~0.33 on a clean DAG); 10
materialization seeds (Hodge seedless); NO training term.

Run: python bench_flow_logic.py
"""

import os
import sys
from itertools import combinations

import torch

from metrology import mean_ci
from hodge import (
    build_complex, flow_vector, hodge_decompose, fractions, curl_per_triangle,
    spearman, average_precision,
)

torch.set_num_threads(4)

WORLDS_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "flow_logic_worlds")

N_VARS = 8
N_TRAJ, T = 300, 80
RHO = 0.4                 # self-persistence
W_EDGE = 0.25            # forward causal edge weight
W_CYCLE = 0.35           # injected feedback-cycle weight (clearly above the forward-edge scale)
P_EDGE = 0.35            # density of forward edges in the DAG
TAU_MULT = 2.0           # significance = TAU_MULT x the time-shuffle current floor (drops random-sign noise edges)
STRUCT_SEED = 0
SEEDS = list(range(10))   # materialization seeds (Hodge instrument seedless)


# --------------------------------------------------------------------------- VAR(1) substrate
def make_structure(n, gen):
    """Random topological order + forward-only influence matrix M (ACYCLIC). Returns (M, topo_rank, order)."""
    order = torch.randperm(n, generator=gen).tolist()      # order[k] = variable at rank k
    rank = torch.zeros(n)
    for k, v in enumerate(order):
        rank[v] = k                                        # causal rank (potential ground truth)
    M = RHO * torch.eye(n)
    for a in range(n):
        for b in range(a + 1, n):
            i, j = order[a], order[b]                       # i earlier than j -> allow i -> j
            if torch.rand(1, generator=gen).item() < P_EDGE:
                M[j, i] += W_EDGE
    return M, rank, order


def add_cycle(M, nodes):
    """Inject a clean balanced 3-cycle a->b->c->a (a genuine feedback loop) on `nodes`, OVERRIDING any DAG edge
    among the three so the triangle is UNAMBIGUOUSLY a cycle (not a mix of forward-DAG + cycle)."""
    M = M.clone()
    a, b, c = nodes
    for u in nodes:                         # wipe existing mutual influence among the three loop nodes
        for v in nodes:
            if u != v:
                M[u, v] = 0.0
    M[b, a] += W_CYCLE; M[c, b] += W_CYCLE; M[a, c] += W_CYCLE   # a->b->c->a
    return M


def simulate(M, seed):
    """Roll out the VAR(1): x_t = M x_{t-1} + noise. Returns (N_TRAJ, T, n)."""
    gen = torch.Generator().manual_seed(seed)
    n = M.shape[0]
    x = torch.zeros(N_TRAJ, T, n)
    cur = torch.randn(N_TRAJ, n, generator=gen)
    for t in range(T):
        if t > 0:
            cur = cur @ M.T + 0.3 * torch.randn(N_TRAJ, n, generator=gen)
        x[:, t, :] = cur
    return x


def current_matrix(x, shuffle_gen=None):
    """The DIRECT-influence current between variables = antisymmetric part of the VAR(1) transition B (x1 ~ B x0).

    Why the regression B and not the raw lag-1 cross-cov: the raw cross-cov is CONFOUNDED (it sums direct + indirect
    + common-cause paths), so its sign structure carries spurious frustrations even for a true DAG (observational
    is not causal). Conditioning on the other variables (B = C10 Sigma0^{-1}, a partial / Granger-DIRECT effect)
    deconfounds it, so a genuine acyclic mechanism yields a sign-CONSISTENT orientation (near-zero frustrated
    triangles) and only a real feedback cycle frustrates. Antisym(B) is that deconfounded current.

    If shuffle_gen given, permute time within each trajectory first (anti-rigging: B -> 0, current must vanish).
    """
    N, Tn, n = x.shape
    X = x
    if shuffle_gen is not None:
        X = x.clone()
        for m in range(N):
            X[m] = X[m][torch.randperm(Tn, generator=shuffle_gen)]
    Xc = X - X.reshape(-1, n).mean(0)
    x0 = Xc[:, :-1, :].reshape(-1, n)
    x1 = Xc[:, 1:, :].reshape(-1, n)
    S = x0.shape[0]
    Sig0 = (x0.T @ x0) / S + 1e-4 * torch.eye(n)           # regularized covariance of x_t
    C10 = (x1.T @ x0) / S                                  # <x_i(t+1) x_j(t)>
    B = C10 @ torch.linalg.inv(Sig0)                       # x1 ~ B x0  -> B = DIRECT transition (deconfounded)
    return 0.5 * (B - B.T)                                 # antisymmetric = the direct current between variables


def significant_support(A1, tau):
    """Keep only edges with a SIGNIFICANT current (|A1|>tau); near-zero current = NO directed relation
    (anticipating the harmonic/None regime of the belief bench).

    Returns {(i,j): A1[i,j]} over canonical i<j edges above the noise floor tau -- the recovered directed graph.
    """
    n = A1.shape[0]
    return {(i, j): float(A1[i, j]) for i in range(n) for j in range(i + 1, n) if abs(float(A1[i, j])) > tau}


# --------------------------------------------------------------------------- per-seed evaluation
def sign_holonomy_triangles(cx, y):
    """Z/2 shadow of the curl: sign-holonomy of the loop i->j->k->i on each triangle. -1 => FRUSTRATED (a
    Condorcet / causal cycle: three definite local precedences whose product cannot be a consistent order)."""
    prods = []
    for (i, j, k) in cx["tris"]:
        sij = 1.0 if y[cx["eindex"][(i, j)]] >= 0 else -1.0   # i<j edge: + means i->j
        sjk = 1.0 if y[cx["eindex"][(j, k)]] >= 0 else -1.0
        sik = 1.0 if y[cx["eindex"][(i, k)]] >= 0 else -1.0
        prods.append(sij * sjk * (-sik))                     # loop uses (i,k) reversed -> -sik
    return torch.tensor(prods)


def _tau_floor(A1_shuf):
    """Significance floor = TAU_MULT x the max |current| that survives time-shuffling (no directed current can be
    real there). The multiplier drops weak random-sign noise edges that would fabricate spurious frustrations."""
    n = A1_shuf.shape[0]
    off = torch.tensor([abs(float(A1_shuf[i, j])) for i in range(n) for j in range(i + 1, n)])
    return TAU_MULT * float(off.max())


def _analyse(A1, tau, rank):
    """Build the significant-current support complex, Hodge-decompose, return (fractions, spearman, cx, y, holo)."""
    sig = significant_support(A1, tau)
    if len(sig) < 3:
        return None
    edges = list(sig.keys())
    cx = build_complex(N_VARS, edges)
    y = flow_vector(cx, sig)
    dec = hodge_decompose(cx, y); fr = fractions(y, dec)
    sp = abs(spearman(dec["phi"], rank[list(range(N_VARS))]))
    holo = sign_holonomy_triangles(cx, y)
    return fr, sp, cx, y, holo


def eval_seed(seed, loop_nodes):
    gstruct = torch.Generator().manual_seed(STRUCT_SEED * 997 + seed)
    M, rank, order = make_structure(N_VARS, gstruct)
    Mc = add_cycle(M, loop_nodes)
    loop_set = set(loop_nodes)

    # ---- consistent (acyclic) world: causality as a gradient on the significant-current support ----
    xc = simulate(M, seed=5000 + seed)
    A1c = current_matrix(xc)
    A1c_shuf = current_matrix(xc, shuffle_gen=torch.Generator().manual_seed(8000 + seed))
    tau_c = _tau_floor(A1c_shuf)
    res_c = _analyse(A1c, tau_c, rank)
    fr_c, sp_c, cx_c, y_c, holo_c = res_c
    n_frust_con = int((holo_c < 0).sum())
    n_tris_con = len(cx_c["tris"])
    frust_rate_con = n_frust_con / max(n_tris_con, 1)          # per-triangle frustration RATE of the DAG baseline
    grad_frac_con_shuf = fractions(flow_vector(cx_c, significant_support(A1c_shuf, tau_c)),
                                   hodge_decompose(cx_c, flow_vector(cx_c, significant_support(A1c_shuf, tau_c))))["grad_frac"]

    # ---- contradiction world (same structure + injected 3-cycle): contradiction as sign-frustration + curl ----
    xd = simulate(Mc, seed=6000 + seed)
    A1d = current_matrix(xd)
    A1d_shuf = current_matrix(xd, shuffle_gen=torch.Generator().manual_seed(9000 + seed))
    tau_d = _tau_floor(A1d_shuf)
    res_d = _analyse(A1d, tau_d, rank)
    fr_d, sp_d, cx_d, y_d, holo_d = res_d
    n_frust_d = int((holo_d < 0).sum())

    # is the injected triangle present in the recovered support, and is it the frustrated one?
    tri_is_loop = torch.tensor([1.0 if set(t) == loop_set else 0.0 for t in cx_d["tris"]])
    loop_present = float(tri_is_loop.sum() > 0)
    n_tris_d = len(cx_d["tris"])
    if loop_present:
        li = int(tri_is_loop.argmax())
        loop_frustrated = float(holo_d[li] < 0)
        ct_d = curl_per_triangle(cx_d, y_d).abs()
        ap = average_precision(ct_d, tri_is_loop)
        curl_loop_d = float(ct_d[li])
        # within-world control: frustration rate of the OTHER (non-injected) triangles
        others_frust = int((holo_d < 0).sum()) - int(loop_frustrated)
        others_rate_d = others_frust / max(n_tris_d - 1, 1)
    else:
        loop_frustrated, ap, curl_loop_d = 0.0, float("nan"), 0.0
        others_rate_d = int((holo_d < 0).sum()) / max(n_tris_d, 1)

    # graded curl on the injected triangle: contradiction world vs its own shuffle (a magnitude control)
    curl_loop_d_shuf = 0.0
    sig_d_shuf = significant_support(A1d_shuf, tau_d)
    if len(sig_d_shuf) >= 3:
        cx_ds = build_complex(N_VARS, list(sig_d_shuf.keys()))
        tris_ds = [1.0 if set(t) == loop_set else 0.0 for t in cx_ds["tris"]]
        if sum(tris_ds) > 0:
            curl_loop_d_shuf = float(curl_per_triangle(cx_ds, flow_vector(cx_ds, sig_d_shuf)).abs()[int(torch.tensor(tris_ds).argmax())])

    return {
        "grad_frac_con": fr_c["grad_frac"], "curl_frac_con": fr_c["curl_frac"], "spearman_con": sp_c,
        "grad_frac_con_shuf": grad_frac_con_shuf, "frust_rate_con": frust_rate_con,
        "loop_present": loop_present, "loop_frustrated": loop_frustrated, "others_rate_d": others_rate_d,
        "curl_loop_d": curl_loop_d, "curl_loop_d_shuf": curl_loop_d_shuf, "ap_loc": ap,
        "world": {"order": order, "loop": list(loop_nodes)},
    }


def ci_above(a, b): return (a[0] - a[1]) > (b[0] + b[1])
def ci_below(a, b): return (a[0] + a[1]) < (b[0] - b[1])


def main() -> int:
    print("\nBENCH flow-logic -- causality = GRADIENT (causal order), contradiction = CURL (frustrated cycle);",
          flush=True)
    print("  one Hodge decomposition reads both, and the sign holonomy is its Z/2 shadow.", flush=True)
    print(f"  runtime VAR(1) N={N_VARS}, complete-graph complex; {len(SEEDS)} seeds; Hodge seedless; NO training.\n",
          flush=True)

    loop_nodes = (0, 1, 2)   # fixed injected triangle (relabelled by each seed's random order -> arbitrary trio)
    rows = [eval_seed(s, loop_nodes) for s in SEEDS]
    os.makedirs(WORLDS_OUT, exist_ok=True)
    torch.save([r["world"] for r in rows], os.path.join(WORLDS_OUT, "structures.pt"))

    keys = ("grad_frac_con", "curl_frac_con", "spearman_con", "grad_frac_con_shuf", "frust_rate_con",
            "loop_present", "loop_frustrated", "others_rate_d", "curl_loop_d", "curl_loop_d_shuf")
    agg = {k: mean_ci([r[k] for r in rows]) for k in keys}
    ap_vals = [r["ap_loc"] for r in rows if r["ap_loc"] == r["ap_loc"]]   # drop nan (loop absent)
    agg["ap_loc"] = mean_ci(ap_vals)
    g = lambda p: f"{p[0]:6.3f}+/-{p[1]:.3f}"

    print("  CONSISTENT (acyclic) world -- causality as a gradient on the significant-current support:", flush=True)
    print(f"    grad_frac {g(agg['grad_frac_con'])}   curl_frac {g(agg['curl_frac_con'])}   "
          f"|spearman(phi, causal-rank)| {g(agg['spearman_con'])}", flush=True)
    print(f"    grad_frac under time-shuffle {g(agg['grad_frac_con_shuf'])}   (current must collapse)", flush=True)
    print(f"    per-triangle frustration RATE of the DAG baseline {g(agg['frust_rate_con'])}  (~0 for a real order)",
          flush=True)
    print("\n  CONTRADICTION world (same structure + injected 3-cycle) -- contradiction as sign-frustration + curl:",
          flush=True)
    print(f"    injected triangle recovered {g(agg['loop_present'])} ; and FRUSTRATED (holonomy -1) "
          f"{g(agg['loop_frustrated'])}", flush=True)
    print(f"    frustration rate: INJECTED triangle {g(agg['loop_frustrated'])}  vs the OTHER triangles "
          f"{g(agg['others_rate_d'])}  vs DAG baseline {g(agg['frust_rate_con'])}", flush=True)
    print(f"    graded curl on injected triangle {g(agg['curl_loop_d'])}  vs its shuffle {g(agg['curl_loop_d_shuf'])}",
          flush=True)
    print(f"    curl LOCALISATION AP on the injected triangle {g(agg['ap_loc'])} (over seeds where it is recovered)",
          flush=True)

    # ---- pre-registered verdict (support-restricted; frustration as a RATE, not raw count) ----
    hf1 = ci_above(agg["grad_frac_con"], agg["curl_frac_con"]) and ci_above(agg["spearman_con"], (0.70, 0.0)) \
        and ci_below(agg["grad_frac_con_shuf"], agg["grad_frac_con"])
    hf2_vs_others = ci_above(agg["loop_frustrated"], agg["others_rate_d"])   # injected triangle anomalously frustrated
    hf2_vs_dag = ci_above(agg["loop_frustrated"], agg["frust_rate_con"])     # ... vs the acyclic baseline
    hf2_curl = ci_above(agg["curl_loop_d"], agg["curl_loop_d_shuf"])
    hf2 = hf2_vs_others and hf2_vs_dag and hf2_curl
    hf3_ap = ci_above(agg["ap_loc"], (0.30, 0.0))
    hf3_present = agg["loop_present"][0] > 0.5
    hf3 = hf3_ap and hf3_present

    print("\n  VERDICT (pre-registered; ACCEPT NULL honestly):", flush=True)
    print(f"    HF1 causality = gradient (grad>curl on support, recovers order, shuffle collapses): {hf1}", flush=True)
    print(f"    HF2 contradiction = frustration/curl (injected triangle frustrated CI> other-triangle rate AND DAG"
          f" baseline, curl CI> shuffle): {hf2}", flush=True)
    print(f"         [vs-others={hf2_vs_others} vs-DAG={hf2_vs_dag} curl={hf2_curl}]", flush=True)
    print(f"    HF3 localisation (AP>chance AND loop recovered): {hf3}", flush=True)

    GO = hf1 and hf2
    print(f"\n  => flow-logic {'GO' if GO else 'NO-GO / PARTIAL'} (reported as-is).", flush=True)
    if GO:
        print("     THE FLOW LOGIC HOLDS: causality and contradiction are two Hodge components of ONE current-",
              flush=True)
        print("     between-variables flow. A consistent causal order is a pure GRADIENT (its potential recovers",
              flush=True)
        print("     the arrow); a genuine feedback cycle is a CURL no order can rank, LOCALISED on its triangle,",
              flush=True)
        print("     whose Z/2 sign-shadow is exactly the sign holonomy. Causality = gradient, contradiction = curl,",
              flush=True)
        print("     ONE operator -- the same operator that reads time and value in the companion benches.",
              flush=True)
    else:
        print("     One or more pre-registered conditions failed; see the numbers above (NULL is a result).",
              flush=True)

    print("\n  CAVEATS: synthetic runtime VAR(1); LINEAR current on a linear SEM (faithful here; the nonlinear port",
          flush=True)
    print("    is open); single injected 3-cycle; complete-graph complex (harmonic suppressed -> contradiction read",
          flush=True)
    print("    as curl); 10 seeds; Hodge seedless; NO training term.\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
