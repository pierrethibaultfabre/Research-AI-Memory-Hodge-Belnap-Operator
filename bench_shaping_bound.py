# =============================================================================
# File: bench_shaping_bound.py
#
# Description:
#   Bench: numerical verification of the discounted-shaping proposition:
#   an exact coboundary part at every discount plus a bounded symmetric
#   remainder.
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

"""BENCH shaping-bound -- numerical verification of the proposition "discounted shaping:
quasi-exactness made exact" (paper, Appendix "Formal statements").

CLAIM. Let F(s,s') = gamma*Phi(s') - Phi(s) be the discounted shaping field. Then F splits uniquely
into an antisymmetric part that is EXACTLY the coboundary of Phi_bar = ((1+gamma)/2) Phi (a pure
gradient at EVERY gamma -- this is why bench_value measures grad_frac = 1.000 at gamma = 0.99, not
merely ~1), and a SYMMETRIC remainder sigma(s,s') = -((1-gamma)/2)(Phi(s)+Phi(s')) with
||sigma||_inf <= (1-gamma) ||Phi||_inf. The proof is two lines of algebra; this bench checks both
facts numerically on the same runtime MDP family as bench_value, over a gamma grid.

PRE-REGISTERED (ACCEPT NULL honestly):
  SB1  EXACTNESS AT EVERY GAMMA: the Hodge grad_frac of the antisymmetrised shaping flow is
       >= 1 - 1e-9 for every (gamma, seed) -- exact up to double-precision linear algebra.
  SB2  THE BOUND HOLDS: max_edge |sym part| <= (1-gamma) * ||Phi||_inf + 1e-12 for every
       (gamma, seed); at gamma=1 the symmetric part is exactly 0.
  SB3  THE POTENTIAL IS RECOVERED: |corr(HodgeRank potential, Phi)| >= 1 - 1e-9.
  GO iff SB1 AND SB2 AND SB3.

SUBSTRATE. The bench_value graph family (random connected graphs, N=12, degree ~4), 10 seeds,
gamma in {0.5, 0.9, 0.99, 0.999, 1.0}. Pure linear algebra; no training term; instrument seedless.

Run: python bench_shaping_bound.py
"""

import sys

import torch

import bench_value as bv
from hodge import build_complex, hodge_decompose, fractions, pearson
from metrology import mean_ci

torch.set_default_dtype(torch.float64)   # exactness claim -> double-precision linear algebra

GAMMAS = [0.5, 0.9, 0.99, 0.999, 1.0]
SEEDS = list(range(10))
TOL_EXACT = 1e-9
TOL_BOUND = 1e-12


def eval_case(gamma: float, seed: int):
    gen = torch.Generator().manual_seed(1000 + seed)
    adj, edges, loop = bv.make_graph(bv.N_NODES, bv.DEG, gen)
    cx = build_complex(bv.N_NODES, edges)
    Phi = torch.randn(bv.N_NODES, generator=gen)
    Phi = Phi - Phi.mean()

    # antisymmetric part of F on canonical edges i<j: ((1+gamma)/2)(Phi_j - Phi_i)
    y_anti = torch.tensor([float(((gamma * Phi[j] - Phi[i]) - (gamma * Phi[i] - Phi[j])) / 2.0)
                           for (i, j) in cx["edges"]])
    dec = hodge_decompose(cx, y_anti)
    fr = fractions(y_anti, dec)

    # symmetric remainder sup-norm vs the (1-gamma)||Phi||_inf bound
    sym_max = max(abs(float((gamma * Phi[j] - Phi[i]) + (gamma * Phi[i] - Phi[j])) / 2.0)
                  for (i, j) in cx["edges"])
    bound = (1.0 - gamma) * float(Phi.abs().max())

    corr_pot = abs(pearson(dec["phi"], Phi))
    return {"grad_frac": fr["grad_frac"], "sym_max": sym_max, "bound": bound, "corr_pot": corr_pot}


def main() -> int:
    print("\nBENCH shaping-bound -- discounted shaping: quasi-exactness made EXACT "
          "(antisym part = pure gradient at every gamma;", flush=True)
    print("  symmetric remainder <= (1-gamma)||Phi||_inf). Numerical check of the paper's "
          "Proposition (Appendix, Formal statements).", flush=True)
    print(f"  bench_value graph family N={bv.N_NODES} deg~{bv.DEG}; {len(SEEDS)} seeds; "
          f"gammas {GAMMAS}; no training term.\n", flush=True)

    sb1 = sb2 = sb3 = True
    print(f"  {'gamma':>7s}{'grad_frac (min)':>18s}{'|corr(phi,Phi)| (min)':>24s}"
          f"{'max sym part':>15s}{'bound (1-g)||Phi||':>20s}{'bound holds':>13s}", flush=True)
    for gamma in GAMMAS:
        rows = [eval_case(gamma, s) for s in SEEDS]
        gf_min = min(r["grad_frac"] for r in rows)
        cp_min = min(r["corr_pot"] for r in rows)
        sym_worst = max(r["sym_max"] for r in rows)
        bound_mean, _ = mean_ci([r["bound"] for r in rows])
        holds = all(r["sym_max"] <= r["bound"] + TOL_BOUND for r in rows)
        sb1 &= gf_min >= 1.0 - TOL_EXACT
        sb2 &= holds
        sb3 &= cp_min >= 1.0 - TOL_EXACT
        print(f"  {gamma:7.3f}{gf_min:18.9f}{cp_min:24.9f}{sym_worst:15.6f}{bound_mean:20.6f}"
              f"{str(holds):>13s}", flush=True)

    print("\n  VERDICT (pre-registered; ACCEPT NULL honestly):", flush=True)
    print(f"    SB1 antisymmetrised shaping flow is EXACTLY a gradient at every gamma "
          f"(grad_frac >= 1-1e-9): {sb1}", flush=True)
    print(f"    SB2 symmetric remainder <= (1-gamma)||Phi||_inf on every (gamma, seed): {sb2}", flush=True)
    print(f"    SB3 HodgeRank potential recovers Phi exactly (|corr| >= 1-1e-9): {sb3}", flush=True)
    GO = sb1 and sb2 and sb3
    print(f"\n  => shaping-bound {'GO' if GO else 'NO-GO / PARTIAL'} (reported as-is).", flush=True)
    if GO:
        print("     The 'quasi-exact at gamma~1' wording is now a theorem checked in the data: what the",
              flush=True)
        print("     antisymmetric-flow operator reads is a pure gradient at EVERY discount, and the deviation",
              flush=True)
        print("     of the directed field from that exact 1-cochain is symmetric and O(1-gamma).", flush=True)
    print("", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
