# =============================================================================
# File: hodge.py
#
# Description:
#   Combinatorial Hodge decomposition of edge flows on a graph (gradient,
#   curl, and harmonic split). The shared measurement operator read by
#   every bench in this supplement.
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

"""COMBINATORIAL HODGE DECOMPOSITION on a graph -- the single shared operator every bench in this
package reads.

An edge-flow y (antisymmetric: y_ij = -y_ji) on a graph with filled triangles splits ORTHOGONALLY
(Jiang-Lim-Yao-Ye 2011, "Statistical ranking and combinatorial Hodge theory"):

    y  =  grad(phi)            (+)  curl(psi)            (+)  harmonic
          |__ GRADIENT ____|        |__ CURL ______|         |__ HARMONIC __|
          a global potential        a LOCAL cyclic           a GLOBAL cyclic
          (a consistent ranking /   inconsistency on a       inconsistency around a
           causal order / value /    filled triangle           hole with no filling
           arrow-of-time potential)  (transitivity break)      (a frustrated big loop)

    grad = B0 phi           where B0 = node->edge coboundary ((B0 phi)_ij = phi_j - phi_i), L0 = B0^T B0 the graph
                            Laplacian; phi* = L0^+ B0^T y is the HodgeRank least-squares potential.
    curl = B1^T psi         where B1 = edge->triangle boundary ((B1 y)_ijk = y_ij + y_jk - y_ik); the curl lives in
                            row(B1) (flows explainable by triangle circulation).
    harmonic = y - grad - curl   is BOTH divergence-free AND curl-free = the homology H^1 (genuine holes).

When the flow takes values in {+-1}, the SIGN HOLONOMY (product of edge signs around a cycle; -1 =
frustrated) is the Z/2 shadow of the real-valued curl; with real coefficients we read BOTH the sign
(which way the loop is frustrated) and the MAGNITUDE (how much).

METROLOGY. Pure linear algebra, deterministic, SEEDLESS, NO training term (the geometry is READ,
never optimised toward). Small complexes (n <= ~16 nodes) -> CPU-instant. Everything is a
measurement against a floor the callers supply (shuffle / conservative-twin controls).
"""

from itertools import combinations
from typing import Dict, List, Tuple

import torch

EPS = 1e-9


# --------------------------------------------------------------------------- complex construction
def build_complex(n: int, edges: List[Tuple[int, int]]
                  ) -> Dict:
    """Build the 2-complex (nodes, oriented edges i<j, filled triangles = all 3-cliques) + boundary maps.

    Returns a dict with:
      edges     : list of (i,j) with i<j (canonical orientation)
      eindex    : {(i,j): row} lookup
      tris      : list of (i,j,k) with i<j<k, all three edges present (the filled 2-cells)
      B0        : (|E| x n) node->edge coboundary, (B0 phi)_e = phi_j - phi_i  (== grad)
      B1        : (|T| x |E|) edge->triangle boundary, (B1 y)_t = y_ij + y_jk - y_ik  (== curl)
    """
    edges = [(min(i, j), max(i, j)) for (i, j) in edges]
    edges = sorted(set(edges))
    eindex = {e: k for k, e in enumerate(edges)}
    E = len(edges)

    B0 = torch.zeros(E, n)
    for k, (i, j) in enumerate(edges):
        B0[k, i] = -1.0
        B0[k, j] = +1.0

    eset = set(edges)
    tris = []
    for (i, j, k) in combinations(range(n), 3):
        if (i, j) in eset and (j, k) in eset and (i, k) in eset:
            tris.append((i, j, k))
    B1 = torch.zeros(len(tris), E)
    for t, (i, j, k) in enumerate(tris):
        B1[t, eindex[(i, j)]] += 1.0
        B1[t, eindex[(j, k)]] += 1.0
        B1[t, eindex[(i, k)]] -= 1.0
    return {"edges": edges, "eindex": eindex, "tris": tris, "B0": B0, "B1": B1, "n": n}


def flow_vector(cx: Dict, w: Dict[Tuple[int, int], float]) -> torch.Tensor:
    """Pack an antisymmetric edge-flow dict {(i,j): value} into a vector over the complex's oriented edges.

    w may give either orientation of an edge; the value is stored on the canonical i<j edge with the sign flipped
    if the caller gave j->i. Missing edges are 0.
    """
    y = torch.zeros(len(cx["edges"]))
    for (i, j), val in w.items():
        a, b = (i, j) if i < j else (j, i)
        s = 1.0 if i < j else -1.0
        if (a, b) in cx["eindex"]:
            y[cx["eindex"][(a, b)]] += s * float(val)
    return y


# --------------------------------------------------------------------------- the decomposition
def hodge_decompose(cx: Dict, y: torch.Tensor):
    """Orthogonal Hodge split of an edge-flow y. Returns dict(phi, grad, curl, harm) as tensors.

    phi  : (n,) HodgeRank potential (mean-centred), the consistent global ranking that best fits y.
    grad : (|E|,) = B0 phi, the conservative/exact part (a pure potential difference on every edge).
    curl : (|E|,) the locally-cyclic part explainable by triangle circulation (row space of B1).
    harm : (|E|,) the leftover = div-free AND curl-free = genuine holes (frustrated global loops).
    """
    B0, B1 = cx["B0"], cx["B1"]
    L0 = B0.T @ B0
    phi = torch.linalg.pinv(L0) @ (B0.T @ y)
    phi = phi - phi.mean()
    grad = B0 @ phi
    if B1.shape[0] > 0:
        L1u = B1 @ B1.T
        psi = torch.linalg.pinv(L1u) @ (B1 @ y)
        curl = B1.T @ psi
    else:
        curl = torch.zeros_like(y)
    harm = y - grad - curl
    return {"phi": phi, "grad": grad, "curl": curl, "harm": harm}


def fractions(y: torch.Tensor, dec: Dict) -> Dict[str, float]:
    """Energy fractions of each Hodge component (they sum to ~1 by orthogonality). Scale-free diagnostics.

    grad_frac : how much of the flow is a consistent potential (ranking-explained).
    incons    : ||y - grad|| / ||y|| = the CYCLIC INCONSISTENCY (curl+harmonic) = the un-rankable part.
    curl_frac : local (triangle) inconsistency; harm_frac : global (hole) inconsistency.
    """
    ny2 = float((y * y).sum()) + EPS
    gf = float((dec["grad"] * dec["grad"]).sum()) / ny2
    cf = float((dec["curl"] * dec["curl"]).sum()) / ny2
    hf = float((dec["harm"] * dec["harm"]).sum()) / ny2
    return {"grad_frac": gf, "curl_frac": cf, "harm_frac": hf,
            "incons": (1.0 - gf) ** 0.5 if gf <= 1.0 else 0.0}


def curl_per_triangle(cx: Dict, y: torch.Tensor) -> torch.Tensor:
    """Raw curl (B1 y)_t on each filled triangle -- for LOCALISATION (which triangle carries the frustration):
    the triangle with the largest |curl| is where transitivity breaks."""
    return cx["B1"] @ y


# --------------------------------------------------------------------------- small utilities
def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman rank correlation |rho| between two node-potentials (rank agreement of an ordering)."""
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra = ra - ra.mean(); rb = rb - rb.mean()
    denom = (ra.norm() * rb.norm()) + EPS
    return float((ra @ rb) / denom)


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / ((a.norm() * b.norm()) + EPS))


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """AP of a ranking (scores high -> positive). labels in {0,1}. Used for curl LOCALISATION."""
    order = scores.argsort(descending=True)
    lab = labels[order]
    tp = 0.0
    cum = 0.0
    n_pos = float(labels.sum())
    if n_pos == 0:
        return 0.0
    for k in range(len(lab)):
        if lab[k] > 0:
            tp += 1.0
            cum += tp / (k + 1.0)
    return cum / n_pos
