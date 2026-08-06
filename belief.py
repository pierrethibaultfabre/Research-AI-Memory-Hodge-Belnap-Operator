# =============================================================================
# File: belief.py
#
# Description:
#   Paraconsistent belief base with a Hodge diagnostic: Belnap values as
#   Hodge regimes, HodgeRank entrenchment, and the AGM well-foundedness
#   precondition.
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

"""BeliefBase -- a paraconsistent belief base with a Hodge diagnostic (self-contained).

Belnap's four-valued logic assigns a proposition one of {True, False, Both, None}: told-true,
told-false, told-both (a contradiction, to be RETAINED, not averaged away), and told-nothing.
Classical belief-revision theory (AGM) further needs an ENTRENCHMENT order (what to give up first)
and silently ASSUMES that "retract the least entrenched" is well-founded. This module supplies all
three objects geometrically, without thresholds, from the Hodge decomposition of the base's
ARGUMENT/ENTRENCHMENT FLOW (pairwise support/entrenchment comparisons as an edge flow):

  * BELNAP 4-value as Hodge regime, no cut:
        gradient   -> DEFINITE (True/False): a consistent entrenchment potential exists.
        curl       -> BOTH      : a money-pump on a filled triangle = a local contradiction -> REVISE.
        harmonic   -> NONE      : a circulation no structure explains = a hole -> EXPLORE.
  * ENTRENCHMENT rho = the HodgeRank potential of the comparison flow = the consistent AGM ordering.
  * AGM revision precondition: "retract the least entrenched" is WELL-FOUNDED iff the entrenchment
    flow is CURL-FREE (a consistent order exists). A curl (cyclic entrenchment) makes "least
    entrenched" undefined -> the base must be escalated / handled set-based. `money_pump_edges`
    localises the pump.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch

import hodge


class BeliefBase:
    """A belief base: assertions, confidences, an active-contradiction count K per belief, and
    pairwise entrenchment comparisons (the flow the Hodge operator reads)."""

    def __init__(self):
        self.phi: Dict[str, str] = {}              # belief id -> assertion
        self.c: Dict[str, float] = {}              # confidence (instantaneous)
        self.K: Dict[str, int] = {}                # #active contradictions attached to a belief
        self.cmp: Dict[Tuple[str, str], float] = {}   # cmp[(a,b)]>0 == "a MORE entrenched than b"
        self._id: Dict[str, int] = {}              # belief id -> node index
        self._key: Dict[int, str] = {}              # node index -> belief id
        self._edges = set()                         # undirected support edges (for the complex)

    # -- construction ------------------------------------------------------------------
    def add(self, bid: str, phi: str = "", c: float = 0.5) -> None:
        self.phi[bid] = phi; self.c.setdefault(bid, c); self.K.setdefault(bid, 0)
        if bid not in self._id:
            i = len(self._id)
            self._id[bid] = i; self._key[i] = bid

    def contradict(self, bid: str, n: int = 1) -> None:
        """Attach n active contradictions (the K set) to a belief -- 'contested' in the naive sense."""
        self.add(bid); self.K[bid] = self.K.get(bid, 0) + int(n)

    def compare(self, a: str, b: str, margin: float) -> None:
        """A typed-evidence entrenchment comparison: `a` is more entrenched/supported than `b` by `margin` (>0).
        Records a support edge (for the complex) and the signed comparison (for the flow). Antisymmetric."""
        self.add(a); self.add(b)
        i, j = self._id[a], self._id[b]
        self._edges.add((min(i, j), max(i, j)))
        self.cmp[(a, b)] = self.cmp.get((a, b), 0.0) + float(margin)

    # -- the flow to decompose ---------------------------------------------------------
    def _complex(self):
        if not self._edges:
            return None
        return hodge.build_complex(len(self._id), sorted(self._edges))

    def _flow(self):
        cx = self._complex()
        if cx is None:
            return None, None
        w = {(self._id[a], self._id[b]): m for (a, b), m in self.cmp.items()
             if a in self._id and b in self._id}
        return cx, hodge.flow_vector(cx, w)

    # -- rho : entrenchment = HodgeRank potential --------------------------------------
    def entrenchment(self) -> Dict[str, float]:
        cx, y = self._flow()
        if cx is None:
            return {}
        phi = hodge.hodge_decompose(cx, y)["phi"]
        # y(a->b)=+margin fits grad = phi[b]-phi[a] -> the MORE-entrenched a gets the LOWER phi; negate so
        # higher rho = more entrenched = kept last (the AGM ordering).
        return {self._key[i]: -float(phi[i]) for i in range(cx["n"])}

    # -- Belnap 4-value as Hodge regime, threshold-free --------------------------------
    def belnap(self, curl_thresh: float = 0.10, harm_thresh: float = 0.10) -> Dict:
        """Decompose the argument flow and dispatch. Returns:
          value  : "definite" | "both" | "none"    (Belnap regime; harmonic hole takes priority)
          action : "OK" | "REVISE" | "EXPLORE"
          cells  : filled triangles carrying curl (the localised local contradictions)
          + the raw fractions.
        The thresholds are RELATIVE dominance cuts on the orthogonal energy split (which triangle
        carries the curl / is the harmonic present), not tuned decision boundaries: on the seeded
        regimes the fractions are 0-vs-1 separated.
        """
        cx, y = self._flow()
        if cx is None or float(y.norm()) < hodge.EPS:
            return {"value": "definite", "action": "OK", "grad": 1.0, "curl": 0.0, "harm": 0.0, "cells": []}
        dec = hodge.hodge_decompose(cx, y)
        fr = hodge.fractions(y, dec)
        ct = hodge.curl_per_triangle(cx, y).abs()
        revise = []
        if len(ct) > 0:
            m = float(ct.max())
            for t, c in enumerate(ct):
                if float(c) > curl_thresh * max(m, 1e-9) and float(c) > 1e-6:
                    i, j, k = cx["tris"][t]
                    revise.append((self._key[i], self._key[j], self._key[k]))
        explore = fr["harm_frac"] > harm_thresh
        action = "EXPLORE" if explore else ("REVISE" if revise else "OK")
        value = "both" if action == "REVISE" else ("none" if action == "EXPLORE" else "definite")
        return {"value": value, "action": action, "grad": round(fr["grad_frac"], 3),
                "curl": round(fr["curl_frac"], 3), "harm": round(fr["harm_frac"], 3),
                "cells": revise}

    # -- AGM revision precondition: curl-free entrenchment => well-founded --------------
    def agm_wellfounded(self) -> Dict:
        """Is 'retract the least entrenched' well-defined? YES iff the entrenchment flow is a consistent
        potential (curl~0, harm~0). A structurally non-zero curl = a money-pump = ill-founded;
        money_pump_edges localise it. Threshold-free: the PRESENCE of curl (curl_frac > numerical zero)
        is a topological fact, not a tuned cut."""
        cx, y = self._flow()
        if cx is None or float(y.norm()) < hodge.EPS:
            return {"wellfounded": True, "curl_frac": 0.0, "harm_frac": 0.0, "incons": 0.0,
                    "money_pump_edges": []}
        dec = hodge.hodge_decompose(cx, y)
        fr = hodge.fractions(y, dec)
        resid = (y - dec["grad"]).abs()
        order = resid.argsort(descending=True)[:5]
        worst = [(self._key[cx["edges"][int(k)][0]], self._key[cx["edges"][int(k)][1]], float(resid[int(k)]))
                 for k in order if float(resid[int(k)]) > 1e-6]
        wellfounded = (fr["curl_frac"] <= 1e-6) and (fr["harm_frac"] <= 1e-6)   # a pure gradient: EXACTLY zero
        return {"wellfounded": wellfounded, "curl_frac": round(fr["curl_frac"], 4),
                "harm_frac": round(fr["harm_frac"], 4), "incons": round(fr["incons"], 4),
                "money_pump_edges": worst}

    # -- the naive baseline -------------------------------------------------------------
    def contested_by_counting(self) -> List[str]:
        """The naive statistic 'a base needs forced arbitration iff some belief carries active
        contradictions (K != empty)'. It cannot tell a RESOLVABLE contested base (curl-free) from an
        irresolvable money-pump -- exactly what the curl separates."""
        return [b for b, k in self.K.items() if k > 0]
