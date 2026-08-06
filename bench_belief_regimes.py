# =============================================================================
# File: bench_belief_regimes.py
#
# Description:
#   Bench: Belnap's four values are the Hodge regimes of a belief base's
#   argument flow; AGM revision gains an executable well-foundedness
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

"""BENCH belief-regimes -- BELNAP'S FOUR VALUES ARE THE HODGE REGIMES of the argument flow of a
belief base, and AGM-style revision gains an executable well-foundedness precondition.

CLAIM (paper, Section "Belnap's four values are the Hodge regimes"). Two measured results, with no
tuned threshold anywhere:

  (A) The four Belnap values read as the Hodge regime of the argument/entrenchment flow:
      gradient -> DEFINITE (True/False), curl -> BOTH (money-pump), harmonic -> NONE (hole).
      Topological dispatch. Plus: entrenchment rho = HodgeRank potential = the consistent AGM
      ordering (recovered at Spearman +1.00 on a consistent base).

  (B) The AGM revision PRECONDITION: "retract the least entrenched" is WELL-FOUNDED iff the
      entrenchment flow is CURL-FREE. The curl SEPARATES a base that is *contested but resolvable*
      (curl 0) from an *irresolvable money-pump* (curl != 0) -- which CONTRADICTION COUNTING
      (is the told-both set non-empty?) cannot do. Measured over a suite of seeded bases (10 seeds):
      classification accuracy of 'ill-founded' by the curl vs by counting.

Pure geometry (no learning). Uses the same Hodge machinery (hodge.py) as every other bench.

Run: python bench_belief_regimes.py
"""

from __future__ import annotations
import sys

import numpy as np

from belief import BeliefBase


def _spearman(xs, ys):
    rx = np.argsort(np.argsort(xs)); ry = np.argsort(np.argsort(ys))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(xs) > 2 else float("nan")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print("\nBENCH belief-regimes -- Belnap <-> Hodge on a belief base\n" + "=" * 64, flush=True)

    # ---- (A) the three canonical regimes = the Belnap values -------------------------------
    print("\n(A) BELNAP 4 values = Hodge regime of the argument flow (no hand-tuned threshold)", flush=True)
    # DEFINITE (gradient): a consistent entrenchment chain A>B>C>D, triangulated (curl 0)
    b1 = BeliefBase()
    order = ["A", "B", "C", "D"]                       # A the most entrenched
    rank = {x: i for i, x in enumerate(order)}
    for i, a in enumerate(order):                      # fan-triangulation from A + consecutive edges
        for c in order[i + 1:]:
            b1.compare(a, c, margin=(rank[c] - rank[a]))   # pure potential -> gradient
    d1 = b1.belnap(); rho1 = b1.entrenchment()
    sp = _spearman([rank[x] for x in order], [-rho1[x] for x in order])   # -rho aligns with rank (0 = most entrenched)
    print(f"    CONSISTENT base    -> Belnap={d1['value']:<8} (grad {d1['grad']}, curl {d1['curl']}, harm {d1['harm']})"
          f" ; rho recovers the order at Spearman {sp:+.2f}", flush=True)

    # BOTH (curl): a money-pump A>B>C>A on a filled triangle
    b2 = BeliefBase()
    b2.compare("A", "B", 1.0); b2.compare("B", "C", 1.0); b2.compare("C", "A", 1.0)
    d2 = b2.belnap()
    print(f"    MONEY-PUMP base    -> Belnap={d2['value']:<8} (grad {d2['grad']}, curl {d2['curl']}, harm {d2['harm']})"
          f" ; contradictory cell(s) localised: {d2['cells']}", flush=True)

    # NONE (harmonic): a chordless 4-cycle (no triangle explains it = a hole)
    b3 = BeliefBase()
    for a, c in [("A", "B"), ("B", "C"), ("C", "D"), ("D", "A")]:
        b3.compare(a, c, 1.0)
    d3 = b3.belnap()
    print(f"    HOLE base (cycle)  -> Belnap={d3['value']:<8} (grad {d3['grad']}, curl {d3['curl']}, harm {d3['harm']})"
          f" ; a circulation no structure explains -> EXPLORE (gather evidence)", flush=True)
    okA = (d1["value"] == "definite" and d2["value"] == "both" and d3["value"] == "none" and sp >= 0.99)
    print(f"    -> the 4 values correctly read as Hodge regimes? {okA}", flush=True)

    # ---- (B) AGM precondition: the curl separates resolvable vs money-pump -----------------
    print("\n(B) AGM revision PRECONDITION: curl-free <=> 'retract the least entrenched' well-founded", flush=True)

    def make_base(rng, ill: bool, m=6):
        """Base with m beliefs, fan-triangulated; random entrenchment order. Contradictions K are attached
        to ~half the beliefs IN BOTH CLASSES (so that 'has-K' does not separate).
        ill=True: inject a money-pump (make one triangle cyclic) -> revision irresolvable."""
        bb = BeliefBase()
        ids = [chr(ord("A") + i) for i in range(m)]
        perm = list(rng.permutation(m)); rank = {ids[i]: perm[i] for i in range(m)}
        for i in range(m):                                # fan triangulation (0, i, i+1)
            for j in sorted({k for k in (0, i - 1) if 0 <= k < i}):   # deduplicated (compare ACCUMULATES)
                a, b = ids[j], ids[i]
                bb.compare(a, b, margin=(rank[b] - rank[a]))   # consistent (pure gradient -> curl EXACTLY 0)
        for x in ids:                                     # K on BOTH sides -> counting cannot discriminate
            if rng.random() < 0.5:
                bb.contradict(x, 1)
        if ill:                                           # inject ONE money-pump on the triangle (0,1,2)
            for (a, b) in [("A", "B"), ("B", "C"), ("C", "A")]:
                bb.cmp[(a, b)] = 1.0; bb.cmp.pop((b, a), None)
                i, j = bb._id[a], bb._id[b]
                bb._edges.add((min(i, j), max(i, j)))
        return bb

    curl_acc, k_acc = [], []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        bases = [(make_base(rng, ill=(i % 2 == 0)), (i % 2 == 0)) for i in range(8)]
        curl_ok = k_ok = 0
        for bb, is_ill in bases:
            pred_curl = not bb.agm_wellfounded()["wellfounded"]     # curl present -> ill-founded
            pred_k = len(bb.contested_by_counting()) > 0            # naive baseline: has contradictions
            curl_ok += int(pred_curl == is_ill); k_ok += int(pred_k == is_ill)
        curl_acc.append(curl_ok / len(bases)); k_acc.append(k_ok / len(bases))
    print(f"    'revision ill-founded' accuracy: CURL (Hodge) {np.mean(curl_acc):.2f} +/- "
          f"{1.96*np.std(curl_acc)/np.sqrt(10):.2f}  vs  CONTRADICTION-COUNTING {np.mean(k_acc):.2f} +/- "
          f"{1.96*np.std(k_acc)/np.sqrt(10):.2f}", flush=True)
    print("    -> the curl of the entrenchment flow separates a contested-but-RESOLVABLE base from a", flush=True)
    print("      money-pump; contradiction counting (K non-empty) cannot (K sits on both sides). This is the",
          flush=True)
    print("      executable precondition the axiomatic revision literature states as an assumption:", flush=True)
    print("      revise by minimal-entrenchment contraction iff curl-free, else escalate / handle set-based.",
          flush=True)

    # ---- (C) structural notes ---------------------------------------------------------------
    print("\n(C) structural notes", flush=True)
    print("    Non-suppression: the Both value = CURL ENERGY, conserved by the orthogonal decomposition and",
          flush=True)
    print("      LOCALISED (money_pump_edges), never silently erased -- a structural property, not a heuristic.",
          flush=True)
    print("    Reading: True/False = gradient, Both = curl, None = harmonic; entrenchment = HodgeRank",
          flush=True)
    print("      potential; revision is well-founded iff the entrenchment flow is conservative.\n", flush=True)

    okB = float(np.mean(curl_acc)) > float(np.mean(k_acc))
    print(f"  => belief-regimes {'GO' if (okA and okB) else 'NO-GO / PARTIAL'} (reported as-is): "
          f"dispatch={okA}, curl {np.mean(curl_acc):.2f} vs counting {np.mean(k_acc):.2f}.\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
