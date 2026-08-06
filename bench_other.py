# =============================================================================
# File: bench_other.py
#
# Description:
#   Bench: detecting another agent; a component exact from another
#   agent's actions separates self, other, and autonomous world.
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

"""BENCH other -- DETECTING ANOTHER AGENT: the piece the self/autonomous binary was missing.

CLAIM (paper, Section "Detecting another agent"). bench_self places the SELF as the
EXACT-FROM-MY-EFFERENCE component of the flow ("what I cause"). But a flow can have the FORM of the
controllable -- low-dimensional, action-driven, purposeful -- WITHOUT being caused by MY efference.
That is, structurally, the signature of ANOTHER AGENT: exact-from-SOMEONE's action, just not mine.
So the efference decomposition of the agent's flow has a further component:

    EXACT-from-MY-action        -> the SELF / my controllable          "what I cause"
    EXACT-from-ANOTHER's-action -> the OTHER / their controllable      "what THEY cause"
    HARMONIC circulation         -> autonomous TIME                     "what unfolds alone"

This is a geometric formulation of the minimal theory-of-mind decomposition self / other / world.

THE SUBSTRATE (a runtime three-source world; frozen glass reused from worlds.py). Real latents split
THREE ways:
  * ctrl_self  (Kcs) driven by MY actions a_self   (efference I OBSERVE)
  * ctrl_other (Kco) driven by ANOTHER agent's a_other (efference I do NOT observe; a_other is
                      AUTOCORRELATED / purposeful, not white -- a coherent other agent, not noise)
  * auto       (Ka)  autonomous ROTATING (a current)
Observation o = g([ctrl_self, ctrl_other, auto, residue]). The learner sees o and a_self only;
a_other, and all real factors, are eval-only ground truth.

THE INSTRUMENTS (linear, deterministic, seedless; NO training). self_scores(o, a) = project o onto
the directions the efference a moves the velocity (bench_self). Applied with a_self it reads the
SELF; applied with a_other it is the THEORY-OF-MIND ORACLE (given the other's efference, does an
exact-from-THEIR-action readout recover THEIR controllable?). The current reads the autonomous.

PRE-REGISTERED (ACCEPT NULL honestly):
  HO1  THE SELF IS MINE, NOT THEIRS. My efference instrument recovers ctrl_SELF CI-above ctrl_OTHER.
  HO2  THE OTHER IS EXACT-FROM-ANOTHER'S-EFFERENCE. Hypothesising the other's efference a_other
       recovers ctrl_OTHER CI-above passive AND CI-above MY efference applied to ctrl_OTHER.
       (A theory-of-mind ORACLE: it proves the component EXISTS and is well-defined; discovering
       a_other unsupervised from the residual is the named open problem.)
  HO3  THE OTHER != AUTONOMOUS (agent vs world). The current prefers the autonomous factor over the
       other's -- 'another agent' is geometrically distinct from 'the weather'.
  GO iff HO1 AND HO2 (HO3 reported).

CAVEATS. Synthetic runtime world; frozen g; single 2D rotation for auto; LINEAR instruments on a
nonlinear g; MCC/corr as-is; 10 seeds (instruments seedless); NO training. HO2 is an ORACLE (the
other's efference is GIVEN for the readout) -- unsupervised other-policy discovery is open.

Run: python bench_other.py
"""

import os
import sys

import torch

from worlds import GParams, _make_g, _blend_g
from metrology import mcc, mean_ci
from bench_time_current import _current_scores, _passive_scores
from bench_self import _self_scores

torch.set_num_threads(4)

WORLDS_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "other_worlds")

N_TRAJ, T = 120, 40
KCS, KCO, KA, R = 2, 2, 2, 2         # ctrl_self, ctrl_other, auto, residue
D, HID = 32, 32
A_SELF, A_OTHER = 3, 3
RHO, PROC = 0.9, 0.05
THETA = 0.4                          # autonomous rotation (a current)
OTHER_AR = 0.8                       # autocorrelation of the OTHER agent's actions (purposeful, not white)
STRUCT_SEED = 0
SEEDS = list(range(10))


# --------------------------------------------------------------------------- substrate
def _rot(K, theta):
    Rm = torch.eye(K)
    c, s = torch.cos(torch.tensor(theta)), torch.sin(torch.tensor(theta))
    for i in range(0, K - 1, 2):
        Rm[i, i] = c; Rm[i, i + 1] = -s; Rm[i + 1, i] = s; Rm[i + 1, i + 1] = c
    return Rm


def _build_world(seed):
    g = torch.Generator().manual_seed(seed)
    Kreal = KCS + KCO + KA
    K = Kreal + R
    B_self = torch.eye(KCS, A_SELF) + 0.15 * torch.randn(KCS, A_SELF, generator=g)
    B_other = torch.eye(KCO, A_OTHER) + 0.15 * torch.randn(KCO, A_OTHER, generator=g)
    W_d = 1.5 * torch.randn(R, Kreal, generator=g) / (Kreal ** 0.5)
    base = _make_g(K, HID, D, 2.0, g)
    gg = _blend_g(base, _make_g(K, HID, D, 2.0, g), 1.0)
    return dict(B_self=B_self, B_other=B_other, W_d=W_d, g=gg, Rot=_rot(KA, THETA))


def _materialize(world, seed):
    """Roll out the three-source world. Returns obs, a_self, a_other, ctrl_self, ctrl_other, auto (eval GT)."""
    g = torch.Generator().manual_seed(10_000 + seed)
    a_self = 2.0 * torch.rand(N_TRAJ, T, A_SELF, generator=g) - 1.0
    # the OTHER agent's actions: AUTOCORRELATED (purposeful, coherent) -- a real agent, not white noise
    a_other = torch.zeros(N_TRAJ, T, A_OTHER)
    prev = 2.0 * torch.rand(N_TRAJ, A_OTHER, generator=g) - 1.0
    for t in range(T):
        prev = OTHER_AR * prev + (1 - OTHER_AR) * (2.0 * torch.rand(N_TRAJ, A_OTHER, generator=g) - 1.0)
        a_other[:, t, :] = prev
    cs = 1.0 * torch.randn(N_TRAJ, KCS, generator=g)
    co = 1.0 * torch.randn(N_TRAJ, KCO, generator=g)
    au = 1.0 * torch.randn(N_TRAJ, KA, generator=g)
    C_S, C_O, AU = [], [], []
    for t in range(T):
        if t > 0:
            cs = RHO * cs + a_self[:, t - 1, :] @ world["B_self"].T + PROC * torch.randn(N_TRAJ, KCS, generator=g)
            co = RHO * co + a_other[:, t - 1, :] @ world["B_other"].T + PROC * torch.randn(N_TRAJ, KCO, generator=g)
            au = RHO * (au @ world["Rot"].T) + PROC * torch.randn(N_TRAJ, KA, generator=g)
        C_S.append(cs.clone()); C_O.append(co.clone()); AU.append(au.clone())
    ctrl_self = torch.stack(C_S, 1); ctrl_other = torch.stack(C_O, 1); auto = torch.stack(AU, 1)
    real = torch.cat([ctrl_self, ctrl_other, auto], -1)
    resid = torch.tanh(real @ world["W_d"].T)
    obs = world["g"].forward(torch.cat([real, resid], -1))
    return obs, a_self, a_other, ctrl_self, ctrl_other, auto


def ci_above(a, b): return (a[0] - a[1]) > (b[0] + b[1])
def ci_below(a, b): return (a[0] + a[1]) < (b[0] - b[1])


def main() -> int:
    print("\nBENCH other -- DETECTING ANOTHER AGENT: self = exact-from-MY-efference, other = exact-from-ANOTHER's",
          flush=True)
    print("  efference, autonomous = harmonic current. The self/other/world axis, geometrically. NO training.\n",
          flush=True)

    world = _build_world(STRUCT_SEED)
    os.makedirs(WORLDS_OUT, exist_ok=True)
    torch.save({k: (v if isinstance(v, torch.Tensor) else None) for k, v in world.items()},
               os.path.join(WORLDS_OUT, "three_source.pt"))

    out = {k: [] for k in (
        "self_self", "self_other", "self_auto",
        "other_other", "myeff_other", "passive_other",
        "cur_auto", "cur_other",
    )}
    for s in SEEDS:
        obs, a_self, a_other, cs, co, au = _materialize(world, s)
        cs = cs.reshape(-1, KCS); co = co.reshape(-1, KCO); au = au.reshape(-1, KA)

        # ---- SELF instrument (my efference) ----
        self_c = _self_scores(obs, a_self, K_keep=KCS)
        out["self_self"].append(mcc(self_c, cs, over_true=True))
        out["self_other"].append(mcc(self_c, co, over_true=True))
        out["self_auto"].append(mcc(self_c, au, over_true=True))

        # ---- OTHER: theory-of-mind ORACLE (hypothesise the OTHER's efference) ----
        other_c = _self_scores(obs, a_other, K_keep=KCO)
        out["other_other"].append(mcc(other_c, co, over_true=True))
        out["myeff_other"].append(mcc(self_c, co, over_true=True))            # my efference on THEIR factor
        pas_o = _passive_scores(obs, K_keep=KCO)
        out["passive_other"].append(mcc(pas_o, co, over_true=True))

        # ---- CURRENT: the autonomous, harmonic ----
        cur, _ = _current_scores(obs, K_keep=KCS + KCO + KA)
        out["cur_auto"].append(mcc(cur, au, over_true=True))
        out["cur_other"].append(mcc(cur, co, over_true=True))

    d = {k: mean_ci(v) for k, v in out.items()}
    g = lambda p: f"{p[0]:5.2f}+/-{p[1]:.2f}"

    print("  SELF instrument (my efference) recovery:", flush=True)
    print(f"    self -> ctrl_SELF {g(d['self_self'])}   self -> ctrl_OTHER {g(d['self_other'])}   "
          f"self -> auto {g(d['self_auto'])}", flush=True)
    print("\n  OTHER (theory-of-mind ORACLE: hypothesise the OTHER's efference):", flush=True)
    print(f"    other-efference -> ctrl_OTHER {g(d['other_other'])}   MY-efference -> ctrl_OTHER {g(d['myeff_other'])}"
          f"   passive -> ctrl_OTHER {g(d['passive_other'])}", flush=True)
    print("\n  CURRENT (harmonic) -- the autonomous vs the other:", flush=True)
    print(f"    current -> AUTO {g(d['cur_auto'])}   current -> ctrl_OTHER {g(d['cur_other'])}", flush=True)

    # ---- pre-registered verdict ----
    ho1 = ci_above(d["self_self"], d["self_other"])
    ho2 = ci_above(d["other_other"], d["passive_other"]) and ci_above(d["other_other"], d["myeff_other"])
    ho3 = ci_above(d["cur_auto"], d["cur_other"])

    print("\n  VERDICT (pre-registered; ACCEPT NULL honestly):", flush=True)
    print(f"    HO1 the self is MINE not theirs (self->self CI> self->other): {ho1}", flush=True)
    print(f"    HO2 other = exact-from-ANOTHER's-efference (other-eff->other CI> passive AND CI> my-eff): {ho2}",
          flush=True)
    print(f"    HO3 other != autonomous (current->auto CI> current->other): {ho3}", flush=True)

    GO = ho1 and ho2
    print(f"\n  => other {'GO' if GO else 'NO-GO / PARTIAL'} (reported as-is).", flush=True)
    if GO:
        print("     THE OTHER JOINS THE FAMILY: the flow of the agent separates into SELF (exact-from-MY-efference),",
              flush=True)
        print("     OTHER (exact-from-ANOTHER's-efference), and the autonomous HARMONIC current -- the",
              flush=True)
        print("     self/other/world axis, geometrically. My instrument reads only what *I* cause; hypothesising",
              flush=True)
        print("     the other's efference recovers what *they* cause; and both are distinct from the harmonic",
              flush=True)
        print("     autonomous -- a first geometric theory-of-mind (oracle-bounded).", flush=True)
        if not ho3:
            print("     (HO3 bound: the other's factor was not cleanly current-free this run -- see numbers.)",
                  flush=True)
    else:
        print("     One or more pre-registered conditions failed; see the numbers above (NULL is a result).",
              flush=True)

    print("\n  CAVEATS: synthetic runtime world; frozen g; single 2D auto-rotation; LINEAR instruments; 10 seeds;",
          flush=True)
    print("    NO training. HO2 is an ORACLE (the other's efference is GIVEN for the readout) -- unsupervised",
          flush=True)
    print("    discovery of a_other from the residual is the NAMED open problem.\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
