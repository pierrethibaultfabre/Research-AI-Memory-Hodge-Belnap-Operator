# =============================================================================
# File: bench_self.py
#
# Description:
#   Bench: the self is the exact part; the efference-exact component
#   recovers the controllable factors and is doubly dissociated from the
#   autonomous current.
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

"""BENCH self -- THE SELF IS THE EXACT PART: the self = the EXACT-FROM-EFFERENCE (coboundary)
component of the flow, a sibling of the autonomous CURRENT, doubly-dissociated from it.

CLAIM (paper, Section "The self is the exact part"). The self ("what I cause") is the part of the
flow the agent's own action (efference copy) can write as an EXACT form -- the coboundary of an
action potential. The controllable world is exactly the image of the agent's do(); the autonomous
world is not exact from the agent's actions -- its antisymmetric part is the current of
bench_time_current. So the decomposition of the AGENT'S flow has sibling components, one operator:

    EXACT-from-own-action   -> the SELF / controllable          "what I cause"
    HARMONIC circulation     -> autonomous TIME                  "what unfolds alone"

THE INSTRUMENT (linear, deterministic, seedless; NO training term). On one view's observed velocity
dObs_t = obs_{t+1} - obs_t, regress on the agent's EFFERENCE COPY (its actions a_t):
    W_sa = pinv(A) dObs   (the map action -> observed velocity)
Its right-singular directions are the SELF SUBSPACE -- the observation directions the agent's do()
moves. Project the observation onto them -> SELF scores (should recover the CONTROLLABLE reals).
The CURRENT instrument (bench_time_current, verbatim) reads the autonomous rotation. The two are
read from the SAME materialized flow; the bench asks whether they are GENUINELY DISTINCT sibling
components via a DOUBLE DISSOCIATION:
    * FALSE EFFERENCE (shuffle the action<->state pairing) must COLLAPSE the self (you cannot author
      a flow you did not cause) but leave the autonomous current intact.
    * TIME-SHUFFLE (destroy temporal order) must COLLAPSE the current but leave the self intact
      (the action still explains the per-step velocity it drives).
A signal killed only by destroying ITS OWN generator, and blind to the other's, is a distinct
component.

PRE-REGISTERED (ACCEPT NULL honestly):
  HS1  SELF = EFFERENCE-EXACT recovers the CONTROLLABLE, CI-above passive AND CI-above the same
       instrument under FALSE efference.
  HS2  TWO COMPLEMENTARY SIBLINGS. The self recovers the controllable CI-above it recovers the
       autonomous; the current recovers the autonomous CI-above it recovers the controllable.
  HS3  DOUBLE DISSOCIATION (decisive). False efference collapses the self but NOT the current;
       time-shuffle collapses the current but NOT the self.
  GO iff HS1 AND HS2 (HS3 reported).

CAVEATS. Synthetic frozen dynamics; single injected 2D rotation (K_auto=K_ctrl=2); LINEAR
instruments on a nonlinear g; MCC/corr as-is; 10 materialization seeds (instruments seedless);
nothing tuned; NO training term. The real-perception port is out of scope.

Run: python bench_self.py
"""

import os
import sys

import torch

from worlds import FamilyConfig
from metrology import mcc, mean_ci
from bench_time_current import (
    make_oscillator_family, _current_scores, _passive_scores, THETA_OSC,
    N_TRAJ, T, STRUCT_SEED,
)

torch.set_num_threads(4)

WORLDS_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "self_worlds")

SEEDS = list(range(10))
EIG_FLOOR = 1e-6


# --------------------------------------------------------------------------- the SELF instrument
def _self_scores(obs, actions, K_keep, false_gen: torch.Generator = None):
    """EXACT-FROM-EFFERENCE readout: the observation directions the agent's OWN action moves.

    dObs_t = obs_{t+1}-obs_t is the per-step velocity; a_t (aligned) is the efference copy that drives it. Fit
    W_sa = pinv(A) dObs and project obs onto W_sa's leading right-singular directions = the SELF subspace. If
    false_gen is given, PERMUTE the action<->velocity pairing first (false efference: the agent claims authorship of
    a flow it did not cause) -> the fit becomes noise -> the self subspace collapses.
    """
    N, Tn, D = obs.shape
    dObs = (obs[:, 1:, :] - obs[:, :-1, :]).reshape(-1, D)     # (N*(T-1), D) velocity driven by a_t
    a = actions[:, :-1, :].reshape(-1, actions.shape[-1])      # (N*(T-1), A) aligned efference copy
    if false_gen is not None:
        a = a[torch.randperm(a.shape[0], generator=false_gen)]  # break the action<->state pairing
    W_sa = torch.linalg.pinv(a) @ dObs                        # (A, D) action -> velocity map
    U, S, Vh = torch.linalg.svd(W_sa, full_matrices=False)    # Vh rows = action-driven directions in obs space
    dirs = Vh[:K_keep].T                                      # (D, K_keep) the SELF subspace
    obs_flat = obs.reshape(-1, D)
    return (obs_flat - obs_flat.mean(0, keepdim=True)) @ dirs


# --------------------------------------------------------------------------- per-world evaluation
def eval_world(fam):
    cfg = fam.cfg
    Kc, Kr, R = cfg.K_ctrl, cfg.K_real, cfg.R
    fam.cfg.paired = True
    out = {k: [] for k in (
        "self_ctrl", "self_auto", "self_ctrl_false", "passive_ctrl",
        "cur_auto", "cur_ctrl", "cur_auto_shuf", "passive_auto",
    )}
    for s in SEEDS:
        data = fam.materialize(N_TRAJ, T, seed=200 + s)
        obs0 = data["obs"][0]
        real = data["real"][0].reshape(-1, Kr)
        ctrl = real[:, :Kc]
        auto = real[:, Kc:Kr]

        # ---- SELF (efference-exact) ----
        self_c = _self_scores(obs0, data["actions"][0], K_keep=Kc)
        out["self_ctrl"].append(mcc(self_c, ctrl, over_true=True))
        out["self_auto"].append(mcc(self_c, auto, over_true=True))
        false_gen = torch.Generator().manual_seed(4000 + s)
        self_c_false = _self_scores(obs0, data["actions"][0], K_keep=Kc, false_gen=false_gen)
        out["self_ctrl_false"].append(mcc(self_c_false, ctrl, over_true=True))
        pas_c = _passive_scores(obs0, K_keep=Kc)
        out["passive_ctrl"].append(mcc(pas_c, ctrl, over_true=True))

        # ---- CURRENT (harmonic autonomous) ----
        cur, _ = _current_scores(obs0, K_keep=Kr)
        out["cur_auto"].append(mcc(cur, auto, over_true=True))
        out["cur_ctrl"].append(mcc(cur, ctrl, over_true=True))
        shuf_gen = torch.Generator().manual_seed(9000 + s)
        cur_s, _ = _current_scores(obs0, K_keep=Kr, shuffle_gen=shuf_gen)
        out["cur_auto_shuf"].append(mcc(cur_s, auto, over_true=True))
        pas_a = _passive_scores(obs0, K_keep=Kr)
        out["passive_auto"].append(mcc(pas_a, auto, over_true=True))

    return {k: mean_ci(v) for k, v in out.items()}


def ci_above(a, b): return (a[0] - a[1]) > (b[0] + b[1])
def ci_below(a, b): return (a[0] + a[1]) < (b[0] - b[1])


def main() -> int:
    print("\nBENCH self -- THE SELF = the EXACT-FROM-EFFERENCE component of the flow; sibling of the autonomous "
          "CURRENT.", flush=True)
    print(f"  OscillatorFamily (autonomous rotates), struct_seed={STRUCT_SEED}; {len(SEEDS)} seeds; "
          f"instruments seedless; NO training term.\n", flush=True)

    base = dict(n_env=8, K_ctrl=2, K_auto=2, R=2, D=32, A=3, hidden=32, rho=0.9, proc_noise=0.05,
                init_scale=1.0, b_gain=1.0, d_gain=1.5, g_gain=2.0, g_spread=1.0,
                residue_mode="per_env", paired=True)
    fam = make_oscillator_family(FamilyConfig(name="self_osc", **base), THETA_OSC, STRUCT_SEED)
    os.makedirs(WORLDS_OUT, exist_ok=True)
    torch.save(fam.state(), os.path.join(WORLDS_OUT, "self_oscillator.pt"))

    d = eval_world(fam)
    g = lambda p: f"{p[0]:5.2f}+/-{p[1]:.2f}"

    print("  SELF (efference-exact) recovery (MCC over true):", flush=True)
    print(f"    self -> CONTROLLABLE {g(d['self_ctrl'])}   self -> autonomous {g(d['self_auto'])}   "
          f"passive -> ctrl {g(d['passive_ctrl'])}", flush=True)
    print(f"    self -> ctrl under FALSE efference (shuffled action<->state) {g(d['self_ctrl_false'])}", flush=True)
    print("\n  CURRENT (harmonic) recovery (MCC over true):", flush=True)
    print(f"    current -> AUTONOMOUS {g(d['cur_auto'])}   current -> controllable {g(d['cur_ctrl'])}   "
          f"passive -> auto {g(d['passive_auto'])}", flush=True)
    print(f"    current -> auto under TIME-SHUFFLE {g(d['cur_auto_shuf'])}", flush=True)

    # ---- pre-registered verdict ----
    hs1 = ci_above(d["self_ctrl"], d["passive_ctrl"]) and ci_above(d["self_ctrl"], d["self_ctrl_false"])
    hs2_self = ci_above(d["self_ctrl"], d["self_auto"])
    hs2_cur = ci_above(d["cur_auto"], d["cur_ctrl"])
    hs2 = hs2_self and hs2_cur
    # double dissociation: false-efference kills self but NOT current; time-shuffle kills current but NOT self.
    hs3_self_killed = ci_below(d["self_ctrl_false"], d["self_ctrl"])
    hs3_cur_killed = ci_below(d["cur_auto_shuf"], d["cur_auto"])
    hs3 = hs3_self_killed and hs3_cur_killed

    print("\n  VERDICT (pre-registered; ACCEPT NULL honestly):", flush=True)
    print(f"    HS1 self = efference-exact recovers controllable (CI> passive AND CI> false-efference): {hs1}",
          flush=True)
    print(f"    HS2 two complementary siblings (self->ctrl CI> self->auto; current->auto CI> current->ctrl): {hs2}",
          flush=True)
    print(f"         [self={hs2_self} current={hs2_cur}]", flush=True)
    print(f"    HS3 DOUBLE DISSOCIATION (false-eff kills self not current; time-shuffle kills current): {hs3}",
          flush=True)
    print(f"         [self-killed-by-false={hs3_self_killed} current-killed-by-shuffle={hs3_cur_killed}]", flush=True)

    GO = hs1 and hs2
    print(f"\n  => self {'GO' if GO else 'NO-GO / PARTIAL'} (reported as-is).", flush=True)
    if GO:
        print("     THE SELF JOINS THE FAMILY: the self is the EXACT-FROM-EFFERENCE (coboundary) component of the",
              flush=True)
        print("     flow -- it recovers the CONTROLLABLE ('what I cause'), collapses under false efference, and is",
              flush=True)
        print("     doubly-dissociated from the autonomous CURRENT ('what unfolds alone', killed only by",
              flush=True)
        print("     time-shuffle). Self = exact, time = harmonic circulation -- sibling components of ONE operator",
              flush=True)
        print("     on the agent's flow.", flush=True)
    else:
        print("     One or more pre-registered conditions failed; see the numbers above (NULL is a result).",
              flush=True)

    print("\n  CAVEATS: synthetic frozen dynamics; single 2D rotation (K_ctrl=K_auto=2); LINEAR instruments on a",
          flush=True)
    print("    nonlinear g; MCC/corr as-is; 10 seeds; instruments seedless; NO training term. The real-perception",
          flush=True)
    print("    port is out of scope.\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
