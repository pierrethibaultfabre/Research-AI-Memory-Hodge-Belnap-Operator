# =============================================================================
# File: worlds.py
#
# Description:
#   Synthetic reference-world family: one invariant causal mechanism seen
#   through per-environment frozen entangling maps, with a structured
#   adversarial residue.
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

"""REFERENCE WORLDS -- a *family* of synthetic worlds sharing one INVARIANT causal mechanism, each
seen through a DIFFERENT frozen nonlinear entangling map g_e ("glass").

DESIGN (why the family is adversarial by construction). A single fixed entangling map g leaves a
STRUCTURED RESIDUE that passes every PASSIVE gate (persistence, predictability, non-redundancy,
reconstruction info-gain): the residue d = tanh(real @ W_d.T) is a deterministic function of the
real factors, hence exactly as slow and as persistent as they are -- the adversary every passive
reading must survive. The generator exposes both regimes:
  * residue_mode="per_env"  -> each environment draws its OWN residue map W_d^e (separable).
  * residue_mode="shared"   -> ONE residue map shared by every environment (the adversarial
                              meta-confounder an invariance test CANNOT prune -- the trap that
                              guarantees the method CAN fail, so a pass is a measurement).

GENERATIVE PROCESS:
  * Shared INVARIANT mechanism: K_ctrl controllable latents (z' = rho z + B a + noise) and K_auto
    autonomous latents (z' = rho z + noise). B and rho are SHARED across environments.
  * Per-environment entanglement g_e: a frozen 2-layer tanh MLP R^(K_real+R) -> R^D. A diversity
    knob `g_spread in [0, 1]` interpolates each g_e between a common base g_0 and an independent
    draw.
  * Structured residue d = tanh(real @ W_d.T): reconstruction-helpful, predictable, carrying NO
    information beyond the reals.
  * Observation o_t^e = g_e([real, residue^e]). The learner sees only (o, a); real/residue are
    returned for EVALUATION ONLY (never fed in, so nothing leaks).

SAMPLING FLAVORS:
  * paired=True  -> the SAME realized (real, actions) trajectories pushed through every g_e
                    (multi-VIEW: one state, several views).
  * paired=False -> FRESH (real, actions) per environment from the SAME mechanism
                    (multi-ENVIRONMENT: realizations differ, the relationship is invariant).

METROLOGY. A world family is fully determined by (config + structural seed): the frozen weights are
drawn deterministically and trajectories RE-MATERIALIZE deterministically from a materialization
seed via `materialize`. To make the task HARDER raise `g_gain`, `R`, `proc_noise`, or LOWER
`g_spread` -- never weaken it.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import torch


# --------------------------------------------------------------------------- #
#  frozen entangling map g (one per environment)                              #
# --------------------------------------------------------------------------- #
@dataclass
class GParams:
    """The four frozen weight tensors of a 2-layer tanh MLP g: R^K -> R^hidden -> R^D."""
    W1: torch.Tensor
    b1: torch.Tensor
    W2: torch.Tensor
    b2: torch.Tensor

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(src @ self.W1.T + self.b1)
        return torch.tanh(h @ self.W2.T + self.b2)


def _make_g(K: int, hidden: int, D: int, g_gain: float, gen: torch.Generator) -> GParams:
    """Draw one frozen g with weights scaled by g_gain / sqrt(fan_in)."""
    W1 = g_gain * torch.randn(hidden, K, generator=gen) / (K ** 0.5)
    b1 = 0.1 * torch.randn(hidden, generator=gen)
    W2 = g_gain * torch.randn(D, hidden, generator=gen) / (hidden ** 0.5)
    b2 = 0.1 * torch.randn(D, generator=gen)
    return GParams(W1, b1, W2, b2)


def _blend_g(base: GParams, delta: GParams, spread: float) -> GParams:
    """Variance-preserving interpolation g_e = sqrt(1-s^2) base + s delta, componentwise.

    spread=0 -> g_e == base (every environment IDENTICAL). spread=1 -> g_e == an independent draw
    (broad support). `delta` is drawn at the same scale as base, so the interpolation keeps each
    weight's marginal variance ~constant across the support sweep (g-divergence, not g-magnitude,
    is the knob).
    """
    a = (1.0 - spread ** 2) ** 0.5
    return GParams(
        a * base.W1 + spread * delta.W1,
        a * base.b1 + spread * delta.b1,
        a * base.W2 + spread * delta.W2,
        a * base.b2 + spread * delta.b2,
    )


# --------------------------------------------------------------------------- #
#  the family                                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class FamilyConfig:
    """Everything needed to reproduce a world family except the materialization seed."""
    name: str
    n_env: int                       # E -- number of environments
    K_ctrl: int = 2                  # controllable real latents (action-driven)
    K_auto: int = 2                  # autonomous real latents (not action-driven)
    R: int = 2                       # structured-residue dimensions (the adversary)
    D: int = 32                      # observation dimension
    A: int = 3                       # action channels (>= K_ctrl)
    hidden: int = 32                 # g hidden width
    rho: float = 0.9                 # persistence of the real latents (SHARED -> invariant mechanism)
    proc_noise: float = 0.05         # process noise on the reals
    init_scale: float = 1.0          # initial real-latent scale
    b_gain: float = 1.0              # action -> controllable strength (SHARED -> invariant mechanism)
    d_gain: float = 1.5              # residue map scale
    g_gain: float = 2.0              # entangling strength (raise to make HARDER)
    g_spread: float = 1.0            # support knob in [0,1] (0 = identical g_e, 1 = independent g_e)
    residue_mode: str = "per_env"    # "per_env" (separable) | "shared" (adversarial meta-confounder)
    paired: bool = False             # True = same s through every g_e (multi-view); False = multi-env

    @property
    def K_real(self) -> int:
        return self.K_ctrl + self.K_auto

    @property
    def K(self) -> int:
        return self.K_real + self.R


class WorldFamily:
    """A family of E environments: one invariant mechanism (B, rho) seen through E different g_e."""

    def __init__(self, cfg: FamilyConfig, B: torch.Tensor,
                 W_d_list: List[torch.Tensor], g_list: List[GParams]):
        assert cfg.D > cfg.K, (cfg.D, cfg.K)
        assert cfg.K_ctrl <= cfg.A, (cfg.K_ctrl, cfg.A)
        assert cfg.residue_mode in ("per_env", "shared"), cfg.residue_mode
        assert len(W_d_list) == cfg.n_env and len(g_list) == cfg.n_env
        self.cfg = cfg
        self.B = B                      # (K_ctrl, A) SHARED action->controllable map (invariant mechanism)
        self.W_d_list = W_d_list        # per-env (per_env mode) or E copies of one map (shared mode)
        self.g_list = g_list            # per-env frozen entangling maps

    # ---- index helpers (eval only) --------------------------------------------------
    @property
    def ctrl_idx(self) -> List[int]:
        return list(range(0, self.cfg.K_ctrl))

    @property
    def auto_idx(self) -> List[int]:
        return list(range(self.cfg.K_ctrl, self.cfg.K_real))

    @property
    def real_idx(self) -> List[int]:
        return list(range(0, self.cfg.K_real))

    # ---- shared invariant rollout of the real latents -------------------------------
    def _rollout_real(self, n_traj: int, T: int, gen: torch.Generator
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        """One rollout of the INVARIANT mechanism -> (real, actions). Identical law in every env."""
        c = self.cfg
        Kc, Ka = c.K_ctrl, c.K_auto
        actions = 2.0 * torch.rand(n_traj, T, c.A, generator=gen) - 1.0
        real = torch.zeros(n_traj, T, c.K_real)
        cur_c = c.init_scale * torch.randn(n_traj, Kc, generator=gen)
        cur_a = c.init_scale * torch.randn(n_traj, Ka, generator=gen)
        for t in range(T):
            if t > 0:
                drive = actions[:, t - 1, :] @ self.B.T
                cur_c = (c.rho * cur_c + drive
                         + c.proc_noise * torch.randn(n_traj, Kc, generator=gen))
                cur_a = (c.rho * cur_a
                         + c.proc_noise * torch.randn(n_traj, Ka, generator=gen))
            real[:, t, :Kc] = cur_c
            real[:, t, Kc:] = cur_a
        return real, actions

    def _residue(self, real: torch.Tensor, env: int) -> torch.Tensor:
        """d = tanh(real @ W_d^e.T). In shared mode every env's W_d is the SAME tensor (the trap)."""
        return torch.tanh(real @ self.W_d_list[env].T)

    # ---- deterministic materialization ---------------------------------------------
    def materialize(self, n_traj: int, T: int, seed: int) -> Dict[str, torch.Tensor]:
        """Regenerate the whole family's trajectories deterministically from `seed`.

        Returns tensors stacked over environments (leading dim E):
          obs      (E, n_traj, T, D)        -- what the learner sees (reals + residue, entangled by g_e)
          actions  (E, n_traj, T, A)        -- motor babble / efference copy, known to the learner
          real     (E, n_traj, T, K_real)   -- ground-truth real latents [ctrl | auto], EVAL ONLY
          residue  (E, n_traj, T, R)        -- structured residue d^e, EVAL ONLY

        paired=True : ONE (real, actions) reused across all g_e (multi-VIEW of one state).
        paired=False: FRESH (real, actions) per env from the SAME mechanism (multi-ENVIRONMENT).
        """
        c = self.cfg
        obs, acts, reals, resis = [], [], [], []
        shared_real = shared_act = None
        if c.paired:
            base_gen = torch.Generator().manual_seed(seed)
            shared_real, shared_act = self._rollout_real(n_traj, T, base_gen)
        for e in range(c.n_env):
            if c.paired:
                real, action = shared_real, shared_act
            else:
                # a distinct sub-seed per env: same LAW, independent realizations
                env_gen = torch.Generator().manual_seed(seed * 131 + e + 1)
                real, action = self._rollout_real(n_traj, T, env_gen)
            residue = self._residue(real, e)                      # (n_traj, T, R)
            src = torch.cat([real, residue], dim=-1)              # (n_traj, T, K)
            o = self.g_list[e].forward(src)                       # (n_traj, T, D)
            obs.append(o); acts.append(action); reals.append(real); resis.append(residue)
        return {
            "obs": torch.stack(obs), "actions": torch.stack(acts),
            "real": torch.stack(reals), "residue": torch.stack(resis),
        }

    # ---- serialization (the frozen world IS its parameters + config) ----------------
    def state(self) -> Dict:
        return {
            "config": asdict(self.cfg),
            "B": self.B,
            "W_d_list": self.W_d_list,
            "g_list": [(g.W1, g.b1, g.W2, g.b2) for g in self.g_list],
        }

    @classmethod
    def from_state(cls, st: Dict) -> "WorldFamily":
        cfg = FamilyConfig(**st["config"])
        g_list = [GParams(*t) for t in st["g_list"]]
        return cls(cfg, st["B"], st["W_d_list"], g_list)


# --------------------------------------------------------------------------- #
#  builder                                                                     #
# --------------------------------------------------------------------------- #
def make_world_family(cfg: FamilyConfig, seed: int) -> WorldFamily:
    """Build a frozen world family from a config + a structural seed (the weights are drawn here).

    Determinism: every weight tensor is drawn from generators derived from `seed` with fixed offsets, so
    (cfg, seed) reproduces the family bit-for-bit. The materialization seed (passed later to
    `materialize`) is independent, so the SAME frozen world can be re-rolled with many trajectory seeds.
    """
    c = cfg
    g_struct = torch.Generator().manual_seed(seed)            # structural draws (B, base g, residue maps)

    # SHARED invariant mechanism: B (action -> controllable), near-identity with small cross-talk.
    B = c.b_gain * torch.eye(c.K_ctrl, c.A)
    B = B + 0.15 * c.b_gain * torch.randn(c.K_ctrl, c.A, generator=g_struct)

    # residue maps W_d. In per_env mode their cross-env diversity is blended by the SAME support
    # knob g_spread; shared mode OVERRIDES: one invariant residue regardless of support -- the
    # adversarial meta-confounder.
    def _draw_Wd() -> torch.Tensor:
        return c.d_gain * torch.randn(c.R, c.K_real, generator=g_struct) / (c.K_real ** 0.5)

    if c.residue_mode == "shared":
        W_d0 = _draw_Wd()
        W_d_list = [W_d0 for _ in range(c.n_env)]            # SAME tensor in every env -> invariant (trap)
    else:
        W_d_base = _draw_Wd()
        a_res = (1.0 - c.g_spread ** 2) ** 0.5
        W_d_list = [a_res * W_d_base + c.g_spread * _draw_Wd()  # blended by support, like g_e
                    for _ in range(c.n_env)]

    # entangling maps g_e: a common base blended with per-env deltas by g_spread (the support knob).
    base = _make_g(c.K, c.hidden, c.D, c.g_gain, g_struct)
    g_list = []
    for e in range(c.n_env):
        delta = _make_g(c.K, c.hidden, c.D, c.g_gain, g_struct)
        g_list.append(_blend_g(base, delta, c.g_spread))
    return WorldFamily(c, B, W_d_list, g_list)


def save_world_family(fam: WorldFamily, path: str) -> None:
    torch.save(fam.state(), path)


def load_world_family(path: str) -> WorldFamily:
    return WorldFamily.from_state(torch.load(path, weights_only=False))
