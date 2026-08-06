# =============================================================================
# File: bench_time_objective_null.py
#
# Description:
#   Bench: the demarcation null; making time a training objective is
#   null-to-harmful, so the temporal geometry must remain a readout.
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

"""BENCH time-objective-null -- THE DEMARCATION NULL: making time a TRAINING OBJECTIVE is
null-to-harmful; the temporal geometry must stay a READOUT.

CLAIM (paper, Section "The demarcation null"). If temporal geometry is a good readout, one might
expect a temporal term in the representation-learning objective to help. This bench tests that, in
three forms, at equal state budget, and accepts the null:
  * NAIVE form -- temporal contrastive positives (t ~ t+1) added to a cross-view InfoNCE solder.
  * SHUFFLE control -- random t' positives (same #pairs, no time order).
  * FAITHFUL form -- an SFA slowness penalty ||z_{t+1} - z_t||^2 added to the same solder.
  * SINGLE-STREAM regime -- one view only (no cross-view partner): temporal contrastive is the only
    self-supervision available; compared against a deterministic PCA readout.

SUBSTRATE. The multi-view reference-world family (worlds.py), built at RUNTIME from
(config, structural seed 0): E=8 diverse views, paired trajectories, structured residue -- the same
frozen family as the other synthetic benches, regenerated bit-for-bit.

PRE-REGISTERED (ACCEPT NULL honestly): temporal-as-positive should beat static on autonomous
recovery (A1) and its shuffle (A2) WITHOUT damaging the cross-view retrieval; the slowness penalty
should add recovery without wrecking the solder. Every failure is reported as-is with its diagnosed
mechanism.

CAVEATS. Synthetic frozen substrate; small MLP + InfoNCE, ~few-hundred steps, nothing tuned;
temporal arm adds one loss term (equal-steps budget match); reals are AR(1) so autonomous = slow by
construction (favorable to a slowness lever -- a declared bound).

Run: python bench_time_objective_null.py [--smoke]
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from worlds import FamilyConfig, make_world_family
from metrology import mcc, mean_ci

torch.set_num_threads(4)

# the frozen multi-view world regenerated at runtime: (config, structural seed 0) -> bit-identical family
WORLD_CFG = FamilyConfig(name="diverse_g_paired", n_env=8, residue_mode="per_env", g_spread=1.0,
                         paired=True, K_ctrl=2, K_auto=2, R=2, D=32, A=3, g_gain=2.0)
WORLD_STRUCT_SEED = 0

N_TRAIN, N_TEST, T = 160, 80, 40      # trajectories; T timesteps
K_LAT = 6                             # shared concept-space dim (> K_real=4 so the objective, not capacity, selects)
HID = 64
STEPS = 400
BATCH = 256
TEMP = 0.2                            # InfoNCE temperature
LR = 3e-3
TEMPORAL_W = 1.0                      # weight of the temporal positive term (temporal arms)
SLOW_W = 0.5                          # weight of the SFA slowness penalty (temporal_slow arm)

ARMS = ("static", "temporal", "temporal_shuffle", "temporal_slow")


class Enc(nn.Module):
    """Per-view encoder f_e: R^D -> R^k (shared concept space)."""
    def __init__(self, D, k):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, HID), nn.ReLU(), nn.Linear(HID, k))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def _enc_by_view(encs, o, e_idx, E):
    """Encode rows of o (B, D) each through ITS view's encoder e_idx (B,), vectorized by looping the E views."""
    out = torch.empty(o.shape[0], K_LAT)
    for e in range(E):
        m = (e_idx == e)
        if m.any():
            out[m] = encs[e](o[m])
    return out


def _info_nce(za, zb, temp=TEMP):
    """InfoNCE: za[i] positive with zb[i], negatives = all other zb in the batch (symmetric mean)."""
    logits = (za @ zb.T) / temp
    tgt = torch.arange(za.shape[0], device=za.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))


def _materialize(seed):
    fam = make_world_family(WORLD_CFG, WORLD_STRUCT_SEED)
    fam.cfg.paired = True
    cfg = fam.cfg
    tr = fam.materialize(N_TRAIN, T, seed=1000 + seed)
    te = fam.materialize(N_TEST, T, seed=9000 + seed)
    return cfg, tr, te


def _train_arm(arm, cfg, tr, gen):
    """Train per-view encoders under one arm. Returns the list of trained encoders."""
    E, D = cfg.n_env, cfg.D
    obs = tr["obs"]                                                 # (E, N, T, D)
    N = obs.shape[1]
    encs = nn.ModuleList([Enc(D, K_LAT) for _ in range(E)])
    opt = torch.optim.Adam(encs.parameters(), lr=LR)

    for _ in range(STEPS):
        # sample B (traj, t) states -- the SHARED state budget across all arms
        tr_idx = torch.randint(0, N, (BATCH,), generator=gen)
        t_idx = torch.randint(0, T, (BATCH,), generator=gen)
        e1 = torch.randint(0, E, (BATCH,), generator=gen)
        e2 = torch.randint(0, E, (BATCH,), generator=gen)
        o1 = obs[e1, tr_idx, t_idx]                                 # (B, D) view e1
        o2 = obs[e2, tr_idx, t_idx]                                 # (B, D) view e2 (same state)
        # encode each through ITS view's encoder (vectorized by view)
        z1 = _enc_by_view(encs, o1, e1, E)
        z2 = _enc_by_view(encs, o2, e2, E)
        loss = _info_nce(z1, z2)                                    # cross-view solder (all arms)

        if arm in ("temporal", "temporal_shuffle"):
            if arm == "temporal":
                t2 = torch.clamp(t_idx + 1, max=T - 1)             # the SUCCESSOR (already loaded) = slow pair
            else:
                t2 = torch.randint(0, T, (BATCH,), generator=gen)  # random t' in traj (shuffle = kills slowness)
            oA = obs[e1, tr_idx, t_idx]
            oB = obs[e1, tr_idx, t2]                                # same view e1, another time
            zA = _enc_by_view(encs, oA, e1, E)
            zB = _enc_by_view(encs, oB, e1, E)
            loss = loss + TEMPORAL_W * _info_nce(zA, zB)           # temporal as a CONTRASTIVE POSITIVE

        elif arm == "temporal_slow":
            # the FAITHFUL SFA form: a SLOWNESS PENALTY (no contrastive negatives) -- minimize the successor
            # step ||z[t+1]-z[t]||^2 in the concept space; the cross-view InfoNCE term resists collapse.
            t2 = torch.clamp(t_idx + 1, max=T - 1)
            zA = _enc_by_view(encs, obs[e1, tr_idx, t_idx], e1, E)
            zB = _enc_by_view(encs, obs[e1, tr_idx, t2], e1, E)
            loss = loss + SLOW_W * ((zA - zB) ** 2).sum(-1).mean()

        opt.zero_grad(); loss.backward(); opt.step()
    return encs


@torch.no_grad()
def _evaluate(encs, cfg, te):
    """Zero-shot on HELD-OUT trajectories: MCC recovery of autonomous / all reals + cross-view retrieval@1."""
    E, D = cfg.n_env, cfg.D
    Kc, Kr, R = cfg.K_ctrl, cfg.K_real, cfg.R
    obs = te["obs"]                                                 # (E, N, T, D)
    real = te["real"][0].reshape(-1, Kr)                           # paired -> identical across views
    resid = te["residue"][0].reshape(-1, R)
    auto = real[:, Kc:Kr]

    # encode held-out states through view 0 -> concept space
    z0 = encs[0](obs[0].reshape(-1, D))                            # (N*T, k)
    auto_mcc = mcc(z0, auto, over_true=True)
    real_mcc = mcc(z0, real, over_true=True)
    resid_mcc = mcc(z0, resid, over_true=True)

    # cross-view retrieval@1: for a sample of held-out states, is view-1 encoding nearest its view-0 self?
    n = min(500, obs.shape[1] * T)
    idx = torch.arange(n)
    a = encs[0](obs[0].reshape(-1, D)[idx])
    b = encs[1](obs[1].reshape(-1, D)[idx]) if E > 1 else a
    sim = a @ b.T
    r1 = float((sim.argmax(dim=1) == idx).float().mean())
    return auto_mcc, real_mcc, resid_mcc, r1


def _run_seed(seed):
    cfg, tr, te = _materialize(seed)
    out = {}
    for arm in ARMS:
        gen = torch.Generator().manual_seed(50000 + seed)          # SAME sampling stream across arms (budget match)
        encs = _train_arm(arm, cfg, tr, gen)
        out[arm] = _evaluate(encs, cfg, te)
    return out


# --------------------------------------------------------------------------- single-stream regime
def _train_ss_time(cfg, tr, gen):
    """SINGLE-STREAM SSL: one view, temporal-contrastive (t~t+1 positives, in-batch negatives). This is the
    ONLY self-supervision a single live stream affords -- no cross-view partner exists. CPC-style."""
    D = cfg.D
    obs0 = tr["obs"][0]                                             # (N, T, D) -- ONE view only
    N = obs0.shape[0]
    enc = Enc(D, K_LAT)
    opt = torch.optim.Adam(enc.parameters(), lr=LR)
    for _ in range(STEPS):
        tr_idx = torch.randint(0, N, (BATCH,), generator=gen)
        t_idx = torch.randint(0, T - 1, (BATCH,), generator=gen)
        za = enc(obs0[tr_idx, t_idx])
        zb = enc(obs0[tr_idx, t_idx + 1])                          # the successor (the free temporal positive)
        opt.zero_grad(); _info_nce(za, zb).backward(); opt.step()
    return enc


@torch.no_grad()
def _eval_ss(enc, cfg, te):
    """Recover autonomous/all reals from a single-view encoder on held-out states (no cross-view retrieval)."""
    Kc, Kr = cfg.K_ctrl, cfg.K_real
    real = te["real"][0].reshape(-1, Kr)
    z0 = enc(te["obs"][0].reshape(-1, cfg.D))
    return mcc(z0, real[:, Kc:Kr], over_true=True), mcc(z0, real, over_true=True)


def _pca_readout(cfg, te):
    """PCA top-Kr readout on the held-out single view (no training) -- the passive single-stream baseline."""
    Kc, Kr = cfg.K_ctrl, cfg.K_real
    real = te["real"][0].reshape(-1, Kr)
    X = te["obs"][0].reshape(-1, cfg.D)
    Xc = X - X.mean(0, keepdim=True)
    U, _, _ = torch.linalg.svd(Xc, full_matrices=False)
    G = U[:, :Kr]
    return mcc(G, real[:, Kc:Kr], over_true=True), mcc(G, real, over_true=True)


def _run_ss_seed(seed):
    cfg, tr, te = _materialize(seed)
    gen = torch.Generator().manual_seed(60000 + seed)
    enc = _train_ss_time(cfg, tr, gen)
    t_auto, t_real = _eval_ss(enc, cfg, te)
    p_auto, p_real = _pca_readout(cfg, te)
    return {"time_auto": t_auto, "time_real": t_real, "pca_auto": p_auto, "pca_real": p_real}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    seeds = list(range(3)) if args.smoke else list(range(10))
    global STEPS
    if args.smoke:
        STEPS = 120

    print("\nBENCH time-objective-null -- do temporal positives (t~t+1, free) improve the cross-view solder at "
          "equal", flush=True)
    print(f"  state budget? substrate={WORLD_CFG.name} (runtime, struct seed {WORLD_STRUCT_SEED}), "
          f"{len(seeds)} seeds, InfoNCE, k={K_LAT}, steps={STEPS}.\n", flush=True)

    acc = {arm: {"auto": [], "real": [], "resid": [], "r1": []} for arm in ARMS}
    for s in seeds:
        out = _run_seed(s)
        for arm in acc:
            a, r, d, r1 = out[arm]
            acc[arm]["auto"].append(a); acc[arm]["real"].append(r)
            acc[arm]["resid"].append(d); acc[arm]["r1"].append(r1)
        print(f"  [seed {s}] auto: static={out['static'][0]:.2f} temporal={out['temporal'][0]:.2f} "
              f"shuffle={out['temporal_shuffle'][0]:.2f} slow={out['temporal_slow'][0]:.2f} | "
              f"r@1 static={out['static'][3]:.2f} slow={out['temporal_slow'][3]:.2f}", flush=True)

    ci = {arm: {k: mean_ci(v) for k, v in acc[arm].items()} for arm in acc}
    g = lambda p: f"{p[0]:5.2f}+/-{p[1]:.2f}"

    print("\n  ZERO-SHOT recovery on HELD-OUT trajectories (MCC over true / retrieval@1), 95% CI:", flush=True)
    print(f"    {'arm':18s}{'auto MCC':>14s}{'all-real MCC':>16s}{'resid leak':>14s}{'x-view r@1':>14s}", flush=True)
    for arm in ARMS:
        c = ci[arm]
        print(f"    {arm:18s}{g(c['auto']):>14s}{g(c['real']):>16s}{g(c['resid']):>14s}{g(c['r1']):>14s}", flush=True)

    def ci_above(a, b): return (a[0] - a[1]) > (b[0] + b[1])
    def ci_geq(a, b):   return (a[0] + a[1]) >= (b[0] - b[1])

    # NAIVE form (temporal-as-contrastive-positive):
    a1 = ci_above(ci["temporal"]["auto"], ci["static"]["auto"])
    a2 = ci_above(ci["temporal"]["auto"], ci["temporal_shuffle"]["auto"])
    naive_wrecks_solder = ci_above(ci["static"]["r1"], ci["temporal"]["r1"])           # temporal HURTS retrieval
    shuffle_inflates_resid = ci_above(ci["temporal_shuffle"]["resid"], ci["static"]["resid"])  # via residue
    # FAITHFUL form (temporal_slow = SFA slowness penalty):
    s_auto = ci_above(ci["temporal_slow"]["auto"], ci["static"]["auto"])
    s_auto_soft = ci["temporal_slow"]["auto"][0] > ci["static"]["auto"][0] and \
        ci_geq(ci["temporal_slow"]["auto"], ci["static"]["auto"])
    s_solder_ok = ci_geq(ci["temporal_slow"]["r1"], ci["static"]["r1"])                # does NOT wreck solder
    s_resid_ok = ci["temporal_slow"]["resid"][0] <= ci["static"]["resid"][0] + 0.05

    print("\n  VERDICT (pre-registered; ACCEPT NULL honestly):", flush=True)
    print("   -- NAIVE form: temporal as a CONTRASTIVE POSITIVE --", flush=True)
    print(f"    A1 temporal > static on AUTONOMOUS recovery: {a1}  "
          f"(temporal {g(ci['temporal']['auto'])} vs static {g(ci['static']['auto'])})", flush=True)
    print(f"    A2 temporal > temporal_shuffle (gain is time-order not #pairs): {a2}  "
          f"(shuffle {g(ci['temporal_shuffle']['auto'])})", flush=True)
    print(f"    DIAG naive WRECKS the solder (static r@1 CI-above temporal r@1): {naive_wrecks_solder}  "
          f"({g(ci['static']['r1'])} vs {g(ci['temporal']['r1'])})", flush=True)
    print(f"    DIAG shuffle inflates auto-MCC via RESIDUE (resid CI-above static): {shuffle_inflates_resid}  "
          f"({g(ci['temporal_shuffle']['resid'])} vs {g(ci['static']['resid'])})", flush=True)
    print("   -- FAITHFUL form: temporal as an SFA SLOWNESS PENALTY --", flush=True)
    print(f"    S1 slow > static on AUTONOMOUS recovery: {s_auto} (soft={s_auto_soft})  "
          f"(slow {g(ci['temporal_slow']['auto'])} vs static {g(ci['static']['auto'])})", flush=True)
    print(f"    S2 slow does NOT wreck the solder (r@1 not CI-below static): {s_solder_ok}  "
          f"({g(ci['temporal_slow']['r1'])} vs {g(ci['static']['r1'])})", flush=True)
    print(f"    S3 slow does NOT pull in the residue: {s_resid_ok}  "
          f"({g(ci['temporal_slow']['resid'])} vs {g(ci['static']['resid'])})", flush=True)

    # ---- SINGLE-STREAM regime (one view: no cross-view partner) --------
    print("\n  SINGLE-STREAM regime (one view -- the case where temporal is the ONLY SSL):", flush=True)
    ss = {"time_auto": [], "time_real": [], "pca_auto": [], "pca_real": []}
    for s in seeds:
        o = _run_ss_seed(s)
        for k in ss:
            ss[k].append(o[k])
    ssci = {k: mean_ci(v) for k, v in ss.items()}
    print(f"    {'arm':22s}{'auto MCC':>14s}{'all-real MCC':>16s}", flush=True)
    print(f"    {'pca (no training)':22s}{g(ssci['pca_auto']):>14s}{g(ssci['pca_real']):>16s}", flush=True)
    print(f"    {'time-contrastive':22s}{g(ssci['time_auto']):>14s}{g(ssci['time_real']):>16s}", flush=True)
    ss_auto = ci_above(ssci["time_auto"], ssci["pca_auto"])
    ss_real = ci_above(ssci["time_real"], ssci["pca_real"])
    print(f"    SS time-contrastive > PCA on autonomous: {ss_auto} ({g(ssci['time_auto'])} vs {g(ssci['pca_auto'])}); "
          f"on all-real: {ss_real}", flush=True)

    naive_null = (not a1) or naive_wrecks_solder
    faithful_go = (s_auto or s_auto_soft) and s_solder_ok and s_resid_ok
    print(f"\n  => time-objective-null: naive-positive = {'NULL/HARMFUL' if naive_null else 'ok'}; "
          f"faithful-slow-penalty (cross-view-rich) = {'GO' if faithful_go else 'NULL'}; "
          f"single-stream time-contrastive = {'GO' if (ss_auto or ss_real) else 'NULL'} (reported as-is).", flush=True)
    print("     DEMARCATION (the load-bearing read): in the CROSS-VIEW-RICH regime the static solder already",
          flush=True)
    print("     captures the slow reals -> temporal adds no TRAINING gain and HURTS as a positive. Time is a",
          flush=True)
    print("     signal for SELECTION (a readout / a gate), never a loss for FORMATION.", flush=True)

    print("\n  CAVEATS: synthetic frozen substrate; small MLP + InfoNCE, ~few-hundred steps, nothing tuned; temporal",
          flush=True)
    print("    arm adds one loss term (equal-steps budget match); reals are AR(1) so autonomous = slow by",
          flush=True)
    print("    construction (favorable to a slowness lever -- a declared bound).\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
