# =============================================================================
# File: bench_robustness_sweeps.py
#
# Description:
#   Bench: robustness sweeps of the three core instruments over size,
#   discount, sample length, and noise; writes results/sweeps.json.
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

"""BENCH robustness-sweeps -- size / discount / sample-length / noise robustness of the three core
instruments (paper, Appendix "Robustness sweeps"). REPORTING bench: it re-runs the UNMODIFIED
per-seed evaluators of bench_value, bench_flow_logic and bench_time_current at swept configurations
(the swept module constant is patched, everything else untouched, then restored), 10 seeds per
configuration, and reports mean +/- 95% CI. The point is to turn the declared floors of the paper
into measured curves: where an instrument degrades, the sweep says so.

SWEEPS (pre-registered as REPORTING; the per-bench GO gates are NOT re-adjudicated here):
  V-N     bench_value over graph size    N in {8, 12, 16, 24}          (gamma = 0.99)
  V-G     bench_value over discount  gamma in {0.90, 0.95, 0.99, 0.999} (N = 12)
  F-T     bench_flow_logic over sample length T in {20, 40, 80, 160}   (N_vars = 8)
  F-N     bench_flow_logic over system size N_vars in {6, 8, 12}       (T = 80)
  T-S     bench_time_current over process noise in {0.05, 0.1, 0.2, 0.4}
  T-T     bench_time_current over trajectory length T in {20, 40, 80}

Every number is written to results/sweeps.json (the source of the paper's appendix table).

Run: python bench_robustness_sweeps.py            (~5-15 min CPU; prints progressively)
"""

import json
import os
import sys
import time

import torch

import bench_value as bv
import bench_flow_logic as bfl
import bench_time_current as btc
from worlds import FamilyConfig
from metrology import mean_ci

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sweeps.json")
SEEDS = list(range(10))
T0 = time.time()


def _log(msg):
    print(f"  [{time.time() - T0:6.1f}s] {msg}", flush=True)


def _agg(rows, keys):
    return {k: mean_ci([r[k] for r in rows if r[k] == r[k]]) for k in keys}  # nan-dropped


def _fmt(agg, keys):
    return "  ".join(f"{k}={agg[k][0]:.3f}+/-{agg[k][1]:.3f}" for k in keys)


# --------------------------------------------------------------------------- value sweeps
def sweep_value():
    keys = ("grad_frac_g", "corr_shift", "opt_g", "opt_c", "capture_c", "opt_proj", "ap_loc")
    out = {"size": {}, "gamma": {}}
    n0, g0 = bv.N_NODES, bv.GAMMA
    try:
        for n in (8, 12, 16, 24):
            bv.N_NODES = n
            rows = [bv.eval_seed(s) for s in SEEDS]
            out["size"][str(n)] = a = _agg(rows, keys)
            _log(f"V-N  N={n:<3d} {_fmt(a, ('opt_g', 'opt_c', 'opt_proj', 'ap_loc'))}")
        bv.N_NODES = n0
        for gamma in (0.90, 0.95, 0.99, 0.999):
            bv.GAMMA = gamma
            rows = [bv.eval_seed(s) for s in SEEDS]
            out["gamma"][str(gamma)] = a = _agg(rows, keys)
            _log(f"V-G  gamma={gamma:<6.3f} {_fmt(a, ('grad_frac_g', 'corr_shift', 'opt_g', 'opt_proj'))}")
    finally:
        bv.N_NODES, bv.GAMMA = n0, g0
    return out


# --------------------------------------------------------------------------- flow-logic sweeps
def _flow_rows():
    """eval_seed at the current (patched) config; a seed whose significant-current support has fewer
    than 3 edges cannot be analysed (the bench's _analyse returns None) -- dropped and COUNTED, never
    silent: n_valid is reported next to every configuration."""
    rows = []
    for s in SEEDS:
        try:
            rows.append(bfl.eval_seed(s, (0, 1, 2)))
        except TypeError:
            pass
    return rows


def sweep_flow_logic():
    keys = ("grad_frac_con", "spearman_con", "frust_rate_con", "loop_present", "loop_frustrated", "ap_loc")
    out = {"T": {}, "N": {}}
    t0, nv0 = bfl.T, bfl.N_VARS
    try:
        for T in (20, 40, 80, 160):
            bfl.T = T
            rows = _flow_rows()
            out["T"][str(T)] = a = _agg(rows, keys)
            a["n_valid"] = (len(rows), 0.0)
            _log(f"F-T  T={T:<4d} n={len(rows):<3d} "
                 f"{_fmt(a, ('grad_frac_con', 'spearman_con', 'loop_frustrated', 'ap_loc'))}")
        bfl.T = t0
        for nv in (6, 8, 12):
            bfl.N_VARS = nv
            rows = _flow_rows()
            out["N"][str(nv)] = a = _agg(rows, keys)
            a["n_valid"] = (len(rows), 0.0)
            _log(f"F-N  N={nv:<3d} n={len(rows):<3d} "
                 f"{_fmt(a, ('grad_frac_con', 'spearman_con', 'loop_frustrated', 'ap_loc'))}")
    finally:
        bfl.T, bfl.N_VARS = t0, nv0
    return out


# --------------------------------------------------------------------------- time-current sweeps
def _time_current_point(proc_noise: float):
    """One (oscillator, reversible-twin) pair at the given process noise; btc._eval_world untouched."""
    base_cfg = dict(n_env=8, K_ctrl=2, K_auto=2, R=2, D=32, A=3, hidden=32, rho=0.9,
                    proc_noise=proc_noise, init_scale=1.0, b_gain=1.0, d_gain=1.5, g_gain=2.0,
                    g_spread=1.0, residue_mode="per_env", paired=True)
    osc = btc.make_oscillator_family(FamilyConfig(name="oscillator", **base_cfg), btc.THETA_OSC, btc.STRUCT_SEED)
    rev = btc.make_oscillator_family(FamilyConfig(name="reversible", **base_cfg), btc.THETA_REV, btc.STRUCT_SEED)
    O, O_raw = btc._eval_world(osc)
    R, _ = btc._eval_world(rev)
    margin = mean_ci([a - r for a, r in zip(O_raw["cur_auto"], O_raw["cur_resid"])])
    sfa_margin = mean_ci([a - r for a, r in zip(O_raw["sfa_auto"], O_raw["sfa_resid"])])
    return {
        "cur_auto": O["cur_auto"], "cur_resid": O["cur_resid"],
        "sfa_auto": O["sfa_auto"], "sfa_resid": O["sfa_resid"],
        "margin_cur": margin, "margin_sfa": sfa_margin,
        "circ_osc": O["circ"], "circ_rev": R["circ"],
        "ratio": (O["circ"][0] / max(R["circ"][0], 1e-9), 0.0),
    }


def sweep_time_current():
    out = {"noise": {}, "T": {}}
    t0 = btc.T
    show = ("cur_auto", "cur_resid", "ratio")
    try:
        for noise in (0.05, 0.1, 0.2, 0.4):
            out["noise"][str(noise)] = a = _time_current_point(noise)
            _log(f"T-S  noise={noise:<5.2f} {_fmt(a, show)}  margin cur/sfa "
                 f"{a['margin_cur'][0]:+.2f}/{a['margin_sfa'][0]:+.2f}")
        for T in (20, 40, 80):
            btc.T = T
            out["T"][str(T)] = a = _time_current_point(0.05)
            _log(f"T-T  T={T:<4d} {_fmt(a, show)}  margin cur/sfa "
                 f"{a['margin_cur'][0]:+.2f}/{a['margin_sfa'][0]:+.2f}")
    finally:
        btc.T = t0
    return out


def main() -> int:
    print("\nBENCH robustness-sweeps -- size / discount / sample-length / noise curves for the three core "
          "instruments.", flush=True)
    print(f"  10 seeds per configuration; per-seed evaluators of bench_value / bench_flow_logic / "
          f"bench_time_current, unmodified.\n", flush=True)

    results = {}
    _log("value sweeps (graph size, discount) ...")
    results["value"] = sweep_value()
    _log("flow-logic sweeps (sample length, system size) ...")
    results["flow_logic"] = sweep_flow_logic()
    _log("time-current sweeps (process noise, trajectory length) ...")
    results["time_current"] = sweep_time_current()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    _log(f"written {OUT}")

    print("\n  REPORTING VERDICT: sweeps are appendix curves, not gates; the per-bench GO gates live in "
          "their own scripts.", flush=True)
    print("  => robustness-sweeps DONE (numbers above and in results/sweeps.json are the source of the "
          "paper's appendix table).\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
