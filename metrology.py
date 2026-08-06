# =============================================================================
# File: metrology.py
#
# Description:
#   Shared metrology utilities: 95% confidence intervals and the
#   Hungarian-matched Mean Correlation Coefficient (MCC).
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

"""Shared metrology: confidence intervals and the Mean Correlation Coefficient (MCC).

Every bench in this package reports mean +/- half-width of the 95% z-interval over >= 10 seeds
(the deterministic game benches use 6 usable seeds; their deterministic arms are seed-invariant).
MCC is the standard identifiability score: Hungarian-matched mean |Pearson correlation| between
recovered and ground-truth factors.
"""

import math
from typing import List, Tuple

import numpy as np
import torch

try:
    from scipy.optimize import linear_sum_assignment as _lsa
    _HAVE_SCIPY = True
except Exception:                                     # pragma: no cover
    _HAVE_SCIPY = False


def mean_ci(values: List[float], z: float = 1.96) -> Tuple[float, float]:
    """(mean, half-width of the z*SE confidence interval). Report as mean +/- half."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    m = sum(values) / n
    if n == 1:
        return m, 0.0
    var = sum((v - m) ** 2 for v in values) / (n - 1)
    half = z * math.sqrt(var / n)
    return m, half


def _abs_corr_matrix(z_hat: torch.Tensor, z_true: torch.Tensor) -> torch.Tensor:
    """(K_hat, K_true) matrix of |Pearson correlation| between every recovered/true factor pair."""
    a = z_hat - z_hat.mean(dim=0, keepdim=True)
    b = z_true - z_true.mean(dim=0, keepdim=True)
    a = a / a.norm(dim=0, keepdim=True).clamp_min(1e-9)
    b = b / b.norm(dim=0, keepdim=True).clamp_min(1e-9)
    return (a.T @ b).abs()


def _greedy_assignment(cost_neg: np.ndarray):
    """Greedy fallback for linear_sum_assignment on a cost matrix (to MINIMISE)."""
    C = cost_neg.copy()
    n_r, n_c = C.shape
    rows, cols = [], []
    big = C.max() + 1.0 if C.size else 1.0
    for _ in range(min(n_r, n_c)):
        r, c = np.unravel_index(np.argmin(C), C.shape)
        rows.append(int(r)); cols.append(int(c))
        C[r, :] = big; C[:, c] = big
    return np.array(rows), np.array(cols)


def mcc(z_hat: torch.Tensor, z_true: torch.Tensor, over_true: bool = False) -> float:
    """Mean Correlation Coefficient: Hungarian-matched mean |Pearson correlation|.

    z_hat: (n, K_hat), z_true: (n, K_true). The match maximises total |corr|. `over_true=True`
    averages over ALL K_true factors (unmatched true factors contribute 0) -- the fair score when
    the readout has fewer directions than there are true factors. `over_true=False` averages over
    the matched pairs (the standard MCC).
    """
    M = _abs_corr_matrix(z_hat, z_true)
    M_np = M.detach().cpu().numpy()
    if _HAVE_SCIPY:
        r, c = _lsa(-M_np)
    else:
        r, c = _greedy_assignment(-M_np)
    total = float(M_np[r, c].sum())
    denom = M_np.shape[1] if over_true else len(r)
    return total / max(denom, 1)
