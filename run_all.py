# =============================================================================
# File: run_all.py
#
# Description:
#   One-command reproduction: runs every bench in sequence, extracts each
#   verdict line, and writes a machine-readable manifest stamped with the
#   git commit hash.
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

"""ONE-COMMAND REPRODUCTION -- runs every bench of the supplement in sequence, streams their
output, extracts each bench's printed verdict line, and writes a machine-readable manifest
(results/manifest.json) stamped with the git commit hash.

Usage:
    python run_all.py                       # everything (game benches need the `adventure` package)
    python run_all.py --skip surgery --skip state_lift        # synthetic-only run
    python run_all.py --only value --only shaping             # substring filter
    python run_all.py --no-sweeps                              # skip the (slow) appendix sweeps

A bench that crashes (missing optional dependency, etc.) is recorded in the manifest with its
return code and does NOT abort the rest; run_all exits non-zero if any bench failed. No polling,
no timeouts: each bench runs to completion in the foreground.
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "results", "manifest.json")

BENCHES = [
    "bench_value.py",
    "bench_time_current.py",
    "bench_time_rank.py",
    "bench_time_objective_null.py",
    "bench_self.py",
    "bench_other.py",
    "bench_flow_logic.py",
    "bench_belief_regimes.py",
    "bench_shaping_bound.py",
    "bench_state_lift.py",          # real game (needs `adventure`)
    "bench_surgery_select.py",      # real game
    "bench_surgery_null.py",        # real game
    "bench_surgery_unified.py",     # real game
    "bench_robustness_sweeps.py",   # appendix sweeps (slowest)
]


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def run_bench(script: str) -> dict:
    """Run one bench, stream its stdout live, collect the '  => ' verdict lines."""
    t0 = time.time()
    verdicts = []
    proc = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, script)], cwd=HERE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if line.lstrip().startswith("=>"):
            verdicts.append(line.strip())
    proc.wait()
    return {
        "script": script,
        "returncode": proc.returncode,
        "seconds": round(time.time() - t0, 1),
        "verdicts": verdicts,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", action="append", default=[], help="run only benches whose name contains this")
    ap.add_argument("--skip", action="append", default=[], help="skip benches whose name contains this")
    ap.add_argument("--no-sweeps", action="store_true", help="skip bench_robustness_sweeps.py")
    args = ap.parse_args()

    benches = list(BENCHES)
    if args.no_sweeps:
        benches = [b for b in benches if b != "bench_robustness_sweeps.py"]
    if args.only:
        benches = [b for b in benches if any(o in b for o in args.only)]
    if args.skip:
        benches = [b for b in benches if not any(s in b for s in args.skip)]

    commit = git_commit()
    print(f"run_all: {len(benches)} benches; commit {commit}", flush=True)

    entries = []
    for i, script in enumerate(benches, 1):
        print(f"\n{'=' * 78}\n[{i}/{len(benches)}] {script}\n{'=' * 78}", flush=True)
        entries.append(run_bench(script))

    manifest = {
        "commit": commit,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "benches": entries,
    }
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    failed = [e["script"] for e in entries if e["returncode"] != 0]
    print(f"\n{'=' * 78}\nrun_all SUMMARY (manifest: {MANIFEST})", flush=True)
    for e in entries:
        status = "ok" if e["returncode"] == 0 else f"FAILED rc={e['returncode']}"
        head = e["verdicts"][0] if e["verdicts"] else ""
        print(f"  {e['script']:34s} {e['seconds']:8.1f}s  {status:14s} {head}", flush=True)
    if failed:
        print(f"\n  {len(failed)} bench(es) failed: {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
