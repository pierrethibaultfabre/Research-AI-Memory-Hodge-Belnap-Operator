# One Operator, Four Faculties

**Reproduction package for the Hodge-Belnap operator: a single geometric operator that reads value, time, self, and contradiction out of an agent's experience, and grounds Belnap's four-valued belief logic in Hodge geometry.**

Author: Pierre-Thibault Fabre. Published August 6, 2026. MIT License.

## Overview

This repository contains the complete, self-contained code supplement for the research paper *One Operator, Four Faculties*. The central claim of the paper is that four faculties usually treated as separate modules of an intelligent agent are the four components of one combinatorial Hodge decomposition applied to the agent's flow of experience:

| Faculty | Hodge component |
|---|---|
| Value | The gradient part: the value function of the world is the HodgeRank potential of the flow |
| Time | The circulation: the divergence-free current recovers the world's autonomous factor |
| Self | The exact part: the efference-exact coboundary isolates what the agent itself causes |
| Contradiction | The curl: cyclic inconsistency, localized by per-triangle curl and sign holonomy |

The package also measures a bridge between this geometry and paraconsistent belief: the four values of Belnap's logic (True, False, Both, None) correspond to Hodge regimes of the belief flow, with no numerical threshold involved. Entrenchment is the HodgeRank potential, and the AGM revision precondition becomes an executable geometric test.

A final group of benchmarks shows that this geometry does practical work for agent memory: in a real game world, a non-Markov flat state produces a curled value flow, lifting the state (adding memory) removes the curl, and the curl itself selects which memory bits to add.

Everything is measured, including negative results. Two pre-registered null results are reported with their diagnosed mechanisms, exactly as they occurred.

## Design principles

- **Self-contained.** No external code base is required. Every synthetic world is regenerated bit for bit at runtime from a configuration and a seed.
- **Zero training toward the geometry.** Every instrument is a deterministic, seedless readout. The geometry never appears in a training objective. The one training benchmark in the package is the pre-registered demarcation null, which shows that using time as a training objective is null to harmful.
- **Pre-registered.** Every benchmark fixes its hypotheses, thresholds, and GO rule before the run. `PREREGISTRATION.md` collects the full index; each script's docstring is the canonical statement.
- **Honest nulls.** A failed hypothesis is a reported result with a diagnosed mechanism, never a silently dropped run.

## Installation

```bash
pip install -r requirements.txt
```

Notes on dependencies:

- `numpy` and `torch` are required.
- `scipy` is optional. It provides Hungarian matching for the MCC metric; a built-in greedy fallback is used when it is absent.
- `adventure` (a pure Python port of the 1977 Colossal Cave Adventure) is only needed for the real-game benchmarks.

## Quick start

Reproduce every result with one command:

```bash
python run_all.py
```

Useful variants:

```bash
python run_all.py --skip surgery --skip state_lift   # synthetic-only, no adventure package needed
python run_all.py --no-sweeps                        # skip the appendix robustness sweeps
```

`run_all.py` streams each benchmark's output, then writes `results/manifest.json` containing the verdict line of every benchmark, its runtime, the Python version, and the git commit hash of the tree the run was made from.

Each benchmark can also be run on its own, for example:

```bash
python bench_value.py
python bench_belief_regimes.py
```

Every benchmark prints its pre-registered hypotheses, its controls, and its verdict.

## Repository structure

### Shared modules

| Module | Role |
|---|---|
| `hodge.py` | The single shared operator: combinatorial Hodge decomposition, HodgeRank potential, per-triangle curl, sign holonomy utilities |
| `worlds.py` | The frozen synthetic reference-world family (invariant mechanism, per-view nonlinear observation glass, structured residue), regenerated from a configuration and a structural seed |
| `metrology.py` | Mean with 95 percent confidence intervals, MCC (Hungarian-matched mean absolute correlation) |
| `belief.py` | The paraconsistent belief base with the Hodge diagnostic (Belnap regimes, entrenchment, AGM precondition) |
| `adventure_world.py` | The real-game harness (non-destructive `do()` by deep copy, deep-chain isolation skeleton, lifted value iteration) |

### Benchmarks

| Benchmark | Paper section | Claim |
|---|---|---|
| `bench_value.py` | Value is the gradient | The value iteration potential equals the HodgeRank potential; a magnitude-matched curl field acts as a money pump; projection restores optimality; the curl localizes on the injected loop |
| `bench_time_current.py` | Time is the circulation | The current recovers the autonomous factor and rejects the slow residue; reversible-twin and shuffle controls |
| `bench_time_rank.py` | The harmonic rank counts cycles | Antisymmetric spectrum against ground-truth cycle counts; spectral-gap refinement |
| `bench_time_objective_null.py` | The demarcation null | Time as a training objective is null to harmful, in all three tested forms |
| `bench_self.py` | The self is the exact part | Efference-exact coboundary; double dissociation with the current |
| `bench_other.py` | Detecting another agent | Exact part from another agent's efference (theory-of-mind oracle, existence result) |
| `bench_flow_logic.py` | Contradiction is the curl | Causal order is the gradient; an injected feedback three-cycle appears as curl plus sign holonomy; localization |
| `bench_belief_regimes.py` | Belnap values are the Hodge regimes | Threshold-free dispatch; entrenchment equals HodgeRank; executable AGM precondition against contradiction counting |
| `bench_state_lift.py` | The map does work | A non-Markov state produces a curled value flow; the lift kills the curl; matched-budget random-lift control (real game) |
| `bench_surgery_select.py` | The curl selects the surgery | One-bit state splits ranked by curl drop against a TRUE, EQUIV, INERT, RANDOM menu (real game) |
| `bench_surgery_null.py` | One-pass curl does not close the loop | The honest null, with its diagnosed mechanism (real game) |
| `bench_surgery_unified.py` | The disjunction closes it | Passive curl combined with active `do()` toggling rebuilds the lift and reaches the deep goal (real game) |
| `bench_shaping_bound.py` | Appendix, formal statements | Numerical check of the quasi-exactness proposition: the antisymmetric part is exactly a gradient at every discount, and the symmetric remainder is bounded |
| `bench_robustness_sweeps.py` | Appendix, robustness sweeps | Size, discount, sample-length, and noise curves for value, flow logic, and time current; writes `results/sweeps.json` |

## Measurement discipline

All benchmarks follow the same metrology:

- Fixed seeds with explicit random number generators.
- At least 10 seeds with 95 percent confidence intervals. The deterministic game benchmarks use 6 usable seeds, with the deterministic arms seed-invariant at plus or minus zero. The stochastic reach arms of `bench_surgery_unified.py` use 16 seeds, a declared extension recorded in `PREREGISTRATION.md`.
- Pre-registered hypotheses with thresholds fixed before the run. Confidence-interval separation is the comparison primitive.
- Strong controls: time shuffle, false efference, node-count and random-lift controls, magnitude-matched fields, and an exact reversible twin.
- Accepted nulls: a failed hypothesis is a reported result with its diagnosed mechanism.
- Zero training terms: every instrument is a deterministic readout, and the geometry never appears in an objective.

Each benchmark snapshots its frozen worlds under `results/` to provide an audit trail.

## Reproducibility of the real-game benchmarks

The Adventure game's own random number generator (dwarf movement) is seeded to a fixed canonical value in `adventure_world._open_game`, producing one frozen world instance. Every set iteration feeding exploration or control randomness is sorted, because Python's string hash order is randomized per process. Under these conditions, each game benchmark is bit-for-bit reproducible across processes, and exploration variance comes only from the benchmarks' own explicit per-seed generators.

## Requirements

- Python 3.10 or later.
- See `requirements.txt` for package versions. CPU execution is sufficient; no GPU is required.

## License

This package is released under the MIT License. The full text is in `LICENSE`, and every script carries the same header. The software is provided "as is", without warranty of any kind.

## Contact

Pierre-Thibault Fabre, pierre-thibault@cercle.digital.

If you build on this work, please cite the paper *One Operator, Four Faculties* (Pierre-Thibault Fabre, 2026).
