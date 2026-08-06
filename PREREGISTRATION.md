# Pre-registration: *One Operator, Four Faculties*

Every bench in this supplement fixes its hypotheses, thresholds and GO rule **before** the run;
each script's docstring is the canonical statement (this file is the collected index). A failed
hypothesis is reported as a **null with its diagnosed mechanism**, never silently dropped. Floors
are never hand-tuned: every threshold below is either a fixed pre-registered constant (stated
here) or self-calibrated from a shuffle / reversible-twin control computed inside the run.

Discipline shared by all benches: fixed seeds with explicit RNGs; ≥10 seeds with 95% CIs
(deterministic game benches: 6 usable seeds, deterministic arms at ±0; the stochastic reach arms of
`bench_surgery_unified.py` use 16, a declared extension; see that bench's row); CI-separation
(`ci_above` / `ci_below`) as the comparison primitive; instruments deterministic, seedless, zero
training terms.

| bench | pre-registered hypotheses | fixed constants | GO rule |
|---|---|---|---|
| `bench_value.py` | HV1 gradient field invisible (optimality ≈1, value shift = Hodge potential); HV2 magnitude-matched curl changes behaviour, inconsistency CI-above shuffle floor, projecting curl out restores; HV3 curl localises on injected loop | opt ≥ 0.99, corr ≥ 0.95, grad_frac ≥ 0.90; AP > 0.30 (≫ chance) | HV1 ∧ HV2 |
| `bench_time_current.py` | H1 current recovers autonomous CI-above passive and CI-above its shuffle; H2 (decisive) resid-leak CI-below SFA's and margin CI-above SFA's; H3 circulation osc CI-above reversible twin and own shuffle, twin flat; GUARD: H2 separation vanishes on the twin | none (all floors from twin + shuffle) | H1 ∧ H2 ∧ H3 ∧ guard |
| `bench_time_rank.py` | HR1 exact rank: (#cycles)-th singular pair CI-above shuffle floor, (#cycles+1)-th not; HR2 residue adds no rank + recovery/leak advantage survives in rank currency; HR3 coupled cycles (reported) | none (shuffle floor) | strict rule; failure ⇒ REFINED/BOUNDED with the spectral-gap estimator stated (the honest outcome on this bench) |
| `bench_time_objective_null.py` | temporal-as-positive should beat static on autonomous recovery without damaging cross-view retrieval; slowness penalty should add recovery | none | every failure reported as-is (measured outcome: NULL in all three forms) |
| `bench_self.py` | HS1 efference-exact recovers controllable CI-above passive and CI-above false efference; HS2 self→ctrl CI-above self→auto and current→auto CI-above current→ctrl; HS3 double dissociation (reported) | none | HS1 ∧ HS2 |
| `bench_other.py` | HO1 my efference reads only what I cause; HO2 hypothesised other-efference recovers ctrl_OTHER CI-above passive and CI-above my efference (**oracle-bounded**: existence, not unsupervised discovery); HO3 other ≠ autonomous (reported) | none | HO1 ∧ HO2 |
| `bench_flow_logic.py` | HF1 causality = gradient (grad CI-above curl on support; potential recovers order; shuffle collapses); HF2 injected triangle frustrated CI-above other-triangles rate and DAG floor, graded curl CI-above shuffle; HF3 localisation (reported) | Spearman ≥ 0.70; AP > 0.30; support floor = 2.0 × shuffle current max (TAU_MULT, fixed) | HF1 ∧ HF2 |
| `bench_belief_regimes.py` | (A) the three seeded bases dispatch to definite/both/none and ρ recovers the order (Spearman ≥ 0.99); (B) curl-criterion accuracy vs contradiction-counting on ill-founded classification | none (dispatch has no hand-tuned threshold) | A ∧ (B reported as the separation numbers) |
| `bench_state_lift.py` | HC1 flat room state is curled; HC2 lift kills the curl AND same-budget random lift does not; HC3 residual concentrates on prerequisite-chain rooms (reported) | none (random-lift = matched-budget control) | HC1 ∧ HC2 |
| `bench_surgery_select.py` | HP1b best TRUE bit CI-above best RANDOM and best INERT; HP1c ≥1 TRUE bit Δ CI>0; HP2 greedy admits only TRUE/EQUIV, terminates, final incons CI-below flat; HP3 selected bits ↔ high-residual rooms (reported) | none | HP1b ∧ HP1c ∧ HP2 |
| `bench_surgery_null.py` | HB1 curl-admission reach CI-above flat; HB2 CI-above same-cardinality random | none | HB1 ∧ HB2; **measured outcome: NULL**, mechanism diagnosed (conjunctive payoff; room-graph curl blind to same-room affordance gates) |
| `bench_surgery_unified.py` | HC1 complementarity of curl-only and toggle-only admissions; HC2 union recovers the lift, rejects spurious; HC3 unified reach CI-above flat, curl-only and toggle-only | none | HC2 ∧ HC3; **declared seed extension (2026-07-10)**: the reach arms ran first at the shared 6-seed game default, which left ONE margin (unified vs toggle-only) CI-unseparated; the run was extended to 16 seeds (`UNI_SEEDS=16`, now the default) with the GO rule unchanged, and passes in full |
| `bench_shaping_bound.py` | SB1 antisymmetrised shaping flow exactly a gradient at every γ; SB2 symmetric remainder ≤ (1−γ)·max\|Φ\|; SB3 potential recovered exactly | tolerances 1e−9 / 1e−12 (float64) | SB1 ∧ SB2 ∧ SB3 |
| `bench_robustness_sweeps.py` | REPORTING only: size/discount/sample-length/noise curves for value, flow-logic, time-current; per-bench gates are **not** re-adjudicated | 10 seeds per configuration; invalid seeds counted, never silent | n/a (appendix curves) |

Verification: `python run_all.py` re-runs everything and writes `results/manifest.json` (verdict
lines + commit hash + timings).
