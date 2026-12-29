# VeriDelta (PVLDB Volume 20) — Reproducibility Guide

This guide maps every table, figure, and headline number in `paper/main.pdf` and `docs/VeriDelta-Technical-Report.pdf` to exact CPU-only commands, locked dependencies (`engine/Cargo.lock`), deterministic audit scripts, and archived raw JSON logs under `benchmarks/results/`.

> **Hardware Constraint**: All experiments run strictly on **CPU nodes** (`-p core64 -c 32`, `RAYON_NUM_THREADS=32`; zero GPU acceleration).

## 1. Build & Regression Tests (7/7 Suites)

```bash
export RAYON_NUM_THREADS=32
cd engine
cargo build --release
cargo test --release -- --nocapture   # 7/7 suites passed in 44.20s, 0 warnings
```

The seven integration suites verify:
1. `calendar_roundtrip_and_nonempty_tpch_dates` (2,557 civil dates 1992–1998, leap years)
2. `pareto_dp_matches_exhaustive_oracle_on_all_22_workloads` (`0.000000%` cost gap)
3. `chunked_table_state_homomorphic_matches_rebuild_and_independent_smj` (real slot updates + two-pointer SMJ)
4. `bilateral_multiepoch_exact_sql_equivalence` (telescoping 3-table collisions + chained `agg_comm`)
5. `soundness_valid_and_seventeen_adversarial_attacks` (17 attack families, 18 assertions)
6. `windowed_direct_incr_matches_pmv_and_post_sql_all_16_bi_queries` (80/80 exact windowed dashboard pairs)
7. `r5_wire_roundtrip_client_checkpoint_and_revfk_bounds` (canonical wire round-trips, tampered-byte rejection, in-process `ClientAuditorCheckpoint` deserialization, and 24-bit `ReverseFkTable` domain assertion)

## 2. Per-Experiment Calibration Provenance

| Experiment(s) | Calibration File | Slurm Job | Key Unit Costs (`ms`) |
| :--- | :--- | :--- | :--- |
| **`EXP 1, 2, 4, 5`** | `benchmarks/results/calibrated_model.json` | `2846092` | `c_upd=0.0287, c_ifft=1.96, c_open=3.90, c_lu=0.0253, c_sm=0.199, c_fix=81.71` |
| **`EXP 3` (measured)** | `benchmarks/results/calibrated_model_r4_2843780.json` | `2843780` | `c_upd=0.0252, c_ifft=2.09, c_open=3.66, c_lu=0.0255, c_sm=0.195, c_fix=81.33` |

`scripts/audit_r6_ledger.py` deterministically verifies both the logged `EXP 3` policy under `2843780` (`197/210` faster, `202/210 <=5%`, live `198/210 <=5%`, `41/42` OOS) and the offline sensitivity replay under `2846092` (`200/210` faster, `203/210 <=5%`, 3 flips at `N=50k, alpha_p=0.50, rho=6%`).

## 3. Per-Table & Per-Figure Experiment Commands

| Paper Item | Runner Mode(s) | Output JSON(s) | Slurm Job(s) |
| :--- | :--- | :--- | :--- |
| **Table 2, Fig. 3** (`EXP 1a`, paired, explicit `wire_roundtrip_mode`) | `exp1_small_a 5`, `exp1_small_b 5`, `exp1_1m_1..9 3`, then `exp1_merge 3` | `exp1_tpch_e2e.json` (1,770 rows) | `2846145`, `2846146`, `2846098`–`2846104`, `2846147`, `2846148`, merge `2846227` |
| **Table 3** (`EXP 1b`, bilateral 5-epoch + `ClientAuditorCheckpoint`) | `exp1_multiepoch 3` | `exp1_multiepoch.json` (90 rows) | `2846097` |
| **Fig. 4, Table 4** (`EXP 2`, DP + KZG/Merkle dispatched, symmetric cold build) | `exp2 5` | `exp2_plan_flips.json`, `exp2_real_validation.json`, `exp2_merkle_validation.json` | `2846228` |
| **Fig. 5** (`EXP 3`, symmetric 1-join; `2843780` calibration) | `exp3 3` | `exp3_phase_transition.json` (210 rows) | `2843824` |
| **Fig. 6(a), §6.5** (`EXP 4`, KZG/Merkle PMV, dyn, 5-wave horizon + query checks) | `exp4 5`, `exp4_horizon 5` | `exp4_pmv_reuse.json`, `exp4_dynamic_pmv.json`, `exp4_merkle_pmv.json`, `exp4_horizon.json`, `exp4_horizon_query_checks.json` | `2846108`, horizon `2846229` |
| **Fig. 6(b)–(c), §6.6** (`EXP 5a`, Root-`K`, `MAX` bench.) | `exp5 5` | `exp5_scalability.json`, `exp5_root_k_sweep.json`, `exp5_max_deletion_stress.json` | `2846109` |

## 4. `EXP 1a` 5-Method Wire & Verification Ledger (All 1,770 Rows)

| Method | Rows | `wire_roundtrip_mode` (ver.) | `rebuild_check_mode` (ver.) | Public/Cached Inputs | Encoded Fields & `Δ` Framing (`total_wire - proof_only`) | Result Data & Post-Decode Checks | Timing Note |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `Full-Reprove` | 354 | `not_applicable_cost_proxy` (`0/354`) | `not_applicable_fresh_build` (`0/354`) | SRS / public table params | Partial compressed-sum estimate (sort + predicate + 1 agg comm; no join/row-to-agg proof); `0 B` `Δ` | Summary `AggTriple` only; in-memory conjunction only, decode inapplicable | Fresh `O(N)` build + `prove_ms` proxy |
| `IncrCommit-FullProve` | 354 | `not_applicable_cost_proxy` (`0/354`) | `performed` (`354/354`) | Carried `ChunkedTableState` + SRS | Partial compressed-sum estimate (no join/row-to-agg proof); `0 B` `Δ` | Summary `AggTriple` only; in-memory conjunction + rebuild check, decode inapplicable | Outer timer encloses clone/rebuild + proxy |
| `Merkle-Gap-IVM` | 354 | `performed` (`354/354`) | `performed` (`354/354`) | Pre/post BLAKE3 roots + `C_agg^(t)` | `MerkleGapProofBundle`; `1 Vec<ZDelta>` (`8 + 64*|Δ| B`, `64,008 B` at `|Δ|=1,000`) | `AggTriple` + `ZDelta`; decode + Merkle path/root eq. + SQL equiv. (`baselines.rs:956,971; prover.rs:1203`) | `prove_ms` incl. canonical serialization |
| `VeriDelta` (KZG) | 354 | `performed` (`354/354`) | `performed` (`354/354`) | SRS + pre/post KZG roots + 12-bit `C_T` + `C_agg^(t)` | `VeriDeltaProof` chunks (openings, witnesses, opt. LogUp); `ceil(|Δ|/96) Vec<ZDelta>` (`64,088 B`) | `AggTriple` + `ZDelta`; decode + 4-pair batch open + LogUp shift/sumcheck + SQL equiv. (`prover.rs:379-408`) | `prove_ms` pre-serialization; `C+P` sum |
| `VeriDelta-Light` | 354 | `performed` (`354/354`) | `performed` (`354/354`) | SRS + pre/post KZG roots + `C_agg^(t)` | `VeriDeltaProof` chunks (no delta LogUp); `ceil(|Δ|/96) Vec<ZDelta>` (`64,088 B`) | `AggTriple` + `ZDelta`; decode + 4-pair batch open + direct-`Δ` audit + SQL equiv. (`prover.rs:379-408`) | `prove_ms` pre-serialization; `C+P` sum |

- `scripts/audit_r6_ledger.py` checks byte-exact `Δ` framing across all `1,770` rows (`0` mismatches), regenerates all `17` displayed `Table 2` `Non-Δ / Wire` KiB pairs (`0` mismatches), and checks `EXP 4c` proof-only vs. total transfer MiB (`Joined-PMV`: `4.234 MiB` proof / `4.712 MiB` incl. `0.478 MiB` `W1+W4` view transfer vs. `No-Reuse` `4.414 MiB` proxy) into `benchmarks/results/r6_wire_and_policy_ledger.json`.
- **`EXP 1b`**: `client_anchor_bytes` (`8 + 32*(c+5) = 1,736 B` at `c=49`) measures the in-process serialized `ClientAuditorCheckpoint` dropped and restored from bytes while keeping server state live (`optional_answer_map_bytes` of `492–696 B` tracked separately). `rev_tr_prove_ms` is already included inside `prove_ms`.
- **`EXP 4`**: `exp4_horizon_query_checks.json` logs `120/120` verified current-snapshot `Direct-Incr` query checks across `W1..W5` (incl. `W5` `snap_1` misses `BI-07, BI-08`). `exp4_horizon.json` tags `timing_mode` and `queries_sql_verified`.

## 5. Deterministic Audit, Figure & Manuscript Regeneration

```bash
python scripts/audit_r6_ledger.py     # writes benchmarks/results/r6_wire_and_policy_ledger.json
python scripts/generate_figures.py    # outputs paper/figures/fig{3,4,5,6}_*.{pdf,png,_gray.png}
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode techreport.tex
bibtex techreport
pdflatex -interaction=nonstopmode techreport.tex
pdflatex -interaction=nonstopmode techreport.tex
cd ..
python scripts/audit_manuscript.py    # must report errors=0 | warnings=0
```
