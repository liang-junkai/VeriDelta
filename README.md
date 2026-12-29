# VeriDelta

**VeriDelta: Proof-Aware Query Optimization and Incremental Maintenance for Dynamic Verifiable Databases**
*Author:* Junkai Liang (Peking University)

## Paper Editions (PVLDB Vol. 20 / VLDB 2027)

- **Main Submission PDF (12 full body pages + References):**
  [`paper/main.pdf`](paper/main.pdf) (14 pages total: Title/Abstract + Sections 1–9 + AI Use Statement occupy Pages 1–12; References occupy Pages 13–14).
- **Extended Technical Report (with Appendices A–E):**
  [`docs/VeriDelta-Technical-Report.pdf`](docs/VeriDelta-Technical-Report.pdf) (22 pages total: identical 12-page main body + 2-page References + 8-page companion Technical Appendix covering complete per-query tables, multi-backend PMV/scaling matrices, 22-workload optimizer catalog, complete 5-config × 14-ratio crossover sweep, 17-attack soundness matrix, wire-framing specifications, algebraic derivations, conditional Pareto DP with counterexample, and hybrid cryptographic reductions).

## Repository Layout

- `engine/` — Rust prototype (`12,015` LoC, `rustc 1.100.0-nightly`, `arkworks` v0.4 BN254 KZG + `blake3` + `rayon`): `commit.rs`, `baselines.rs`, `prover.rs`, `lookup.rs`, `pmv.rs`, `optimizer.rs`, `types.rs`, `tpch.rs`, `zset.rs`, `lib.rs`, `main.rs`, and `tests/soundness.rs`.
- `benchmarks/` — Portable CPU Slurm script (`run_uhhpc.sbatch`) and raw JSON benchmark outputs (`benchmarks/results/*.json`, calibrations, and `r6_wire_and_policy_ledger.json`).
- `scripts/` — Figure generation (`generate_figures.py`), summary inspection (`summarize_results.py`), manuscript audit (`audit_manuscript.py`), and ledger verification (`audit_r6_ledger.py`).
- `paper/` — PVLDB Vol. 20 LaTeX source (`main.tex` submission build, `techreport.tex` extended appendix build, `sections/`, `figures/`, `references.bib`).
- `docs/` — Precompiled 22-page Extended Technical Report PDF (`VeriDelta-Technical-Report.pdf`).

## Quick Reproduction

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the complete experiment-to-table mapping.

```bash
# 1. Run all 7 integration suites (incl. 17 adversarial attack families & 80-pair BI replay)
cd engine && cargo test --release

# 2. Re-audit wire-framing invariants, calibration replays, and 120/120 horizon checks
python scripts/audit_r6_ledger.py

# 3. Regenerate manuscript data figures and audit LaTeX / BibTeX hygiene
python scripts/generate_figures.py
python scripts/audit_manuscript.py
```

To compile either PDF locally inside `paper/`:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
pdflatex techreport && bibtex techreport && pdflatex techreport && pdflatex techreport
```
