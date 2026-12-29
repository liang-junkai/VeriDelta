#!/usr/bin/env python3
"""Summarize raw JSON benchmark logs and verify numeric consistency."""
import json
from pathlib import Path
import numpy as np


def msd(vals):
    a = np.asarray(vals, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def main():
    res = Path(__file__).resolve().parent.parent / "benchmarks" / "results"
    print("========== CALIBRATED MODEL (core64) ==========")
    cm = json.loads((res / "calibrated_model.json").read_text())
    print(json.dumps(cm, indent=2))

    if (res / "exp1_tpch_e2e.json").exists():
        print("\n========== EXP 1a: QUERY-EQUIVALENT 3-TABLE TPC-H ==========")
        d1 = json.loads((res / "exp1_tpch_e2e.json").read_text())
        n_empty = sum(1 for r in d1 if r["method"] == "VeriDelta" and r.get("is_empty_delta_batch"))
        n_vd = sum(1 for r in d1 if r["method"] == "VeriDelta")
        n_eq = sum(1 for r in d1 if r.get("sql_equiv_verified"))
        print(f"Total rows={len(d1)} | sql_equiv_verified={n_eq}/{len(d1)} | VD empty_delta_batches={n_empty}/{n_vd}")
        for n in sorted({r["scale_n"] for r in d1}):
            for rho in sorted({r["rho"] for r in d1}):
                sub = [r for r in d1 if r["scale_n"] == n and abs(r["rho"] - rho) < 1e-8]
                if not sub:
                    continue
                print(f"\n--- N={n:,}, rho={rho*100:.2f}% (delta={sub[0]['delta_count']:,}) ---")
                for q in ["Q1", "Q3", "Q6", "Q5", "Q9"]:
                    sq = [r for r in sub if r["query_id"] == q]
                    if not sq:
                        continue
                    for m in ["Full-Reprove", "IncrCommit-FullProve", "Merkle-Gap-IVM", "VeriDelta", "VeriDelta-Light"]:
                        ms = [r for r in sq if r["method"] == m]
                        if not ms:
                            continue
                        c_mu, _ = msd([r["commit_ms"] for r in ms])
                        p_mu, _ = msd([r["prove_ms"] for r in ms])
                        cp_mu, cp_sd = msd([r["commit_ms"] + r["prove_ms"] for r in ms])
                        v_mu, v_sd = msd([r["verify_ms"] for r in ms])
                        e_mu, _ = msd([r["e2e_ms"] for r in ms])
                        b_mu, _ = msd([r["proof_bytes"] for r in ms])
                        sel = ms[0]["selectivity_obs"] * 100.0
                        mat = msd([r["num_matched_rows"] for r in ms])[0]
                        gap = msd([r["num_unmatched_gap"] for r in ms])[0]
                        print(f"  {q:3s} j={ms[0]['num_joins']} {m:20s} | sel={sel:5.1f}% mat={mat:8.1f} gap={gap:5.1f} | C={c_mu:7.1f} P={p_mu:8.1f} C+P={cp_mu:8.1f}±{cp_sd:5.1f} V={v_mu:6.1f} E2E={e_mu:8.1f} | {b_mu/1024:7.1f}KiB")

        print("\n--- Per-query at N=1,000,000, rho=0.10% ---")
        for q in ["Q1", "Q3", "Q4", "Q5", "Q6", "Q7", "Q9", "Q10", "Q12", "Q14"]:
            subq = [r for r in d1 if r["scale_n"] == 1_000_000 and abs(r["rho"] - 0.001) < 1e-8 and r["query_id"] == q]
            if not subq:
                continue
            row = {}
            for m in ["Full-Reprove", "IncrCommit-FullProve", "Merkle-Gap-IVM", "VeriDelta", "VeriDelta-Light"]:
                ms = [r for r in subq if r["method"] == m]
                if ms:
                    row[m] = (
                        msd([r["commit_ms"] + r["prove_ms"] for r in ms])[0],
                        msd([r["verify_ms"] for r in ms])[0],
                        msd([r["e2e_ms"] for r in ms])[0],
                        msd([r["proof_bytes"] for r in ms])[0] / 1024.0,
                        ms[0]["selectivity_obs"] * 100.0,
                        msd([r["num_matched_rows"] for r in ms])[0],
                    )
            if "VeriDelta" in row and "Full-Reprove" in row:
                fr = row["Full-Reprove"][0]
                vd = row["VeriDelta"][0]
                vdl = row["VeriDelta-Light"][0]
                mk = row["Merkle-Gap-IVM"][0]
                print(f"  {q:3s} sel={row['VeriDelta'][4]:5.1f}% mat={row['VeriDelta'][5]:5.1f} | FR={fr:8.1f} | MK={mk:6.2f} ({row['Merkle-Gap-IVM'][3]:6.1f}K) | VD={vd:7.1f} ({row['VeriDelta'][3]:5.1f}K, {fr/vd:6.1f}x) | VDL={vdl:7.1f} ({row['VeriDelta-Light'][3]:5.1f}K, {fr/vdl:6.1f}x)")

    if (res / "exp1_multiepoch.json").exists():
        print("\n========== EXP 1b: 5-EPOCH BILATERAL CONTINUOUS MAINTENANCE ==========")
        dm = json.loads((res / "exp1_multiepoch.json").read_text())
        for q in sorted({r["query_id"] for r in dm}):
            for ep in sorted({r["epoch"] for r in dm}):
                vd = [r for r in dm if r["query_id"] == q and r["epoch"] == ep and r["method"] == "VeriDelta-Bilateral"]
                fr = [r for r in dm if r["query_id"] == q and r["epoch"] == ep and r["method"] == "Full-Reprove"]
                if vd:
                    vm, _ = msd([r["prove_ms"] for r in vd])
                    vv, _ = msd([r["verify_ms"] for r in vd])
                    trm, _ = msd([r["transition_prove_ms"] for r in vd])
                    fm = fr[0]["prove_ms"] if fr else 0.0
                    eq = all(r["sql_equiv_verified"] for r in vd)
                    print(f"  {q:3s} EP{ep} ({vd[0]['epoch_type']:19s}) | VD={vm:7.1f}ms (trans={trm:5.1f}, V={vv:5.1f}, f={vd[0]['fact_matched']}, d1={vd[0]['dim1_fanout']}, d2={vd[0]['dim2_fanout']}) | FR={fm:7.1f}ms ({fm/max(vm,1e-6):5.1f}x) | eq={eq}")

    if (res / "exp2_plan_flips.json").exists():
        print("\n========== EXP 2: 5-WAY ABLATIONS & EXHAUSTIVE ORACLE ==========")
        d2 = json.loads((res / "exp2_plan_flips.json").read_text())
        n2 = len(d2)
        print(f"  order_flips={sum(r['flip_order_plain_vs_vd'] for r in d2)}/{n2} | static_flips={sum(r['flip_static_vs_vd'] for r in d2)}/{n2} | max_dp_gap={max(r['dp_vs_exhaustive_gap_pct'] for r in d2):.6f}%")
        for col, lbl in [("speedup_vs_plain", "PlainOpt"), ("speedup_vs_plain_ops", "PlainOrder+ProofOps"), ("speedup_vs_ldj_only", "VDOrder+LDJOnly"), ("speedup_vs_static", "StaticProofOpt")]:
            vals = [r[col] for r in d2]
            print(f"  vs {lbl:20s}: med={np.median(vals):.3f}x mean={np.mean(vals):.3f}x max={np.max(vals):.3f}x min={np.min(vals):.3f}x")

    if (res / "exp2_real_validation.json").exists():
        print("\n========== EXP 2 REAL BILATERAL 3-TABLE VALIDATION ==========")
        d2v = json.loads((res / "exp2_real_validation.json").read_text())
        for wid in sorted({r["workload_id"] for r in d2v}):
            sub = [r for r in d2v if r["workload_id"] == wid]
            pm, psd = msd([r["plain_ops_steady_ms"] for r in sub])
            vm, vsd = msd([r["veridelta_steady_ms"] for r in sub])
            msp, msd_ = msd([r["measured_steady_speedup"] for r in sub])
            cold = sub[0]["cold_view_build_ms"]
            maint, _ = msd([r["view_maint_ms"] for r in sub])
            print(f"  {wid:9s} | cold={cold:6.1f}ms maint={maint:5.1f}ms | plain={pm:7.1f}±{psd:4.1f}ms vd={vm:7.1f}±{vsd:4.1f}ms | {msp:.3f}±{msd_:.3f}x | m1M={sub[0]['model_1m_dp_speedup']:.2f}x m1M_PO={sub[0]['model_1m_plain_ops_speedup']:.2f}x | eq={all(r['output_equiv_verified'] for r in sub)}")

    if (res / "exp3_phase_transition.json").exists():
        print("\n========== EXP 3: EQUIVALENT 1-JOIN DENSE CROSSOVER & REGRET ==========")
        d3 = json.loads((res / "exp3_phase_transition.json").read_text())
        keys = sorted({(r["scale_n"], r["alpha_p_target"], r["out_of_sample"]) for r in d3})
        grid_hits = {"pred": 0, "fix5": 0, "fix10": 0}
        grid_tot = 0
        grid_max_reg = {"pred": 1.0, "fix5": 1.0, "fix10": 1.0}
        trial_hits = {"pred": 0, "fix5": 0, "fix10": 0}
        trial_tot = 0
        trial_max_reg = {"pred": 1.0, "fix5": 1.0, "fix10": 1.0}
        for n, ap, oos in keys:
            cfg = [r for r in d3 if r["scale_n"] == n and abs(r["alpha_p_target"] - ap) < 1e-6]
            rhos = sorted({r["rho"] for r in cfg})
            pts = []
            for rh in rhos:
                sub = [r for r in cfg if abs(r["rho"] - rh) < 1e-9]
                dl, _ = msd([r["delta_lookup_total_ms"] for r in sub])
                sm, _ = msd([r["sort_merge_prove_ms"] for r in sub])
                pts.append((rh, dl, sm))
                opt = min(dl, sm)
                grid_tot += 1
                for k, pick_dl in [("pred", rh <= cfg[0]["predicted_tau"]), ("fix5", rh <= 0.05), ("fix10", rh <= 0.10)]:
                    chosen = dl if pick_dl else sm
                    if chosen <= opt * 1.0001:
                        grid_hits[k] += 1
                    grid_max_reg[k] = max(grid_max_reg[k], chosen / opt)
                for r in sub:
                    t_opt = min(r["delta_lookup_total_ms"], r["sort_merge_prove_ms"])
                    trial_tot += 1
                    for k, pick_dl in [("pred", rh <= r["predicted_tau"]), ("fix5", rh <= 0.05), ("fix10", rh <= 0.10)]:
                        ch = r["delta_lookup_total_ms"] if pick_dl else r["sort_merge_prove_ms"]
                        if ch <= t_opt * 1.0001:
                            trial_hits[k] += 1
                        trial_max_reg[k] = max(trial_max_reg[k], ch / t_opt)
            cross_str = "n/a"
            for i in range(len(pts) - 1):
                r0, d0, s0 = pts[i]
                r1, d1_, s1 = pts[i + 1]
                if (d0 - s0) <= 0 and (d1_ - s1) > 0:
                    cross = r0 + (s0 - d0) / ((d1_ - s1) - (d0 - s0)) * (r1 - r0)
                    cross_str = f"{cross*100:.2f}% (gap={(cfg[0]['predicted_tau']-cross)*100:+.2f}pp)"
                    break
            print(f"  N={n:,} ap={ap:.2f} (obs={cfg[0]['alpha_p_obs']:.3f}, oos={oos}) | pred={cfg[0]['predicted_tau']*100:.2f}% | emp={cross_str}")
        print(f"  PER-CONFIG ({grid_tot}): pred={grid_hits['pred']}/{grid_tot} (max {grid_max_reg['pred']:.3f}x) | fix5={grid_hits['fix5']}/{grid_tot} (max {grid_max_reg['fix5']:.3f}x) | fix10={grid_hits['fix10']}/{grid_tot} (max {grid_max_reg['fix10']:.3f}x)")
        print(f"  PER-TRIAL  ({trial_tot}): pred={trial_hits['pred']}/{trial_tot} (max {trial_max_reg['pred']:.3f}x) | fix5={trial_hits['fix5']}/{trial_tot} (max {trial_max_reg['fix5']:.3f}x) | fix10={trial_hits['fix10']}/{trial_tot} (max {trial_max_reg['fix10']:.3f}x)")

    if (res / "exp4_pmv_reuse.json").exists():
        print("\n========== EXP 4a: REAL JOINED PMV REUSE ==========")
        d4 = json.loads((res / "exp4_pmv_reuse.json").read_text())
        for m in sorted({r["batch_size"] for r in d4}):
            sub = [r for r in d4 if r["batch_size"] == m]
            nm, nsd = msd([r["no_reuse_prove_ms"] for r in sub])
            tm, tsd = msd([r["pmv_total_ms"] for r in sub])
            bm, _ = msd([r["pmv_build_ms"] for r in sub])
            qm, _ = msd([r["pmv_queries_ms"] for r in sub])
            vm, _ = msd([r["pmv_verify_ms"] for r in sub])
            bvm, _ = msd([r["pmv_build_verify_ms"] for r in sub])
            nb, _ = msd([r["no_reuse_bytes"] for r in sub])
            pb, _ = msd([r["pmv_proof_bytes"] for r in sub])
            tb, _ = msd([r["pmv_total_transfer_bytes"] for r in sub])
            print(f"  m={m:2d} A={sub[0]['pmv_a_rows']} B={sub[0]['pmv_b_rows']} | NoReuse={nm:8.1f}±{nsd:5.1f}ms ({nb/1024:6.1f}K) | PMV={bm:6.1f}+{qm:6.1f}={tm:7.1f}±{tsd:4.1f}ms V={vm+bvm:6.1f}ms | sp={nm/tm:.2f}x | pK={pb/1024:5.1f} ({nb/pb:.2f}x) totK={tb/1024:5.1f} ({nb/tb:.2f}x)")

    if (res / "exp4_dynamic_pmv.json").exists():
        print("\n========== EXP 4b: DYNAMIC JOINED PMV ==========")
        d4d = json.loads((res / "exp4_dynamic_pmv.json").read_text())
        for m in sorted({r["batch_size"] for r in d4d}):
            sub = [r for r in d4d if r["batch_size"] == m]
            tm, _ = msd([r["pmv_dynamic_total_ms"] for r in sub])
            dm, _ = msd([r["direct_incr_total_ms"] for r in sub])
            fm, _ = msd([r["full_reprove_total_ms"] for r in sub])
            print(f"  m={m:2d} d={sub[0]['delta_count']} surv={sub[0]['surviving_env_deltas']} | PMV={tm:7.1f}ms | Direct={dm:7.1f}ms ({dm/tm:.2f}x) | Full={fm:8.1f}ms ({fm/tm:.2f}x)")

    if (res / "exp5_scalability.json").exists():
        print("\n========== EXP 5a: TABLE-N SCALABILITY ==========")
        d5 = json.loads((res / "exp5_scalability.json").read_text())
        for n in sorted({r["scale_n"] for r in d5}):
            sub = [r for r in d5 if r["scale_n"] == n]
            cu, _ = msd([r["commit_update_ms"] for r in sub])
            trv, _ = msd([r["transition_verify_ms"] for r in sub])
            rf, _ = msd([r["root_ifft_ms"] for r in sub])
            ro, _ = msd([r["root_open_ms"] for r in sub])
            so, _ = msd([r["slot_open_ms"] for r in sub])
            lu, _ = msd([r["range_logup_ms"] for r in sub])
            tt, ts = msd([r["total_prove_ms"] for r in sub])
            nl, _ = msd([r["no_logup_prove_ms"] for r in sub])
            vv, _ = msd([r["verify_ms"] for r in sub])
            rmu, _ = msd([r["peak_rss_mb"] for r in sub])
            rmx = max(r["peak_rss_mb"] for r in sub)
            print(f"  N={n:9,d} u={sub[0]['unique_buckets_u']:2d} | cu={cu:5.2f} trV={trv:4.2f} ifft={rf:5.2f} rOpen={ro:6.2f} sOpen={so:5.2f} lu={lu:6.2f} | tot={tt:6.2f}±{ts:4.2f} light={nl:6.2f} V={vv:5.2f} | rss={rmu:.1f}/{rmx:.1f}MB")

    if (res / "exp5_root_k_sweep.json").exists():
        print("\n========== EXP 5a-K: ROOT-K O(uK) SWEEP ==========")
        dk = json.loads((res / "exp5_root_k_sweep.json").read_text())
        for k in sorted({r["root_k"] for r in dk}):
            sub = [r for r in dk if r["root_k"] == k]
            rf, _ = msd([r["root_ifft_ms"] for r in sub])
            ro, _ = msd([r["root_open_ms"] for r in sub])
            so, _ = msd([r["slot_open_ms"] for r in sub])
            tt, _ = msd([r["total_prove_ms"] for r in sub])
            print(f"  K={k:6,d} u={sub[0]['unique_buckets_u']:2d} | ifft={rf:5.2f}ms rOpen={ro:7.2f}ms sOpen={so:5.2f}ms tot={tt:7.2f}ms")

    if (res / "exp5_max_deletion_stress.json").exists():
        print("\n========== EXP 5b: VERIFIED POST-DELETE LIVE MAX(r.val) ==========")
        d5m = json.loads((res / "exp5_max_deletion_stress.json").read_text())
        for hr in sorted({r["extremum_hit_rate"] for r in d5m}):
            sub = [r for r in d5m if abs(r["extremum_hit_rate"] - hr) < 1e-6]
            bm, _ = msd([r["delta_prove_ms"] for r in sub])
            fm, _ = msd([r["fallback_prove_ms"] for r in sub])
            fv, _ = msd([r["fallback_verify_ms"] for r in sub])
            tm, ts = msd([r["total_ms"] for r in sub])
            print(f"  hit={hr*100:5.0f}% | reopens={msd([r['fallback_reopens'] for r in sub])[0]:4.1f} live_rows={msd([r['live_group_rows_reproved'] for r in sub])[0]:7.1f} distinct={msd([r['fallback_distinct_vals'] for r in sub])[0]:7.1f} | base={bm:5.1f} fb={fm:7.1f} V={fv:5.1f} tot={tm:7.1f}±{ts:4.1f}ms eq={all(r['max_equiv_verified'] for r in sub)}")


if __name__ == "__main__":
    main()
