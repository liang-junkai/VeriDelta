#!/usr/bin/env python3
"""Deterministic audit ledger verifying:
1. EXP 1a per-method wire round-trip denominators and byte-column framing.
2. EXP 3 calibration provenance (job 2843780 vs job 2846092), thresholds,
   210/210 logged dispatcher choices, offline vs live regrets, and SMJ-proxy scope.
3. EXP 4c 5-wave horizon query-level current-snapshot Direct-Incr checks.
"""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "benchmarks" / "results"


def tau_star(model: dict, n: int, alpha_p: float) -> float:
    c_sm = model["c_sort_merge_row"]
    c_ifft = model["c_root_ifft"]
    c_fix = model["c_fixed_wrap"]
    b_cap = model["batch_cap"]
    c_open = model["c_kzg_open"]
    c_lu = model["c_logup_elem"]
    num = c_sm - c_ifft / float(n)
    den = (c_fix / b_cap) + alpha_p * (c_open * (math.log2(n) / 14.0) + 26.4 * c_lu)
    return min(max(num / den, 0.0005), 0.95)


def audit_exp1_wire() -> dict:
    rows = json.loads((RES / "exp1_tpch_e2e.json").read_text(encoding="utf-8"))
    n_tot = len(rows)
    n_sql = sum(1 for r in rows if r["sql_equiv_verified"])
    n_ver = sum(1 for r in rows if r["verified_ok"])
    perf = [r for r in rows if r.get("wire_roundtrip_mode") == "performed"]
    na = [r for r in rows if r.get("wire_roundtrip_mode") == "not_applicable_cost_proxy"]
    assert n_tot == 1770, f"expected 1770 rows, got {n_tot}"
    assert n_sql == 1770 and n_ver == 1770
    assert len(perf) == 1062 and all(r["wire_roundtrip_verified"] for r in perf)
    assert len(na) == 708 and all(not r["wire_roundtrip_verified"] for r in na)
    assert all(r["total_wire_bytes"] == r["proof_only_bytes"] for r in na)

    # Byte-exact Delta framing check across ALL 1,770 rows
    byte_mismatches = 0
    for r in rows:
        m = r["method"]
        d = r["delta_count"]
        diff = r["total_wire_bytes"] - r["proof_only_bytes"]
        if m in ("VeriDelta", "VeriDelta-Light"):
            expected = (8 * max(1, math.ceil(d / 96)) + 64 * d) if d > 0 else 8
        elif m == "Merkle-Gap-IVM":
            expected = 8 + 64 * d
        else:
            expected = 0
        if diff != expected:
            byte_mismatches += 1
    assert byte_mismatches == 0, f"{byte_mismatches} byte framing mismatches across 1770 rows"

    per_method_schema_ledger = {}
    method_specs = [
        (
            "Full-Reprove",
            "SRS / public table params (no persisted client state)",
            "partial compressed-sum estimate (sort + predicate + 1 agg comm; no join/row-to-agg proof)",
            "no_separate_delta_vec (0 B; total_wire_bytes == proof_only_bytes)",
            "summary AggTriple only (no row-level delta vector)",
            "in-memory conjunction check only; buffer decode inapplicable",
            "fresh O(N) build + prove_ms proxy",
        ),
        (
            "IncrCommit-FullProve",
            "carried ChunkedTableState commitments + SRS",
            "partial compressed-sum estimate (sort + predicate + 1 agg comm; no join/row-to-agg proof)",
            "no_separate_delta_vec (0 B; total_wire_bytes == proof_only_bytes)",
            "summary AggTriple only (no row-level delta vector)",
            "in-memory conjunction check + carried-state rebuild check; buffer decode inapplicable",
            "outer timer encloses clone/rebuild + full prove_ms proxy",
        ),
        (
            "Merkle-Gap-IVM",
            "pre/post BLAKE3 fact & dim roots + C_agg^(t)",
            "MerkleGapProofBundle (root eq., gap/match paths, agg_triples)",
            "1 Vec<ZDelta> (8 + 64*|Delta| B)",
            "AggTriple + signed ZDelta vector",
            "canonical deserialization + Merkle path/root eq. + SQL equiv. (baselines.rs:956,971; prover.rs:1203)",
            "prove_ms includes canonical serialization",
        ),
        (
            "VeriDelta",
            "SRS + pre/post KZG chunk/dir roots + fixed 12-bit C_T + C_agg^(t)",
            "VeriDeltaProof chunks (openings, gap/match witnesses, optional LogUp, agg_triples)",
            "ceil(|Delta|/96) Vec<ZDelta> sub-batches (8*ceil(|Delta|/96) + 64*|Delta| B)",
            "AggTriple + signed ZDelta sub-batches",
            "canonical deserialization + 4-pair batched KZG open + LogUp shift/sumcheck + SQL equiv. (prover.rs:379-408)",
            "prove_ms stops pre-serialization; C+P is component sum",
        ),
        (
            "VeriDelta-Light",
            "SRS + pre/post KZG chunk/dir roots + C_agg^(t) (enable_logup=false)",
            "VeriDeltaProof chunks (openings, gap/match witnesses, agg_triples; no delta LogUp)",
            "ceil(|Delta|/96) Vec<ZDelta> sub-batches (8*ceil(|Delta|/96) + 64*|Delta| B)",
            "AggTriple + signed ZDelta sub-batches",
            "canonical deserialization + 4-pair batched KZG open + direct-Delta audit + SQL equiv. (prover.rs:379-408)",
            "prove_ms stops pre-serialization; C+P is component sum",
        ),
    ]
    for m, pub_in, enc, framing, res_data, post_chk, timing_note in method_specs:
        sr = [r for r in rows if r["method"] == m]
        per_method_schema_ledger[m] = {
            "n_rows": len(sr),
            "wire_roundtrip_mode": sorted({r["wire_roundtrip_mode"] for r in sr}),
            "wire_roundtrip_verified": sum(1 for r in sr if r["wire_roundtrip_verified"]),
            "rebuild_check_mode": sorted({r["rebuild_check_mode"] for r in sr}),
            "state_rebuild_verified": sum(1 for r in sr if r["state_rebuild_verified"]),
            "public_or_cached_inputs": pub_in,
            "encoded_fields": enc,
            "delta_framing": framing,
            "result_data": res_data,
            "post_decode_checks": post_chk,
            "timing_note": timing_note,
        }

    # Verify Table 2 (17 displayed rows) Non-Delta / Wire KiB values regenerate identically from raw JSON
    table2_expected_kib = [
        (10_000, 0.001, "Full-Reprove", "Q3", 71.3, 71.3),
        (10_000, 0.001, "VeriDelta", "Q3", 1.3, 1.9),
        (10_000, 0.001, "VeriDelta-Light", "Q3", 0.3, 1.0),
        (100_000, 0.001, "Full-Reprove", "Q3", 683.8, 683.8),
        (100_000, 0.001, "IncrCommit-FullProve", "Q3", 683.8, 683.8),
        (100_000, 0.001, "Merkle-Gap-IVM", "Q3", 9.8, 16.1),
        (100_000, 0.001, "VeriDelta", "Q3", 5.9, 12.2),
        (100_000, 0.001, "VeriDelta-Light", "Q3", 4.0, 10.3),
        (100_000, 0.01, "VeriDelta", "Q3", 56.0, 118.6),
        (1_000_000, 0.001, "Full-Reprove", "Q3", 6809.5, 6809.5),
        (1_000_000, 0.001, "IncrCommit-FullProve", "Q3", 6809.5, 6809.5),
        (1_000_000, 0.001, "Merkle-Gap-IVM", "Q3", 139.1, 201.6),
        (1_000_000, 0.001, "VeriDelta", "Q3", 57.0, 119.6),
        (1_000_000, 0.001, "VeriDelta-Light", "Q3", 46.6, 109.1),
        (1_000_000, 0.001, "Full-Reprove", "Q1", 6530.8, 6530.8),
        (1_000_000, 0.001, "VeriDelta", "Q1", 23.0, 85.6),
        (1_000_000, 0.001, "VeriDelta-Light", "Q1", 12.5, 75.1),
    ]
    t2_mismatches = 0
    for n, rho, m, q, exp_nd, exp_w in table2_expected_kib:
        sr = [r for r in rows if r["scale_n"] == n and abs(r["rho"] - rho) < 1e-9 and r["method"] == m and r["query_id"] == q]
        got_nd = round(statistics.mean(r["proof_only_bytes"] for r in sr) / 1024.0, 1)
        got_w = round(statistics.mean(r["total_wire_bytes"] for r in sr) / 1024.0, 1)
        if abs(got_nd - exp_nd) > 0.05 or abs(got_w - exp_w) > 0.05:
            t2_mismatches += 1
            print(f"TABLE2 MISMATCH: {n} {rho} {m} {q}: got {got_nd}/{got_w}, exp {exp_nd}/{exp_w}")
    assert t2_mismatches == 0, f"{t2_mismatches} Table 2 KiB mismatches"

    # Delta framing check at N=1M, rho=0.10% (delta_count=1000)
    kzg_q3 = [r for r in perf if r["scale_n"] == 1_000_000 and abs(r["rho"] - 0.001) < 1e-9 and r["method"] == "VeriDelta" and r["query_id"] == "Q3"]
    vdl_q3 = [r for r in perf if r["scale_n"] == 1_000_000 and abs(r["rho"] - 0.001) < 1e-9 and r["method"] == "VeriDelta-Light" and r["query_id"] == "Q3"]
    mk_q3 = [r for r in perf if r["scale_n"] == 1_000_000 and abs(r["rho"] - 0.001) < 1e-9 and r["method"] == "Merkle-Gap-IVM" and r["query_id"] == "Q3"]
    kzg_delta_b = sorted({r["total_wire_bytes"] - r["proof_only_bytes"] for r in kzg_q3})
    vdl_delta_b = sorted({r["total_wire_bytes"] - r["proof_only_bytes"] for r in vdl_q3})
    mk_delta_b = sorted({r["total_wire_bytes"] - r["proof_only_bytes"] for r in mk_q3})
    assert kzg_delta_b == [64088] and vdl_delta_b == [64088] and mk_delta_b == [64008]

    # Verify non-empty delta batch definition & 10k 0.10% Q3 gap-only note
    q3_10k = [r for r in perf if r["scale_n"] == 10_000 and abs(r["rho"] - 0.001) < 1e-9 and r["method"] == "VeriDelta" and r["query_id"] == "Q3"]
    q3_10k_ne = [r for r in q3_10k if not r["is_empty_delta_batch"]]
    assert len(q3_10k_ne) == 1 and q3_10k_ne[0]["joined_delta_matches"] == 0 and q3_10k_ne[0]["unmatched_fk_gaps"] == 1

    # Rebuild denominators
    rb_perf = [r for r in rows if r["rebuild_check_mode"] == "performed"]
    rb_na = [r for r in rows if r["rebuild_check_mode"] == "not_applicable_fresh_build"]
    assert len(rb_perf) == 1416 and all(r["state_rebuild_verified"] for r in rb_perf)
    assert len(rb_na) == 354

    per_method_1m_q3 = {}
    for m in ["Full-Reprove", "IncrCommit-FullProve", "Merkle-Gap-IVM", "VeriDelta", "VeriDelta-Light"]:
        sr = [r for r in rows if r["scale_n"] == 1_000_000 and abs(r["rho"] - 0.001) < 1e-9 and r["query_id"] == "Q3" and r["method"] == m]
        per_method_1m_q3[m] = {
            "wire_roundtrip_mode": sr[0]["wire_roundtrip_mode"],
            "wire_roundtrip_verified_count": sum(1 for r in sr if r["wire_roundtrip_verified"]),
            "mean_non_delta_bundle_bytes": statistics.mean(r["proof_only_bytes"] for r in sr),
            "mean_total_wire_bytes": statistics.mean(r["total_wire_bytes"] for r in sr),
            "mean_delta_vec_bytes": statistics.mean(r["total_wire_bytes"] - r["proof_only_bytes"] for r in sr),
        }

    wire_ratios_1m = {}
    for q in ["Q1", "Q3", "Q4", "Q5", "Q6", "Q7", "Q9", "Q10", "Q12", "Q14"]:
        vd = [r for r in perf if r["scale_n"] == 1_000_000 and abs(r["rho"] - 0.001) < 1e-9 and r["method"] == "VeriDelta" and r["query_id"] == q]
        mk = [r for r in perf if r["scale_n"] == 1_000_000 and abs(r["rho"] - 0.001) < 1e-9 and r["method"] == "Merkle-Gap-IVM" and r["query_id"] == q]
        wire_ratios_1m[q] = {
            "vd_non_delta_kib": round(statistics.mean(r["proof_only_bytes"] for r in vd) / 1024, 2),
            "mk_non_delta_kib": round(statistics.mean(r["proof_only_bytes"] for r in mk) / 1024, 2),
            "non_delta_ratio_mk_over_vd": round(statistics.mean(r["proof_only_bytes"] for r in mk) / statistics.mean(r["proof_only_bytes"] for r in vd), 3),
            "vd_wire_kib": round(statistics.mean(r["total_wire_bytes"] for r in vd) / 1024, 2),
            "mk_wire_kib": round(statistics.mean(r["total_wire_bytes"] for r in mk) / 1024, 2),
            "wire_ratio_mk_over_vd": round(statistics.mean(r["total_wire_bytes"] for r in mk) / statistics.mean(r["total_wire_bytes"] for r in vd), 3),
        }

    return {
        "total_rows": n_tot,
        "sql_equiv_verified": n_sql,
        "verified_ok": n_ver,
        "rebuild_performed": len(rb_perf),
        "rebuild_not_applicable_fresh_build": len(rb_na),
        "wire_roundtrip_performed": len(perf),
        "wire_roundtrip_not_applicable_cost_proxy": len(na),
        "byte_exact_framing_mismatches_all_1770": byte_mismatches,
        "per_method_schema_ledger": per_method_schema_ledger,
        "delta_vec_bytes_1000_kzg_light": 64088,
        "delta_vec_bytes_1000_merkle": 64008,
        "delta_framing_note": "KZG/Light encode 11 sub-batch Vec<ZDelta> vectors (<=96 rows each); Merkle encodes 1 Vec<ZDelta> vector (80 B framing diff).",
        "q3_10k_010_nonempty_is_gap_only": {"ne": 1, "of": 5, "joined_delta_matches": 0, "unmatched_fk_gaps": 1},
        "per_method_1m_010_q3": per_method_1m_q3,
        "wire_ratios_1m_010": wire_ratios_1m,
    }


def audit_exp3_policy() -> dict:
    r4_cal = json.loads((RES / "calibrated_model_r4_2843780.json").read_text(encoding="utf-8-sig"))
    r5_cal = json.loads((RES / "calibrated_model.json").read_text(encoding="utf-8-sig"))
    rows = json.loads((RES / "exp3_phase_transition.json").read_text(encoding="utf-8"))
    assert len(rows) == 210

    def replay(cal: dict):
        faster = 0
        within5 = 0
        oos_faster = 0
        oos_within5 = 0
        smj_cnt = 0
        choices = []
        regrets = []
        for r in rows:
            t_hat = tau_star(cal, r["scale_n"], r["alpha_p_obs"])
            pick_ldj = r["rho"] <= t_hat
            if not pick_ldj:
                smj_cnt += 1
            ldj_ms = r["delta_lookup_total_ms"]
            smj_ms = r["sort_merge_prove_ms"]
            chosen = ldj_ms if pick_ldj else smj_ms
            oracle = min(ldj_ms, smj_ms)
            reg = (chosen / oracle - 1.0) * 100.0
            regrets.append(reg)
            is_f = chosen <= oracle + 1e-12
            is_w5 = reg <= 5.0
            faster += int(is_f)
            within5 += int(is_w5)
            if r["scale_n"] == 80_000:
                oos_faster += int(is_f)
                oos_within5 += int(is_w5)
            choices.append(pick_ldj)
        return {
            "faster_arm": faster,
            "within_5pct": within5,
            "oos_faster_arm": oos_faster,
            "oos_within_5pct": oos_within5,
            "smj_proxy_dispatches": smj_cnt,
            "ldj_dispatches": len(rows) - smj_cnt,
            "max_regret_pct": round(max(regrets), 2),
            "mean_regret_pct": round(statistics.mean(regrets), 2),
            "choices": choices,
        }

    # Logged R4 thresholds & choice match
    cfgs = [(50_000, 0.05), (50_000, 0.15), (50_000, 0.50), (20_000, 0.15), (80_000, 0.25)]
    thresholds = {}
    for n, ap in cfgs:
        sr = [r for r in rows if r["scale_n"] == n and abs(r["alpha_p_target"] - ap) < 1e-9]
        obs_ap = sr[0]["alpha_p_obs"]
        logged = sr[0]["predicted_tau"]
        rec_r4 = tau_star(r4_cal, n, obs_ap)
        rec_r5 = tau_star(r5_cal, n, obs_ap)
        assert abs(logged - rec_r4) < 1e-9, f"R4 threshold mismatch {n} {ap}: {logged} vs {rec_r4}"
        thresholds[f"N={n},ap={ap:.2f}"] = {
            "obs_selectivity": round(obs_ap, 5),
            "logged_and_r4_2843780_pct": round(rec_r4 * 100.0, 4),
            "r5_2846092_sensitivity_pct": round(rec_r5 * 100.0, 4),
        }

    logged_choices = [r["online_chosen_mode"] == "Delta-Lookup" for r in rows]
    rep_r4 = replay(r4_cal)
    rep_r5 = replay(r5_cal)
    assert rep_r4["choices"] == logged_choices, "R4 replay choices do not match logged choices!"
    diffs = sum(1 for a, b in zip(rep_r4["choices"], rep_r5["choices"]) if a != b)
    assert diffs == 3

    # Live online dispatch regret
    live_w5 = 0
    live_oos_w5 = 0
    live_regs = []
    for r in rows:
        oracle = min(r["delta_lookup_total_ms"], r["sort_merge_prove_ms"])
        reg = (r["online_dispatch_ms"] / oracle - 1.0) * 100.0
        live_regs.append(reg)
        if reg <= 5.0:
            live_w5 += 1
            if r["scale_n"] == 80_000:
                live_oos_w5 += 1

    return {
        "provenance_exp3_job": 2843824,
        "provenance_exp3_calibration_job": 2843780,
        "sensitivity_calibration_job": 2846092,
        "thresholds": thresholds,
        "r4_logged_policy_replay": {k: v for k, v in rep_r4.items() if k != "choices"},
        "r5_offline_sensitivity_replay": {k: v for k, v in rep_r5.items() if k != "choices"},
        "choice_diffs_r4_vs_r5": diffs,
        "live_online_within_5pct": live_w5,
        "live_online_oos_within_5pct": live_oos_w5,
        "live_online_max_regret_pct": round(max(live_regs), 2),
        "live_online_mean_regret_pct": round(statistics.mean(live_regs), 2),
    }


def audit_exp4_horizon() -> dict:
    p_chk = RES / "exp4_horizon_query_checks.json"
    if not p_chk.exists():
        return {"status": "awaiting_uhhpc_exp4_horizon"}
    chk = json.loads(p_chk.read_text(encoding="utf-8"))
    hz = json.loads((RES / "exp4_horizon.json").read_text(encoding="utf-8"))
    assert len(chk) == 120, f"expected 120 query checks, got {len(chk)}"
    assert all(r["direct_sql_equiv_verified"] for r in chk)
    w5_misses = [r for r in chk if r["wave"] == 5 and not r["di_cache_hit"]]
    assert len(w5_misses) == 6  # 2 misses (BI-07, BI-08) x 3 reps
    assert all(r["snapshot_id"] == "snap_1" and r["direct_sql_equiv_verified"] for r in w5_misses)

    totals = {}
    for m in ["No-Reuse", "Joined-PMV", "PersistentExactCache", "Direct-Incr"]:
        ps = [sum(r["total_prove_ms"] for r in hz if r["method"] == m and r["rep"] == rep) / 1000.0 for rep in range(3)]
        vs = [sum(r["verify_ms"] for r in hz if r["method"] == m and r["rep"] == rep) / 1000.0 for rep in range(3)]
        pb = [sum(r["proof_bytes"] for r in hz if r["method"] == m and r["rep"] == rep) / (1024 * 1024) for rep in range(3)]
        vb = [sum(r["view_transfer_bytes"] for r in hz if r["method"] == m and r["rep"] == rep) / (1024 * 1024) for rep in range(3)]
        tb = [sum(r["total_transfer_bytes"] for r in hz if r["method"] == m and r["rep"] == rep) / (1024 * 1024) for rep in range(3)]
        totals[m] = {
            "mean_prove_s": round(statistics.mean(ps), 2),
            "mean_verify_s": round(statistics.mean(vs), 2),
            "mean_proof_mib": round(statistics.mean(pb), 3),
            "mean_view_transfer_mib": round(statistics.mean(vb), 3),
            "mean_total_transfer_mib": round(statistics.mean(tb), 3),
        }
    return {
        "query_checks_total": len(chk),
        "query_checks_verified": sum(1 for r in chk if r["direct_sql_equiv_verified"]),
        "w5_snap1_misses_verified": len(w5_misses),
        "w5_miss_query_ids": sorted({r["query_id"] for r in w5_misses}),
        "totals": totals,
    }


def main():
    out = {
        "exp1a_wire_ledger": audit_exp1_wire(),
        "exp3_calibration_and_policy": audit_exp3_policy(),
        "exp4c_horizon_query_checks": audit_exp4_horizon(),
    }
    dst = RES / "r6_wire_and_policy_ledger.json"
    dst.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nWROTE {dst}")


if __name__ == "__main__":
    main()
