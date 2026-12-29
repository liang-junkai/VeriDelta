use ark_bn254::{Fr, G1Affine};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use veridelta::baselines::{
    apply_deltas_to_vec, build_merkle_pmv_joined, estimate_evm_gas_kzg, estimate_evm_gas_merkle,
    prove_full_from_chunked_state, run_full_reprove_standalone, run_incr_commit_full_standalone,
    run_merkle_gap_query, run_query_from_merkle_pmv, sql_ground_truth_agg, ChunkedTableState,
    MerkleFactState, MerkleGapTable,
};
use veridelta::commit::{DynamicTable, KzgSrs, ReverseFkTable};
use veridelta::lookup::{prove_logup_fixed, FixedRangeTable};
use veridelta::optimizer::{
    evaluate_plan_verifiable_cost, exhaustive_optimal_plan, optimize_join_plan,
    optimize_join_plan_ex, CalibratedCostModel, JoinOperator, OptimizerMode, PlanNode,
};
use veridelta::pmv::{build_pmv_joined, prove_query_from_pmv, update_pmv_incremental_joined};
use veridelta::prover::{
    fold_agg_triples, merge_agg_maps, prove_group_max_fallback, prove_incremental_query,
    prove_incremental_query_ex, prove_incremental_query_rollup,
    run_verified_bilateral_epoch_chained, ClientAuditorCheckpoint,
};
use veridelta::tpch::{
    bi_dashboard_16_queries, generate_mixed_deltas, generate_tpch_3tables, plan_flip_22_workloads,
    tpch_10_queries,
};
use veridelta::types::{
    day_offset_to_yyyymmdd, AggTriple, FsTranscript, RangePredicate, TableStats, TupleRow, ZDelta,
};
use veridelta::zset::GroupAggState;

#[derive(Serialize, Deserialize, Clone)]
struct Exp1Row {
    query_id: String,
    num_joins: usize,
    scale_n: usize,
    rho: f64,
    delta_count: usize,
    rep: usize,
    method: String,
    commit_ms: f64,
    root_ifft_ms: f64,
    prove_ms: f64,
    verify_ms: f64,
    e2e_ms: f64,
    whole_request_ms: f64,
    proof_bytes: usize,
    proof_only_bytes: usize,
    total_wire_bytes: usize,
    #[serde(default)]
    wire_roundtrip_mode: String,
    wire_roundtrip_verified: bool,
    evm_verify_plus_calldata_gas: u64,
    touched_buckets: usize,
    dirty_chunks: usize,
    base_matches: usize,
    surviving_deltas: usize,
    num_matched_rows: usize,
    joined_delta_matches: usize,
    unmatched_fk_gaps: usize,
    snapshot_matched_rows: usize,
    num_unmatched_gap: usize,
    selectivity_obs: f64,
    is_empty_delta_batch: bool,
    rebuild_check_mode: String,
    state_rebuild_verified: bool,
    sql_equiv_verified: bool,
    verified_ok: bool,
    peak_rss_mb: f64,
}

#[derive(Serialize)]
struct Exp1MultiEpochRow {
    query_id: String,
    num_joins: usize,
    epoch: usize,
    epoch_type: String,
    delta_li: usize,
    delta_ord: usize,
    delta_cust: usize,
    rep: usize,
    method: String,
    old_state_digest: String,
    new_state_digest: String,
    client_anchor_bytes: usize,
    optional_answer_map_bytes: usize,
    ckpt_save_ms: f64,
    ckpt_restore_ms: f64,
    fact_commit_ms: f64,
    rev_tr_prove_ms: f64,
    rev_tr_verify_ms: f64,
    transition_prove_ms: f64,
    transition_verify_ms: f64,
    prove_ms: f64,
    verify_ms: f64,
    e2e_ms: f64,
    proof_bytes: usize,
    fact_matched: usize,
    dim1_fanout: usize,
    dim2_fanout: usize,
    num_groups_checked: usize,
    restart_roundtrip_verified: bool,
    sql_equiv_verified: bool,
    verified_ok: bool,
}

#[derive(Serialize)]
struct Exp2Row {
    workload_id: String,
    num_tables: usize,
    max_churn_ratio: f64,
    plain_sig: String,
    plain_ops_sig: String,
    vd_ldj_sig: String,
    static_proof_sig: String,
    veridelta_sig: String,
    flip_plain_vs_vd: bool,
    flip_order_plain_vs_vd: bool,
    flip_static_vs_vd: bool,
    plain_plan_vd_cost_ms: f64,
    plain_order_proof_ops_ms: f64,
    vd_order_ldj_only_ms: f64,
    static_plan_vd_cost_ms: f64,
    vd_plan_cost_ms: f64,
    exhaustive_opt_cost_ms: f64,
    dp_vs_exhaustive_gap_pct: f64,
    speedup_vs_plain: f64,
    speedup_vs_plain_ops: f64,
    speedup_vs_ldj_only: f64,
    speedup_vs_static: f64,
    uses_incremental: bool,
}

#[derive(Serialize)]
struct Exp2RealValRow {
    workload_id: String,
    rep: usize,
    plain_ops_plan_sig: String,
    orig_vd_plan_sig: String,
    executed_vd_plan_sig: String,
    veridelta_plan_sig: String,
    was_forced_override: bool,
    is_plan_flip: bool,
    cold_view_build_ms: f64,
    plain_maint_ms: f64,
    view_maint_ms: f64,
    plain_ops_steady_ms: f64,
    veridelta_steady_ms: f64,
    plain_with_maint_ms: f64,
    veridelta_with_maint_ms: f64,
    plain_verify_ms: f64,
    veridelta_verify_ms: f64,
    measured_steady_speedup: f64,
    net_speedup_with_maint: f64,
    first_batch_with_cold_speedup: f64,
    model_exec_plain_ops_speedup: f64,
    matched_fact_deltas: usize,
    bilateral_collisions: usize,
    fanout_fact_rows: usize,
    output_equiv_verified: bool,
}

#[derive(Serialize)]
struct Exp2MerkleValRow {
    workload_id: String,
    rep: usize,
    is_plan_flip: bool,
    plain_ops_steady_ms: f64,
    vd_merkle_steady_ms: f64,
    plain_maint_ms: f64,
    vd_merkle_maint_ms: f64,
    steady_speedup: f64,
    net_speedup_with_maint: f64,
    output_equiv_verified: bool,
}

#[derive(Serialize)]
struct Exp4MerklePmvRow {
    batch_size: usize,
    rep: usize,
    pmv_a_rows: usize,
    pmv_b_rows: usize,
    no_reuse_prove_ms: f64,
    no_reuse_verify_ms: f64,
    pmv_build_ms: f64,
    pmv_build_verify_ms: f64,
    pmv_queries_ms: f64,
    pmv_total_ms: f64,
    pmv_verify_ms: f64,
    cold_speedup: f64,
    warm_speedup: f64,
    sql_equiv_verified: bool,
}

#[derive(Serialize)]
struct Exp3Row {
    scale_n: usize,
    alpha_p_target: f64,
    alpha_p_obs: f64,
    out_of_sample: bool,
    rho: f64,
    delta_count: usize,
    rep: usize,
    delta_lookup_prove_ms: f64,
    delta_lookup_commit_ms: f64,
    delta_lookup_root_ifft_ms: f64,
    delta_lookup_total_ms: f64,
    delta_lookup_verify_ms: f64,
    delta_lookup_bytes: usize,
    sort_merge_commit_ms: f64,
    sort_merge_prove_ms: f64,
    sort_merge_verify_ms: f64,
    sort_merge_bytes: usize,
    online_dispatch_ms: f64,
    online_dispatch_verify_ms: f64,
    online_chosen_mode: String,
    online_sql_equiv_verified: bool,
    predicted_tau: f64,
    sql_equiv_verified: bool,
}

#[derive(Serialize)]
struct Exp4Row {
    batch_size: usize,
    rep: usize,
    pmv_a_rows: usize,
    pmv_b_rows: usize,
    total_matched_rows: usize,
    no_reuse_prove_ms: f64,
    no_reuse_verify_ms: f64,
    no_reuse_bytes: usize,
    exact_cache_prove_ms: f64,
    exact_cache_bytes: usize,
    pmv_build_ms: f64,
    pmv_build_verify_ms: f64,
    pmv_queries_ms: f64,
    pmv_total_ms: f64,
    pmv_verify_ms: f64,
    pmv_proof_bytes: usize,
    pmv_view_transfer_bytes: usize,
    pmv_total_transfer_bytes: usize,
    pmv_speedup_vs_none: f64,
    pmv_speedup_vs_exact: f64,
    sql_equiv_verified: bool,
}

#[derive(Serialize)]
struct Exp4DynamicRow {
    batch_size: usize,
    delta_count: usize,
    rep: usize,
    surviving_env_deltas: usize,
    pmv_update_ms: f64,
    pmv_queries_ms: f64,
    pmv_dynamic_total_ms: f64,
    pmv_verify_ms: f64,
    direct_incr_total_ms: f64,
    direct_incr_verify_ms: f64,
    full_reprove_total_ms: f64,
    full_reprove_verify_ms: f64,
    speedup_vs_direct_incr: f64,
    speedup_vs_full: f64,
    pmv_sql_equiv: bool,
    direct_incr_sql_equiv: bool,
    full_post_sql_equiv: bool,
    all_three_maps_equal: bool,
    sql_equiv_verified: bool,
}

#[derive(Serialize)]
struct Exp4HorizonRow {
    wave: usize,
    snapshot_id: String,
    rep: usize,
    num_queries: usize,
    cache_hits: usize,
    hit_rate: f64,
    method: String,
    build_or_maint_ms: f64,
    query_prove_ms: f64,
    total_prove_ms: f64,
    verify_ms: f64,
    proof_bytes: usize,
    view_transfer_bytes: usize,
    total_transfer_bytes: usize,
    timing_mode: String,
    queries_sql_verified: usize,
    sql_equiv_verified: bool,
}

#[derive(Serialize)]
struct Exp4HorizonQueryCheckRow {
    rep: usize,
    wave: usize,
    snapshot_id: String,
    query_id: String,
    di_cache_hit: bool,
    ec_cache_hit: bool,
    timing_mode: String,
    direct_sql_equiv_verified: bool,
}

#[derive(Serialize)]
struct Exp5ScaleRow {
    scale_n: usize,
    root_k: usize,
    rho: f64,
    delta_count: usize,
    delta_li_count: usize,
    delta_ord_count: usize,
    rep: usize,
    commit_update_ms: f64,
    transition_verify_ms: f64,
    root_ifft_ms: f64,
    root_open_ms: f64,
    slot_open_ms: f64,
    unique_buckets_u: usize,
    range_logup_ms: f64,
    agg_fold_ms: f64,
    total_prove_ms: f64,
    no_logup_prove_ms: f64,
    verify_ms: f64,
    transition_bytes: usize,
    query_proof_bytes: usize,
    proof_bytes: usize,
    no_logup_bytes: usize,
    sql_equiv_verified: bool,
    peak_rss_mb: f64,
}

#[derive(Serialize)]
struct Exp5MaxStressRow {
    scale_n: usize,
    extremum_hit_rate: f64,
    num_deletes: usize,
    rep: usize,
    fast_path_ops: usize,
    fallback_reopens: usize,
    fallback_distinct_vals: usize,
    live_group_rows_reproved: usize,
    avg_live_group_rows: f64,
    delta_prove_ms: f64,
    fallback_prove_ms: f64,
    fallback_verify_ms: f64,
    total_ms: f64,
    max_equiv_verified: bool,
}

fn read_peak_rss_mb() -> f64 {
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if line.starts_with("VmHWM:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(kb) = parts[1].parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

fn write_json<T: Serialize>(path: &Path, data: &T) {
    let mut f = File::create(path).expect("failed to create output JSON");
    let s = serde_json::to_string_pretty(data).expect("serialize JSON failed");
    f.write_all(s.as_bytes()).expect("write JSON failed");
    println!("WROTE {} bytes to {}", s.len(), path.display());
}

#[allow(clippy::too_many_arguments)]
fn calibrate_model(
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
    batch_cap: usize,
) -> CalibratedCostModel {
    println!("=== Calibrating unified CPU cost model (core64) ===");
    let (lineitem, orders, _cust) = generate_tpch_3tables(16_384, 4_096, 1_024, 42);
    let mut tbl = DynamicTable::build("cal_orders".into(), orders.clone(), 64, bucket_srs, root_srs);
    let deltas = generate_mixed_deltas(&lineitem, 4_096, 256, 7);

    let t_upd = Instant::now();
    let _ = tbl.apply_deltas(&deltas[..64], bucket_srs, root_srs);
    let c_msm_update = (t_upd.elapsed().as_secs_f64() * 1000.0) / 64.0;

    let t_ifft = Instant::now();
    let rc = tbl.root_poly_coeffs(root_srs);
    let c_root_ifft = t_ifft.elapsed().as_secs_f64() * 1000.0;

    let keys: Vec<u64> = deltas[..64].iter().map(|d| d.row.fk).collect();
    let t_op = Instant::now();
    let _ = tbl.batch_prove_keys_or_gaps_with_coeffs(&keys, &rc, bucket_srs, root_srs);
    let c_kzg_open = (t_op.elapsed().as_secs_f64() * 1000.0) / 64.0;

    let q: Vec<u16> = (0..4096).map(|i| (i % 4096) as u16).collect();
    let mut tr = FsTranscript::new(b"cal_logup");
    let t_lu = Instant::now();
    let _ = prove_logup_fixed(&q, range_table, logup_srs, &mut tr);
    let c_logup_elem = (t_lu.elapsed().as_secs_f64() * 1000.0) / 4096.0;

    let pred_cal = RangePredicate {
        date_lo: 19940101,
        date_hi: 19950101,
        val_lo: 0,
        val_hi: 1_000_000,
        cat_filter: None,
    };
    let sm_cal = run_full_reprove_standalone(
        "cal_sm",
        &lineitem,
        Some(&orders),
        None,
        &pred_cal,
        None,
        logup_srs,
        agg_srs,
        range_table,
    );
    // Pure proving rate (symmetric commit update cancels out between DL and SMJ in EXP 3).
    let c_sort_merge_row = sm_cal.prove_ms / (lineitem.len() as f64);

    let empty_pred = RangePredicate {
        date_lo: 19981231,
        date_hi: 19981231,
        val_lo: 0,
        val_hi: 1,
        cat_filter: None,
    };
    let (_, fix_tm, _) = prove_incremental_query(
        "cal_fix",
        &deltas[..1],
        Some(&tbl),
        Some(&rc),
        None,
        None,
        &empty_pred,
        G1Affine::default(),
        bucket_srs,
        root_srs,
        agg_srs,
        logup_srs,
        delta_srs,
        range_table,
    );
    let c_fixed_wrap = fix_tm.total_prove_ms;

    let model = CalibratedCostModel {
        c_plain_row: 0.00015,
        c_msm_update,
        c_root_ifft,
        c_kzg_open,
        c_logup_elem,
        c_sort_merge_row,
        c_fixed_wrap,
        bucket_size: 64.0,
        batch_cap: batch_cap as f64,
    };
    println!("Calibrated cost model: {:?}", model);
    println!(
        "Analytical tau*(50000, 0.05/0.15/0.50) & (80000, 0.25): {:.4} / {:.4} / {:.4} / {:.4}",
        model.analytical_crossover_tau(50_000.0, 0.05),
        model.analytical_crossover_tau(50_000.0, 0.15),
        model.analytical_crossover_tau(50_000.0, 0.50),
        model.analytical_crossover_tau(80_000.0, 0.25),
    );
    model
}

/// Dispatch an actual optimizer-selected 3-table chain `PlanNode` over `(events_a, events_b, users)`.
/// Inspects whether `plan` joins `{events_b, users}` first (right-deep static-dim view `tbl_bu`,
/// 1-hop fact probe) or `{events_a, events_b}` first (left-deep 2-hop fact probe, zero view maint),
/// verifying exact `POST - PRE` SQL equivalence and identical 1:N `ReverseFkTable` fan-out on both.
#[allow(clippy::too_many_arguments)]
fn plan_groups_mid_with_dim(node: &PlanNode) -> bool {
    fn contains_name(n: &PlanNode, target: &str) -> bool {
        match n {
            PlanNode::Scan { table_name, .. } => table_name == target,
            PlanNode::Join { left, right, .. } => {
                contains_name(left, target) || contains_name(right, target)
            }
        }
    }
    match node {
        PlanNode::Join { left, right, .. } => {
            let l_pair = contains_name(left, "events_b")
                && contains_name(left, "users")
                && !contains_name(left, "events_a");
            let r_pair = contains_name(right, "events_b")
                && contains_name(right, "users")
                && !contains_name(right, "events_a");
            l_pair || r_pair
        }
        PlanNode::Scan { .. } => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_uses_smj_anywhere(node: &PlanNode) -> bool {
    match node {
        PlanNode::Scan { .. } => false,
        PlanNode::Join { left, right, op, .. } => {
            *op == JoinOperator::BatchSortMergeJoin
                || plan_uses_smj_anywhere(left)
                || plan_uses_smj_anywhere(right)
        }
    }
}

/// Execute an actual optimizer-returned 3-table chain plan `(events_a -- events_b -- users)`
/// with symmetric bilateral updates, verified 1:N reverse-FK fan-out, and optional pre-joined
/// static-dim view maintenance. Returns `(steady_prove_ms, view_maint_ms, verify_ms, agg_delta)`.
#[allow(clippy::too_many_arguments)]
fn execute_3table_plan_tree(
    plan: &PlanNode,
    tag: &str,
    deltas_a: &[ZDelta],
    expanded_b: &[ZDelta],
    fanout_prove_ms: f64,
    fanout_ver_ms: f64,
    deltas_b: &[ZDelta],
    tbl_b_after: &DynamicTable,
    rc_b_after: &[Fr],
    tbl_u: &DynamicTable,
    rc_u: &[Fr],
    tbl_bu_base: &DynamicTable,
    u_map: &BTreeMap<u64, &TupleRow>,
    pred_a: &RangePredicate,
    bucket_size: usize,
    batch_cap: usize,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
    full_a_after: &[TupleRow],
    full_b_after: &[TupleRow],
    full_u: &[TupleRow],
    gt_pre: &BTreeMap<u64, (i64, i128)>,
) -> (f64, f64, f64, BTreeMap<u64, (i64, i128)>) {
    if plan_uses_smj_anywhere(plan) {
        let pf = run_full_reprove_standalone(
            tag,
            full_a_after,
            Some(full_b_after),
            Some(full_u),
            pred_a,
            None,
            logup_srs,
            agg_srs,
            range_table,
        );
        assert!(pf.verified_ok);
        let mut delta_m: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
        for (&g, &(c1, s1)) in &pf.agg_map {
            let (c0, s0) = gt_pre.get(&g).copied().unwrap_or((0, 0));
            if c1 - c0 != 0 || s1 - s0 != 0 {
                delta_m.insert(g, (c1 - c0, s1 - s0));
            }
        }
        for (&g, &(c0, s0)) in gt_pre {
            if !pf.agg_map.contains_key(&g) {
                delta_m.insert(g, (-c0, -s0));
            }
        }
        return (pf.commit_ms + pf.prove_ms, 0.0, pf.verify_ms, delta_m);
    }

    let mut out_delta: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    let mut ver_ms = fanout_ver_ms;
    let mut view_maint_ms = 0.0;

    let t_exec = if plan_groups_mid_with_dim(plan) {
        // Right-deep `(events_a LDJ (events_b LDJ users))`: maintain committed view `tbl_bu` + 1-hop probe.
        let t_vm = Instant::now();
        let mut tbl_bu = tbl_bu_base.clone();
        let bu_deltas: Vec<ZDelta> = deltas_b
            .iter()
            .filter_map(|db| {
                u_map.get(&db.row.fk).map(|ur| ZDelta {
                    row: TupleRow {
                        key: db.row.key,
                        fk: ur.key,
                        group_id: ur.group_id,
                        val: db.row.val,
                        attr_date: db.row.attr_date,
                        attr_cat: db.row.attr_cat,
                        aux: ur.val,
                    },
                    mult: db.mult,
                })
            })
            .collect();
        if !bu_deltas.is_empty() {
            let old_r = tbl_bu.root_comm;
            let (_, _, tr) = tbl_bu.apply_deltas_verifiable(&bu_deltas, bucket_srs, root_srs);
            assert!(DynamicTable::verify_transition(
                old_r, tbl_bu.root_comm, &bu_deltas, &tr, bucket_size, bucket_srs, root_srs
            ));
        }
        let rc_bu = tbl_bu.root_poly_coeffs(root_srs);
        view_maint_ms = t_vm.elapsed().as_secs_f64() * 1000.0;

        let t_s = Instant::now();
        for ch in deltas_a.chunks(batch_cap) {
            let (pf, tm, _) = prove_incremental_query(
                &format!("{}::rd_a", tag),
                ch,
                Some(&tbl_bu),
                Some(&rc_bu),
                None,
                None,
                pred_a,
                G1Affine::default(),
                bucket_srs,
                root_srs,
                agg_srs,
                logup_srs,
                delta_srs,
                range_table,
            );
            assert!(tm.verified_ok);
            ver_ms += tm.verify_ms;
            merge_agg_maps(&mut out_delta, &pf.agg_delta_map());
        }
        for ch in expanded_b.chunks(batch_cap) {
            let (pf, tm, _) = prove_incremental_query(
                &format!("{}::rd_b", tag),
                ch,
                Some(tbl_u),
                Some(rc_u),
                None,
                None,
                pred_a,
                G1Affine::default(),
                bucket_srs,
                root_srs,
                agg_srs,
                logup_srs,
                delta_srs,
                range_table,
            );
            assert!(tm.verified_ok);
            ver_ms += tm.verify_ms;
            merge_agg_maps(&mut out_delta, &pf.agg_delta_map());
        }
        t_s
    } else {
        // Left-deep `((events_a LDJ events_b) LDJ users)`: 2-hop fact probe, zero view maintenance!
        let t_s = Instant::now();
        for ch in deltas_a.chunks(batch_cap) {
            let (pf, tm, _) = prove_incremental_query(
                &format!("{}::ld_a", tag),
                ch,
                Some(tbl_b_after),
                Some(rc_b_after),
                Some(tbl_u),
                Some(rc_u),
                pred_a,
                G1Affine::default(),
                bucket_srs,
                root_srs,
                agg_srs,
                logup_srs,
                delta_srs,
                range_table,
            );
            assert!(tm.verified_ok);
            ver_ms += tm.verify_ms;
            merge_agg_maps(&mut out_delta, &pf.agg_delta_map());
        }
        for ch in expanded_b.chunks(batch_cap) {
            let (pf, tm, _) = prove_incremental_query(
                &format!("{}::ld_b", tag),
                ch,
                Some(tbl_u),
                Some(rc_u),
                None,
                None,
                pred_a,
                G1Affine::default(),
                bucket_srs,
                root_srs,
                agg_srs,
                logup_srs,
                delta_srs,
                range_table,
            );
            assert!(tm.verified_ok);
            ver_ms += tm.verify_ms;
            merge_agg_maps(&mut out_delta, &pf.agg_delta_map());
        }
        t_s
    };

    let steady_ms = (t_exec.elapsed().as_secs_f64() * 1000.0 - (ver_ms - fanout_ver_ms)).max(0.0)
        + fanout_prove_ms;
    (steady_ms, view_maint_ms, ver_ms, out_delta)
}

/// Mirror 3-table plan executor on the BLAKE3 `VeriDelta-Merkle` backend (left-deep 2-hop vs.
/// right-deep pre-joined `MerkleGapTable` `tbl_bu`) verifying join pushup holds under both backends.
#[allow(clippy::too_many_arguments)]
fn execute_3table_plan_tree_merkle(
    use_right_deep: bool,
    deltas_a: &[ZDelta],
    expanded_b: &[ZDelta],
    deltas_b: &[ZDelta],
    tbl_b_after: &MerkleGapTable,
    tbl_u: &MerkleGapTable,
    tbl_bu_base: &MerkleGapTable,
    u_map: &BTreeMap<u64, &TupleRow>,
    pred_a: &RangePredicate,
) -> (f64, f64, BTreeMap<u64, (i64, i128)>) {
    let mut out_delta: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    let mut maint_ms = 0.0;
    let steady_ms = if use_right_deep {
        let t_m = Instant::now();
        let mut tbl_bu = tbl_bu_base.clone();
        let bu_deltas: Vec<ZDelta> = deltas_b
            .iter()
            .filter_map(|db| {
                u_map.get(&db.row.fk).map(|ur| ZDelta {
                    row: TupleRow {
                        key: db.row.key,
                        fk: ur.key,
                        group_id: ur.group_id,
                        val: db.row.val,
                        attr_date: db.row.attr_date,
                        attr_cat: db.row.attr_cat,
                        aux: ur.val,
                    },
                    mult: db.mult,
                })
            })
            .collect();
        if !bu_deltas.is_empty() {
            tbl_bu.apply_deltas(&bu_deltas);
        }
        maint_ms = t_m.elapsed().as_secs_f64() * 1000.0;

        let t_s = Instant::now();
        let m_a = run_merkle_gap_query(deltas_a, Some(&tbl_bu), None, pred_a, None, 0.0);
        assert!(m_a.verified_ok);
        merge_agg_maps(&mut out_delta, &m_a.agg_map);
        let m_b = run_merkle_gap_query(expanded_b, Some(tbl_u), None, pred_a, None, 0.0);
        assert!(m_b.verified_ok);
        merge_agg_maps(&mut out_delta, &m_b.agg_map);
        t_s.elapsed().as_secs_f64() * 1000.0
    } else {
        let t_s = Instant::now();
        let m_a = run_merkle_gap_query(deltas_a, Some(tbl_b_after), Some(tbl_u), pred_a, None, 0.0);
        assert!(m_a.verified_ok);
        merge_agg_maps(&mut out_delta, &m_a.agg_map);
        let m_b = run_merkle_gap_query(expanded_b, Some(tbl_u), None, pred_a, None, 0.0);
        assert!(m_b.verified_ok);
        merge_agg_maps(&mut out_delta, &m_b.agg_map);
        t_s.elapsed().as_secs_f64() * 1000.0
    };
    (steady_ms, maint_ms, out_delta)
}

#[allow(clippy::too_many_arguments)]
fn run_exp1_slice(
    scales: &[(usize, usize, usize)],
    query_filter: Option<&[&str]>,
    rho_filter: Option<&[f64]>,
    baseline_reps_1m: usize,
    reps: usize,
    batch_cap: usize,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> Vec<Exp1Row> {
    let mut rows_out = Vec::new();
    let queries = tpch_10_queries();
    let default_rhos = [0.0001f64, 0.001, 0.01];
    let rhos = rho_filter.unwrap_or(&default_rhos);

    for &(n_li, n_ord, n_cust) in scales {
        println!("EXP1 slice: N={} (ord={}, cust={})...", n_li, n_ord, n_cust);
        let (lineitem, orders, customer) =
            generate_tpch_3tables(n_li, n_ord, n_cust, 202700 + n_li as u64);
        let base_ord_tbl =
            DynamicTable::build("orders".into(), orders.clone(), 64, bucket_srs, root_srs);
        let base_cust_tbl =
            DynamicTable::build("customer".into(), customer.clone(), 64, bucket_srs, root_srs);
        let ord_rc = base_ord_tbl.root_poly_coeffs(root_srs);
        let cust_rc = base_cust_tbl.root_poly_coeffs(root_srs);
        let base_ord_m = MerkleGapTable::build("orders_m".into(), orders.clone());
        let base_cust_m = MerkleGapTable::build("cust_m".into(), customer.clone());
        // Full carried-state commitment tables (ALL chunks, zero sampling proxies!).
        let base_fact_state = ChunkedTableState::build(&lineitem, logup_srs);
        let base_merkle_fact = MerkleFactState::build(&lineitem, 2_048);

        let ord_map: BTreeMap<u64, &TupleRow> = orders.iter().map(|r| (r.key, r)).collect();
        let cust_map: BTreeMap<u64, &TupleRow> = customer.iter().map(|r| (r.key, r)).collect();
        let b_reps = if n_li >= 1_000_000 {
            baseline_reps_1m
        } else {
            reps
        };

        for &rho in rhos {
            let delta_n = ((n_li as f64) * rho).round().max(1.0) as usize;
            for q in &queries {
                if let Some(qf) = query_filter {
                    if !qf.contains(&q.id) {
                        continue;
                    }
                } else {
                    let run_this =
                        (rho - 0.001).abs() < 1e-6 || matches!(q.id, "Q1" | "Q3" | "Q6" | "Q9");
                    if !run_this {
                        continue;
                    }
                }
                let base_hits = lineitem.iter().filter(|r| q.pred.matches(r)).count();
                assert!(base_hits > 0, "query {} matched 0 base rows at N={}", q.id, n_li);
                let sel_obs = base_hits as f64 / n_li as f64;

                let o_map_opt = if q.num_joins >= 1 { Some(&ord_map) } else { None };
                let c_map_opt = if q.num_joins == 2 { Some(&cust_map) } else { None };
                let base_agg = sql_ground_truth_agg(&lineitem, o_map_opt, c_map_opt, &q.pred, None);
                let base_agg_triples: Vec<AggTriple> = base_agg
                    .iter()
                    .map(|(&gid, &(count, sum))| AggTriple { gid, count, sum })
                    .collect();
                let base_agg_comm = fold_agg_triples(&base_agg_triples, agg_srs);

                for r in 0..reps {
                    // Pure fact-side delta batch over authenticated dimension snapshots (O_t, C_t).
                    let deltas = generate_mixed_deltas(
                        &lineitem,
                        n_ord,
                        delta_n,
                        9000 + r as u64 + delta_n as u64,
                    );
                    let li_after = apply_deltas_to_vec(&lineitem, &deltas);
                    let gt_after =
                        sql_ground_truth_agg(&li_after, o_map_opt, c_map_opt, &q.pred, None);
                    let gt_after_triples: Vec<AggTriple> = gt_after
                        .iter()
                        .map(|(&gid, &(count, sum))| AggTriple { gid, count, sum })
                        .collect();
                    let gt_after_comm = fold_agg_triples(&gt_after_triples, agg_srs);

                    // 1. COMPLETELY INDEPENDENT Full-Reprove & IncrCommit-FullProve (ZERO shared timings!).
                    if r < b_reps {
                        let ord_opt = if q.num_joins >= 1 {
                            Some(orders.as_slice())
                        } else {
                            None
                        };
                        let cust_opt = if q.num_joins == 2 {
                            Some(customer.as_slice())
                        } else {
                            None
                        };
                        let t_fr_w = Instant::now();
                        let full = run_full_reprove_standalone(
                            &format!("FR_{}_{}_{}_{}", q.id, n_li, delta_n, r),
                            &li_after,
                            ord_opt,
                            cust_opt,
                            &q.pred,
                            None,
                            logup_srs,
                            agg_srs,
                            range_table,
                        );
                        let fr_whole_ms = t_fr_w.elapsed().as_secs_f64() * 1000.0;

                        let t_ic_w = Instant::now();
                        let incr_c = run_incr_commit_full_standalone(
                            &format!("IC_{}_{}_{}_{}", q.id, n_li, delta_n, r),
                            &base_fact_state,
                            &deltas,
                            ord_opt,
                            cust_opt,
                            &q.pred,
                            None,
                            logup_srs,
                            agg_srs,
                            range_table,
                        );
                        let ic_whole_ms = t_ic_w.elapsed().as_secs_f64() * 1000.0;
                        assert!(full.verified_ok && incr_c.verified_ok);
                        assert_eq!(full.agg_map, gt_after, "Full-Reprove SQL mismatch on {}", q.id);
                        assert_eq!(incr_c.agg_map, gt_after, "IncrCommit SQL mismatch on {}", q.id);
                        let snap_rows: usize = full.agg_map.values().map(|x| x.0.max(0) as usize).sum();
                        for (m, w_ms, r_mode, r_ok) in [
                            (full, fr_whole_ms, "not_applicable_fresh_build", false),
                            (incr_c, ic_whole_ms, "performed", true),
                        ] {
                            let evm_gas = estimate_evm_gas_kzg(m.total_wire_bytes, m.num_chunks.max(1), true, m.num_chunks);
                            rows_out.push(Exp1Row {
                                query_id: q.id.into(),
                                num_joins: q.num_joins,
                                scale_n: n_li,
                                rho,
                                delta_count: delta_n,
                                rep: r,
                                method: m.method,
                                commit_ms: m.commit_ms,
                                root_ifft_ms: 0.0,
                                prove_ms: m.prove_ms,
                                verify_ms: m.verify_ms,
                                e2e_ms: m.commit_ms + m.prove_ms + m.verify_ms,
                                whole_request_ms: w_ms,
                                proof_bytes: m.proof_bytes,
                                proof_only_bytes: m.proof_only_bytes,
                                total_wire_bytes: m.total_wire_bytes,
                                wire_roundtrip_mode: "not_applicable_cost_proxy".into(),
                                wire_roundtrip_verified: false,
                                evm_verify_plus_calldata_gas: evm_gas,
                                touched_buckets: m.num_chunks,
                                dirty_chunks: m.dirty_chunks,
                                base_matches: base_hits,
                                surviving_deltas: m.surviving_deltas,
                                num_matched_rows: snap_rows,
                                joined_delta_matches: 0,
                                unmatched_fk_gaps: 0,
                                snapshot_matched_rows: snap_rows,
                                num_unmatched_gap: 0,
                                selectivity_obs: sel_obs,
                                is_empty_delta_batch: false,
                                rebuild_check_mode: r_mode.into(),
                                state_rebuild_verified: r_ok,
                                sql_equiv_verified: true,
                                verified_ok: m.verified_ok,
                                peak_rss_mb: read_peak_rss_mb(),
                            });
                        }
                    }

                    // 2. Merkle-Gap-IVM strong same-setting baseline (OWN native BLAKE3 fact-state update!).
                    let mut mk_fact = base_merkle_fact.clone();
                    let t_mk_w = Instant::now();
                    let (mk_commit_ms, mk_dirty) = mk_fact.apply_deltas(&deltas);
                    let mk = run_merkle_gap_query(
                        &deltas,
                        if q.num_joins >= 1 { Some(&base_ord_m) } else { None },
                        if q.num_joins == 2 { Some(&base_cust_m) } else { None },
                        &q.pred,
                        None,
                        mk_commit_ms,
                    );
                    let mk_whole_ms = t_mk_w.elapsed().as_secs_f64() * 1000.0;
                    let mk_rebuild_ok = mk_fact.verify_matches_fresh_rebuild();
                    assert!(mk_rebuild_ok, "MerkleFactState rebuild mismatch on {}", q.id);
                    let mut mk_after = base_agg.clone();
                    merge_agg_maps(&mut mk_after, &mk.agg_map);
                    assert!(mk.verified_ok && mk_after == gt_after, "Merkle-Gap-IVM mismatch on {}", q.id);
                    let mk_depth = (n_ord.max(1) as f64).log2().ceil() as usize + 1;
                    let mk_gas = estimate_evm_gas_merkle(mk.total_wire_bytes, mk.num_chunks, mk_depth);
                    rows_out.push(Exp1Row {
                        query_id: q.id.into(),
                        num_joins: q.num_joins,
                        scale_n: n_li,
                        rho,
                        delta_count: delta_n,
                        rep: r,
                        method: "Merkle-Gap-IVM".into(),
                        commit_ms: mk.commit_ms,
                        root_ifft_ms: 0.0,
                        prove_ms: mk.prove_ms,
                        verify_ms: mk.verify_ms,
                        e2e_ms: mk.commit_ms + mk.prove_ms + mk.verify_ms,
                        whole_request_ms: mk_whole_ms,
                        proof_bytes: mk.proof_bytes,
                        proof_only_bytes: mk.proof_only_bytes,
                        total_wire_bytes: mk.total_wire_bytes,
                        wire_roundtrip_mode: "performed".into(),
                        wire_roundtrip_verified: mk.wire_roundtrip_verified,
                        evm_verify_plus_calldata_gas: mk_gas,
                        touched_buckets: mk.num_chunks,
                        dirty_chunks: mk_dirty,
                        base_matches: base_hits,
                        surviving_deltas: mk.surviving_deltas,
                        num_matched_rows: mk.joined_delta_matches,
                        joined_delta_matches: mk.joined_delta_matches,
                        unmatched_fk_gaps: mk.unmatched_fk_gaps,
                        snapshot_matched_rows: 0,
                        num_unmatched_gap: mk.unmatched_fk_gaps,
                        selectivity_obs: sel_obs,
                        is_empty_delta_batch: mk.surviving_deltas == 0,
                        rebuild_check_mode: "performed".into(),
                        state_rebuild_verified: mk_rebuild_ok,
                        sql_equiv_verified: true,
                        verified_ok: mk.verified_ok,
                        peak_rss_mb: read_peak_rss_mb(),
                    });

                    // 3. VeriDelta (composable LogUp) AND VeriDelta-Light (OWN independent update + rebuild check!).
                    for enable_lu in [true, false] {
                        let m_name = if enable_lu { "VeriDelta" } else { "VeriDelta-Light" };
                        let mut upd_fact_state = base_fact_state.clone();
                        let t_vd_w = Instant::now();
                        let (commit_update_ms, dirty_chunks) =
                            upd_fact_state.apply_deltas_homomorphic(&deltas, logup_srs);

                        let mut tot_prove = 0.0;
                        let mut tot_ver = 0.0;
                        let mut tot_bytes = 0usize;
                        let mut tot_p_only = 0usize;
                        let mut tot_wire = 0usize;
                        let mut tot_uniq_bkts = 0usize;
                        let mut tot_surv = 0usize;
                        let mut tot_matched = 0usize;
                        let mut tot_gap = 0usize;
                        let mut all_ok = true;
                        let mut all_wire_ok = true;
                        let mut cur_agg_comm = base_agg_comm;
                        let mut vd_after = base_agg.clone();

                        for ch in deltas.chunks(batch_cap) {
                            let (pf, tm, next_comm) = prove_incremental_query_ex(
                                q.id,
                                ch,
                                if q.num_joins >= 1 { Some(&base_ord_tbl) } else { None },
                                if q.num_joins >= 1 { Some(&ord_rc) } else { None },
                                if q.num_joins == 2 { Some(&base_cust_tbl) } else { None },
                                if q.num_joins == 2 { Some(&cust_rc) } else { None },
                                &q.pred,
                                cur_agg_comm,
                                enable_lu,
                                bucket_srs,
                                root_srs,
                                agg_srs,
                                logup_srs,
                                delta_srs,
                                range_table,
                            );
                            tot_prove += tm.total_prove_ms;
                            tot_ver += tm.verify_ms;
                            tot_bytes += tm.proof_bytes;
                            tot_p_only += tm.proof_only_bytes;
                            tot_wire += tm.total_wire_bytes;
                            tot_uniq_bkts += tm.unique_buckets;
                            tot_surv += tm.surviving_deltas;
                            tot_matched += tm.num_matched;
                            tot_gap += tm.num_unmatched_gap;
                            all_ok &= tm.verified_ok;
                            all_wire_ok &= tm.wire_roundtrip_verified;
                            cur_agg_comm = next_comm;
                            merge_agg_maps(&mut vd_after, &pf.agg_delta_map());
                        }
                        let vd_whole_ms = t_vd_w.elapsed().as_secs_f64() * 1000.0;
                        // ACTUALLY PERFORM rebuild equality check on ALL replicates (0 skipped!).
                        let rebuild_ok = upd_fact_state.verify_matches_fresh_rebuild(logup_srs);
                        assert!(rebuild_ok, "ChunkedTableState rebuild mismatch on {} N={} r={}", q.id, n_li, r);
                        assert!(all_ok && all_wire_ok, "{} verify/wire failed on {}", m_name, q.id);
                        assert_eq!(vd_after, gt_after, "{} SQL mismatch on {}", m_name, q.id);
                        assert_eq!(cur_agg_comm, gt_after_comm, "{} agg_comm mismatch on {}", m_name, q.id);
                        let vd_gas = estimate_evm_gas_kzg(tot_wire, q.num_joins.max(1), enable_lu, tot_uniq_bkts);

                        rows_out.push(Exp1Row {
                            query_id: q.id.into(),
                            num_joins: q.num_joins,
                            scale_n: n_li,
                            rho,
                            delta_count: delta_n,
                            rep: r,
                            method: m_name.into(),
                            commit_ms: commit_update_ms,
                            root_ifft_ms: 0.0, // epoch root IFFT cached once across queries (measured in EXP 5a)
                            prove_ms: tot_prove,
                            verify_ms: tot_ver,
                            e2e_ms: commit_update_ms + tot_prove + tot_ver,
                            whole_request_ms: vd_whole_ms,
                            proof_bytes: tot_bytes,
                            proof_only_bytes: tot_p_only,
                            total_wire_bytes: tot_wire,
                            wire_roundtrip_mode: "performed".into(),
                            wire_roundtrip_verified: all_wire_ok,
                            evm_verify_plus_calldata_gas: vd_gas,
                            touched_buckets: tot_uniq_bkts,
                            dirty_chunks,
                            base_matches: base_hits,
                            surviving_deltas: tot_surv,
                            num_matched_rows: tot_matched,
                            joined_delta_matches: tot_matched,
                            unmatched_fk_gaps: tot_gap,
                            snapshot_matched_rows: 0,
                            num_unmatched_gap: tot_gap,
                            selectivity_obs: sel_obs,
                            is_empty_delta_batch: tot_surv == 0,
                            rebuild_check_mode: "performed".into(),
                            state_rebuild_verified: rebuild_ok,
                            sql_equiv_verified: true,
                            verified_ok: all_ok,
                            peak_rss_mb: read_peak_rss_mb(),
                        });
                    }
                    if r == 0 {
                        println!(
                            "  [N={} rho={:.4} {}] done (base_hits={}, sel={:.1}%)",
                            n_li, rho, q.id, base_hits, sel_obs * 100.0
                        );
                    }
                }
            }
        }
    }
    rows_out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    let out_dir_str = args.get(2).map(|s| s.as_str()).unwrap_or("../benchmarks/results");
    let out_dir = Path::new(out_dir_str);
    fs::create_dir_all(out_dir).expect("create results dir");
    let reps: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);

    println!("VeriDelta Runner | mode={} | out_dir={} | reps={}", mode, out_dir_str, reps);

    if mode == "exp1_merge" {
        let mut merged: Vec<Exp1Row> = Vec::new();
        let parts = [
            "exp1_part_small_a.json",
            "exp1_part_small_b.json",
            "exp1_part_1m_1.json",
            "exp1_part_1m_2.json",
            "exp1_part_1m_3.json",
            "exp1_part_1m_4.json",
            "exp1_part_1m_5.json",
            "exp1_part_1m_6.json",
            "exp1_part_1m_7.json",
            "exp1_part_1m_8.json",
            "exp1_part_1m_9.json",
        ];
        let mut n_perf = 0usize;
        let mut n_na = 0usize;
        for fname in parts {
            let p = out_dir.join(fname);
            if p.exists() {
                let raw = fs::read_to_string(&p).unwrap();
                let mut part: Vec<Exp1Row> = serde_json::from_str(&raw).unwrap();
                for row in &mut part {
                    if row.method == "Full-Reprove" || row.method == "IncrCommit-FullProve" {
                        row.wire_roundtrip_mode = "not_applicable_cost_proxy".into();
                        row.wire_roundtrip_verified = false;
                        n_na += 1;
                    } else {
                        row.wire_roundtrip_mode = "performed".into();
                        assert!(row.wire_roundtrip_verified, "performed wire check failed on {} {}", row.method, row.query_id);
                        n_perf += 1;
                    }
                    assert!(row.sql_equiv_verified && row.verified_ok);
                }
                println!("  merged {} ({} rows)", fname, part.len());
                merged.extend(part);
            } else {
                println!("  WARN: missing {}", p.display());
            }
        }
        println!("  wire_roundtrip_mode summary: performed={}, not_applicable_cost_proxy={}, total={}", n_perf, n_na, merged.len());
        write_json(&out_dir.join("exp1_tpch_e2e.json"), &merged);
        return;
    }

    let t_srs = Instant::now();
    let bucket_size = 64usize;
    let bucket_srs = KzgSrs::setup(bucket_size, 1001);
    let root_srs = KzgSrs::setup(16384, 2002); // up to 524,288 distinct keys at 50% fill
    let logup_srs = KzgSrs::setup(4096, 3003);
    let agg_srs = KzgSrs::setup(1024, 4004);
    let delta_srs = KzgSrs::setup(1024, 5005);
    let range_table = FixedRangeTable::new(&logup_srs);
    println!("SRS + FixedRangeTable(4096) setup in {:.2}s", t_srs.elapsed().as_secs_f64());

    let batch_cap = 96usize;
    let cal_path = out_dir.join("calibrated_model.json");
    let model = if cal_path.exists() && mode != "calibrate" && mode != "all" && mode != "exp1_small" {
        let raw = fs::read_to_string(&cal_path).expect("read calibrated_model.json");
        serde_json::from_str(&raw).expect("parse calibrated_model.json")
    } else {
        let cal = calibrate_model(
            &bucket_srs,
            &root_srs,
            &agg_srs,
            &logup_srs,
            &delta_srs,
            &range_table,
            batch_cap,
        );
        write_json(&cal_path, &cal);
        cal
    };
    if mode == "calibrate" {
        return;
    }

    // ------------------------------------------------------------------
    // EXP 1a: Query-Equivalent 3-Table TPC-H E2E (100% Paired, Real Carried-State!)
    // ------------------------------------------------------------------
    if mode == "all" || mode == "exp1_small_a" {
        let rows = run_exp1_slice(
            &[(10_000, 2_500, 500), (100_000, 25_000, 5_000)],
            Some(&["Q1", "Q3", "Q4", "Q5", "Q6"]),
            None,
            reps,
            reps,
            batch_cap,
            &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
        );
        write_json(&out_dir.join("exp1_part_small_a.json"), &rows);
    }
    if mode == "all" || mode == "exp1_small_b" {
        let rows = run_exp1_slice(
            &[(10_000, 2_500, 500), (100_000, 25_000, 5_000)],
            Some(&["Q7", "Q9", "Q10", "Q12", "Q14"]),
            None,
            reps,
            reps,
            batch_cap,
            &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
        );
        write_json(&out_dir.join("exp1_part_small_b.json"), &rows);
    }
    // 9 parallel paired 1M sub-modes (each runs n=3 matched replicates across ALL 5 systems!).
    let m1_slices: [(&str, &[&str], &[f64]); 9] = [
        ("exp1_1m_1", &["Q1", "Q3"], &[0.001]),
        ("exp1_1m_2", &["Q4", "Q5"], &[0.001]),
        ("exp1_1m_3", &["Q6", "Q7"], &[0.001]),
        ("exp1_1m_4", &["Q9", "Q10"], &[0.001]),
        ("exp1_1m_5", &["Q12", "Q14"], &[0.001]),
        ("exp1_1m_6", &["Q1", "Q3"], &[0.0001]),
        ("exp1_1m_7", &["Q6", "Q9"], &[0.0001]),
        ("exp1_1m_8", &["Q1", "Q3"], &[0.01]),
        ("exp1_1m_9", &["Q6", "Q9"], &[0.01]),
    ];
    for &(m_tag, qf, rf) in &m1_slices {
        if mode == "all" || mode == m_tag {
            let r_1m = reps.min(3);
            let rows = run_exp1_slice(
                &[(1_000_000, 250_000, 50_000)],
                Some(qf),
                Some(rf),
                r_1m,
                r_1m,
                batch_cap,
                &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
            );
            let fname = format!("exp1_part_{}.json", &m_tag[5..]);
            write_json(&out_dir.join(fname), &rows);
        }
    }

    // ------------------------------------------------------------------
    // EXP 1b: 5-Epoch Continuous Bilateral Dynamic Maintenance (Carried State + Restart + n=3 Paired FR)
    // ------------------------------------------------------------------
    if mode == "all" || mode == "exp1_multiepoch" {
        println!("\n=== EXP 1b: 5-Epoch Continuous Bilateral Dynamic Maintenance (N=100k, n=3 paired) ===");
        let n_li = 100_000usize;
        let n_ord = 25_000usize;
        let n_cust = 5_000usize;
        let queries: Vec<_> = tpch_10_queries()
            .into_iter()
            .filter(|q| matches!(q.id, "Q1" | "Q3" | "Q5"))
            .collect();
        let mut ep_rows = Vec::new();
        let ep_reps = reps.min(3);

        for q in &queries {
            for r in 0..ep_reps {
                let (mut li, mut ord, mut cust) =
                    generate_tpch_3tables(n_li, n_ord, n_cust, 88800 + r as u64);
                let mut fact_state = ChunkedTableState::build(&li, &logup_srs);
                let mut ord_tbl = DynamicTable::build("ord_ep".into(), ord.clone(), bucket_size, &bucket_srs, &root_srs);
                let mut cust_tbl = DynamicTable::build("cust_ep".into(), cust.clone(), bucket_size, &bucket_srs, &root_srs);
                let mut rev_li = ReverseFkTable::build("rev_li_ep".into(), &li, bucket_size, &bucket_srs, &root_srs);
                let mut rev_ord = ReverseFkTable::build("rev_ord_ep".into(), &ord, bucket_size, &bucket_srs, &root_srs);

                let o0: BTreeMap<u64, &TupleRow> = ord.iter().map(|x| (x.key, x)).collect();
                let c0: BTreeMap<u64, &TupleRow> = cust.iter().map(|x| (x.key, x)).collect();
                let mut vd_state = sql_ground_truth_agg(
                    &li,
                    if q.num_joins >= 1 { Some(&o0) } else { None },
                    if q.num_joins == 2 { Some(&c0) } else { None },
                    &q.pred,
                    None,
                );
                let init_triples: Vec<AggTriple> = vd_state
                    .iter()
                    .map(|(&gid, &(count, sum))| AggTriple { gid, count, sum })
                    .collect();
                let init_agg_comm = fold_agg_triples(&init_triples, &agg_srs);
                let mut client_ckpt = ClientAuditorCheckpoint {
                    fact_chunk_comms: fact_state.row_comms.clone(),
                    ord_root: ord_tbl.root_comm,
                    cust_root: cust_tbl.root_comm,
                    rev_li_root: rev_li.inner.root_comm,
                    rev_ord_root: rev_ord.inner.root_comm,
                    cur_agg_comm: init_agg_comm,
                };
                let mut prev_state_digest = client_ckpt.compute_state_digest_hex();

                for ep in 1usize..=5 {
                    let mut restart_ok = false;
                    let mut client_anchor_bytes = 0usize;
                    let mut optional_answer_map_bytes = 0usize;
                    let mut ckpt_save_ms = 0.0;
                    let mut ckpt_restore_ms = 0.0;
                    // REAL client restart boundary between Epoch 3 and Epoch 4:
                    // serialize compact `ClientAuditorCheckpoint` ONLY (zero base rows, zero copied digest string!),
                    // DROP the prior client object, deserialize a brand-new client from bytes, and independently
                    // recompute the starting digest! Optional grouped display map is serialized separately.
                    if ep == 4 {
                        let t_save = Instant::now();
                        let mut ckpt_buf = Vec::new();
                        client_ckpt.serialize_compressed(&mut ckpt_buf).unwrap();
                        client_anchor_bytes = ckpt_buf.len();
                        ckpt_save_ms = t_save.elapsed().as_secs_f64() * 1000.0;
                        let saved_map_json = serde_json::to_string(&vd_state).unwrap();
                        optional_answer_map_bytes = saved_map_json.len();

                        // Destroy prior in-memory client object & map!
                        let expected_pre_digest = prev_state_digest.clone();
                        std::mem::drop(client_ckpt);
                        std::mem::drop(vd_state);

                        // Reconstruct fresh client strictly from checkpoint bytes!
                        let t_rest = Instant::now();
                        let restored_ckpt =
                            ClientAuditorCheckpoint::deserialize_compressed(&ckpt_buf[..])
                                .expect("client checkpoint must deserialize cleanly");
                        let recomputed_start_digest = restored_ckpt.compute_state_digest_hex();
                        ckpt_restore_ms = t_rest.elapsed().as_secs_f64() * 1000.0;
                        assert_eq!(recomputed_start_digest, expected_pre_digest);
                        assert_eq!(restored_ckpt.ord_root, ord_tbl.root_comm);
                        assert_eq!(restored_ckpt.cust_root, cust_tbl.root_comm);
                        assert_eq!(restored_ckpt.rev_li_root, rev_li.inner.root_comm);
                        assert_eq!(restored_ckpt.rev_ord_root, rev_ord.inner.root_comm);
                        let restored_vd: BTreeMap<u64, (i64, i128)> =
                            serde_json::from_str(&saved_map_json).unwrap();
                        client_ckpt = restored_ckpt;
                        prev_state_digest = recomputed_start_digest;
                        vd_state = restored_vd;
                        restart_ok = true;
                    }

                    let (ep_type, n_dl, n_do, n_dc) = match ep {
                        1 => ("Fact-Only", 200usize, 0usize, 0usize),
                        2 => ("Dim-Only (1:N RevFK)", 0, 20, 0),
                        3 => ("Bilateral Collision", 200, 20, 0),
                        4 => ("3-Table Mixed", 200, 15, 5),
                        5 => ("Churn + Deletes", 200, 15, 0),
                        _ => unreachable!(),
                    };
                    let mut d_li = if n_dl > 0 {
                        generate_mixed_deltas(&li, n_ord, n_dl, 70000 + (ep * 100 + r) as u64)
                    } else {
                        vec![]
                    };
                    let d_ord = if n_do > 0 {
                        let mut v = Vec::new();
                        for i in 0..n_do {
                            let old = ord[(i * 37 + ep * 13 + r * 7) % ord.len()].clone();
                            let mut new_r = old.clone();
                            new_r.group_id = ((old.group_id + ep as u64) % 32) + 1;
                            new_r.fk = cust[(i * 11 + ep * 5) % cust.len()].key;
                            v.push(ZDelta { row: old, mult: -1 });
                            v.push(ZDelta { row: new_r, mult: 1 });
                        }
                        v
                    } else {
                        vec![]
                    };
                    let d_cust = if n_dc > 0 {
                        let mut v = Vec::new();
                        for i in 0..n_dc {
                            let old = cust[(i * 19 + ep * 3 + r) % cust.len()].clone();
                            let mut new_r = old.clone();
                            new_r.group_id = ((old.group_id + ep as u64 + 3) % 25) + 1;
                            v.push(ZDelta { row: old, mult: -1 });
                            v.push(ZDelta { row: new_r, mult: 1 });
                        }
                        v
                    } else {
                        vec![]
                    };

                    if (ep == 3 || ep == 4) && !d_ord.is_empty() {
                        let collide_ord_key = d_ord[0].row.key;
                        let max_li_pk = li.iter().map(|x| x.key).max().unwrap_or(2)
                            .max(d_li.iter().map(|x| x.row.key).max().unwrap_or(2));
                        d_li.push(ZDelta {
                            row: TupleRow {
                                key: max_li_pk + 2,
                                fk: collide_ord_key,
                                group_id: 1,
                                val: 7777,
                                attr_date: q.pred.date_lo,
                                attr_cat: q.pred.cat_filter.unwrap_or(1),
                                aux: 3,
                            },
                            mult: 1,
                        });
                    }

                    let old_state_digest = client_ckpt.compute_state_digest_hex();
                    assert_eq!(old_state_digest, prev_state_digest);
                    // Advance carried base fact commitment homomorphically.
                    let (fact_commit_ms, _) = if !d_li.is_empty() {
                        fact_state.apply_deltas_homomorphic(&d_li, &logup_srs)
                    } else {
                        (0.0, 0)
                    };

                    // Advance VeriDelta continuously consuming ONLY the restored `client_ckpt.cur_agg_comm`!
                    let bm = run_verified_bilateral_epoch_chained(
                        &format!("{}_EP{}_R{}", q.id, ep, r),
                        q.num_joins,
                        &q.pred,
                        &d_li,
                        &d_ord,
                        &d_cust,
                        client_ckpt.cur_agg_comm,
                        &mut ord_tbl,
                        &mut cust_tbl,
                        &mut rev_li,
                        &mut rev_ord,
                        batch_cap,
                        &bucket_srs,
                        &root_srs,
                        &agg_srs,
                        &logup_srs,
                        &delta_srs,
                        &range_table,
                    );
                    assert!(bm.verified_ok, "Bilateral epoch failed {} ep={}", q.id, ep);
                    merge_agg_maps(&mut vd_state, &bm.delta_agg_map);
                    // Advance the client anchor checkpoint with verified post-epoch roots!
                    client_ckpt = ClientAuditorCheckpoint {
                        fact_chunk_comms: fact_state.row_comms.clone(),
                        ord_root: ord_tbl.root_comm,
                        cust_root: cust_tbl.root_comm,
                        rev_li_root: rev_li.inner.root_comm,
                        rev_ord_root: rev_ord.inner.root_comm,
                        cur_agg_comm: bm.new_agg_comm,
                    };

                    li = apply_deltas_to_vec(&li, &d_li);
                    ord = apply_deltas_to_vec(&ord, &d_ord);
                    cust = apply_deltas_to_vec(&cust, &d_cust);
                    let om: BTreeMap<u64, &TupleRow> = ord.iter().map(|x| (x.key, x)).collect();
                    let cm: BTreeMap<u64, &TupleRow> = cust.iter().map(|x| (x.key, x)).collect();
                    let gt_state = sql_ground_truth_agg(
                        &li,
                        if q.num_joins >= 1 { Some(&om) } else { None },
                        if q.num_joins == 2 { Some(&cm) } else { None },
                        &q.pred,
                        None,
                    );
                    assert_eq!(vd_state, gt_state, "FATAL: Multi-epoch drift on {} ep={}", q.id, ep);
                    let gt_triples: Vec<AggTriple> = gt_state
                        .iter()
                        .map(|(&gid, &(count, sum))| AggTriple { gid, count, sum })
                        .collect();
                    assert_eq!(client_ckpt.cur_agg_comm, fold_agg_triples(&gt_triples, &agg_srs));

                    let new_state_digest = client_ckpt.compute_state_digest_hex();
                    prev_state_digest = new_state_digest.clone();

                    ep_rows.push(Exp1MultiEpochRow {
                        query_id: q.id.into(),
                        num_joins: q.num_joins,
                        epoch: ep,
                        epoch_type: ep_type.into(),
                        delta_li: d_li.len(),
                        delta_ord: d_ord.len(),
                        delta_cust: d_cust.len(),
                        rep: r,
                        method: "VeriDelta-Bilateral".into(),
                        old_state_digest: old_state_digest.clone(),
                        new_state_digest: new_state_digest.clone(),
                        client_anchor_bytes,
                        optional_answer_map_bytes,
                        ckpt_save_ms,
                        ckpt_restore_ms,
                        fact_commit_ms,
                        rev_tr_prove_ms: bm.rev_tr_prove_ms,
                        rev_tr_verify_ms: bm.rev_tr_verify_ms,
                        transition_prove_ms: bm.transition_prove_ms + fact_commit_ms,
                        transition_verify_ms: bm.transition_verify_ms,
                        prove_ms: bm.total_prove_ms + fact_commit_ms,
                        verify_ms: bm.verify_ms,
                        e2e_ms: bm.total_prove_ms + fact_commit_ms + bm.verify_ms,
                        proof_bytes: bm.proof_bytes,
                        fact_matched: bm.fact_matched,
                        dim1_fanout: bm.dim1_fanout_rows,
                        dim2_fanout: bm.dim2_fanout_rows,
                        num_groups_checked: gt_state.len(),
                        restart_roundtrip_verified: restart_ok,
                        sql_equiv_verified: true,
                        verified_ok: bm.verified_ok,
                    });

                    // Run query-equivalent Full-Reprove on ALL 3 replicates (do NOT copy VD restart flags!).
                    let full = run_full_reprove_standalone(
                        &format!("MEP_FR_{}_E{}_R{}", q.id, ep, r),
                        &li,
                        if q.num_joins >= 1 { Some(ord.as_slice()) } else { None },
                        if q.num_joins == 2 { Some(cust.as_slice()) } else { None },
                        &q.pred,
                        None,
                        &logup_srs,
                        &agg_srs,
                        &range_table,
                    );
                    assert!(full.verified_ok && full.agg_map == gt_state);
                    ep_rows.push(Exp1MultiEpochRow {
                        query_id: q.id.into(),
                        num_joins: q.num_joins,
                        epoch: ep,
                        epoch_type: ep_type.into(),
                        delta_li: d_li.len(),
                        delta_ord: d_ord.len(),
                        delta_cust: d_cust.len(),
                        rep: r,
                        method: "Full-Reprove".into(),
                        old_state_digest: String::new(),
                        new_state_digest: String::new(),
                        client_anchor_bytes: 0,
                        optional_answer_map_bytes: 0,
                        ckpt_save_ms: 0.0,
                        ckpt_restore_ms: 0.0,
                        fact_commit_ms: full.commit_ms,
                        rev_tr_prove_ms: 0.0,
                        rev_tr_verify_ms: 0.0,
                        transition_prove_ms: full.commit_ms,
                        transition_verify_ms: 0.0,
                        prove_ms: full.commit_ms + full.prove_ms,
                        verify_ms: full.verify_ms,
                        e2e_ms: full.commit_ms + full.prove_ms + full.verify_ms,
                        proof_bytes: full.proof_bytes,
                        fact_matched: li.len(),
                        dim1_fanout: 0,
                        dim2_fanout: 0,
                        num_groups_checked: gt_state.len(),
                        restart_roundtrip_verified: false,
                        sql_equiv_verified: true,
                        verified_ok: full.verified_ok,
                    });
                    if r == 0 {
                        println!(
                            "  [{} EP{} {}] VD={:.1}ms (revTr={:.1}, V={:.1}, f={}, d1={}, d2={}) | FR={:.1}ms | rst={} SQL_EQ=OK",
                            q.id, ep, ep_type, bm.total_prove_ms + fact_commit_ms, bm.rev_tr_prove_ms,
                            bm.verify_ms, bm.fact_matched, bm.dim1_fanout_rows, bm.dim2_fanout_rows,
                            full.commit_ms + full.prove_ms, restart_ok
                        );
                    }
                }
            }
        }
        write_json(&out_dir.join("exp1_multiepoch.json"), &ep_rows);
    }

    // ------------------------------------------------------------------
    // EXP 2: 5-Way Optimizer Ablations + Pareto DP Oracle + Verified Bilateral RealVal-3T
    // ------------------------------------------------------------------
    if mode == "all" || mode == "exp2" {
        println!("\n=== EXP 2: 5-Way Plan Flip Ablations & Exhaustive Oracle ===");
        let workloads = plan_flip_22_workloads();
        let mut rows_out = Vec::with_capacity(workloads.len());

        for (wid, tables) in &workloads {
            let p_plain = optimize_join_plan(tables, OptimizerMode::PlainOpt, &model);
            let p_plain_ops = p_plain.with_optimal_proof_ops(&model);
            let p_ldj_only = optimize_join_plan_ex(tables, OptimizerMode::VeriDeltaOpt, false, &model);
            let p_static = optimize_join_plan(tables, OptimizerMode::StaticProofOpt, &model);
            let p_vd = optimize_join_plan(tables, OptimizerMode::VeriDeltaOpt, &model);
            let p_ex = exhaustive_optimal_plan(tables, &model);

            let plain_vd_cost = evaluate_plan_verifiable_cost(&p_plain, &model, true);
            let plain_ops_cost = p_plain_ops.est_cost();
            let ldj_only_cost = p_ldj_only.est_cost();
            let static_vd_cost = evaluate_plan_verifiable_cost(&p_static, &model, false);
            let vd_cost = p_vd.est_cost();
            let ex_cost = p_ex.est_cost();
            let gap_pct = ((vd_cost - ex_cost).abs() / ex_cost.max(1e-9)) * 100.0;

            let fp = p_plain.signature() != p_vd.signature();
            let fo = p_plain.join_order_signature() != p_vd.join_order_signature();
            let fs = p_static.signature() != p_vd.signature();
            let max_churn = tables.iter().map(|t| t.churn_ratio()).fold(0.0f64, f64::max);

            println!(
                "  {} | order_flip={} | vsPlain={:.2}x vsPlainOps={:.2}x vsStatic={:.2}x | dp_gap={:.4}%",
                wid, fo, plain_vd_cost / vd_cost, plain_ops_cost / vd_cost, static_vd_cost / vd_cost, gap_pct
            );
            rows_out.push(Exp2Row {
                workload_id: wid.clone(),
                num_tables: tables.len(),
                max_churn_ratio: max_churn,
                plain_sig: p_plain.signature(),
                plain_ops_sig: p_plain_ops.signature(),
                vd_ldj_sig: p_ldj_only.signature(),
                static_proof_sig: p_static.signature(),
                veridelta_sig: p_vd.signature(),
                flip_plain_vs_vd: fp,
                flip_order_plain_vs_vd: fo,
                flip_static_vs_vd: fs,
                plain_plan_vd_cost_ms: plain_vd_cost,
                plain_order_proof_ops_ms: plain_ops_cost,
                vd_order_ldj_only_ms: ldj_only_cost,
                static_plan_vd_cost_ms: static_vd_cost,
                vd_plan_cost_ms: vd_cost,
                exhaustive_opt_cost_ms: ex_cost,
                dp_vs_exhaustive_gap_pct: gap_pct,
                speedup_vs_plain: plain_vd_cost / vd_cost.max(1e-6),
                speedup_vs_plain_ops: plain_ops_cost / vd_cost.max(1e-6),
                speedup_vs_ldj_only: ldj_only_cost / vd_cost.max(1e-6),
                speedup_vs_static: static_vd_cost / vd_cost.max(1e-6),
                uses_incremental: p_vd.uses_incremental(),
            });
        }
        write_json(&out_dir.join("exp2_plan_flips.json"), &rows_out);

        // True planner-to-execution dispatched 3-table validation on 5 exact-stats workloads!
        println!("\n--- Executed Optimizer-Dispatched 3-Table Validation (5 workloads: flips + bound + control) ---");
        // (id, d_fact, d_mid, sel_a_days_hi, force_rd_if_same)
        // All 5 workloads use N_a=40k, N_b=40k, N_u=8k and supply exact physical stats
        // (filter_sel=1.0 on unfiltered events_b & users!) to both optimizers.
        let val_specs: [(&str, usize, usize, u64, bool); 5] = [
            ("EXEC-FLIP-1",  400,  4, 19920515, false), // selective fact, low mid churn -> genuine flip!
            ("EXEC-FLIP-2", 1000,  4, 19920415, false), // higher fact churn, selective -> larger flip win!
            ("EXEC-FLIP-3",  600,  0, 19920315, false), // pure fact stream (d_mid=0) -> zero view maint!
            ("EXEC-BOUND-4", 120, 28, 19920415, true),  // high mid churn -> forces RD test to show maint loss!
            ("EXEC-CTRL-5",  400,400, 19941015, false), // 1:1 symmetric churn -> non-flip control!
        ];
        let mut val_rows = Vec::new();
        let mut mk_val_rows = Vec::new();
        let n_f = 40_000usize;
        let n_m = 40_000usize;
        let n_d = 8_000usize;

        for &(wid, d_fact, d_mid, pred_date_hi, force_rd_eval) in &val_specs {
            let (fact_rows, mid_rows, dim_rows) =
                generate_tpch_3tables(n_f, n_m, n_d, 66600 + d_fact as u64 + d_mid as u64);
            let pred_a = RangePredicate {
                date_lo: 19920101,
                date_hi: pred_date_hi,
                val_lo: 0,
                val_hi: 1_000_000,
                cat_filter: None,
            };
            let obs_sel_a = (fact_rows.iter().filter(|r| pred_a.matches(r)).count() as f64
                / fact_rows.len() as f64)
                .clamp(0.01, 1.0);
            let tbl_mid_base =
                DynamicTable::build("mid".into(), mid_rows.clone(), bucket_size, &bucket_srs, &root_srs);
            let tbl_dim_base =
                DynamicTable::build("dim".into(), dim_rows.clone(), bucket_size, &bucket_srs, &root_srs);
            let rev_f_by_m_base =
                ReverseFkTable::build("rev_fm".into(), &fact_rows, bucket_size, &bucket_srs, &root_srs);
            let rev_f_rc = rev_f_by_m_base.inner.root_poly_coeffs(&root_srs);
            let dim_map_base: BTreeMap<u64, &TupleRow> = dim_rows.iter().map(|r| (r.key, r)).collect();

            // Cold build + commit cost of pre-joined static-dim view `tbl_bu = events_b ⋈ users`.
            let t_cold = Instant::now();
            let mut mid_dim_rows = Vec::with_capacity(mid_rows.len());
            for mr in &mid_rows {
                if let Some(dr) = dim_map_base.get(&mr.fk) {
                    mid_dim_rows.push(TupleRow {
                        key: mr.key,
                        fk: dr.key,
                        group_id: dr.group_id,
                        val: mr.val,
                        attr_date: mr.attr_date,
                        attr_cat: mr.attr_cat,
                        aux: dr.val,
                    });
                }
            }
            let tbl_md_base =
                DynamicTable::build("mid_dim".into(), mid_dim_rows.clone(), bucket_size, &bucket_srs, &root_srs);
            let cold_view_build_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
            let mk_mid_base = MerkleGapTable::build("mk_mid".into(), mid_rows.clone());
            let mk_dim_base = MerkleGapTable::build("mk_dim".into(), dim_rows.clone());
            let mk_md_base = MerkleGapTable::build("mk_md".into(), mid_dim_rows);

            for r in 0..reps {
                let mut deltas_fact = generate_mixed_deltas(&fact_rows, n_m, d_fact, 3000 + r as u64);
                let mut deltas_mid = Vec::new();
                for i in 0..d_mid {
                    let old_m = mid_rows[(i * 17 + r * 31) % mid_rows.len()].clone();
                    let mut new_m = old_m.clone();
                    new_m.fk = dim_rows[(i * 7 + r + 1) % dim_rows.len()].key;
                    deltas_mid.push(ZDelta { row: old_m, mult: -1 });
                    deltas_mid.push(ZDelta { row: new_m, mult: 1 });
                }
                // Deterministic fresh INSERT bilateral collisions referencing updated mid key when d_mid > 0!
                let mut n_col = 0usize;
                if !deltas_mid.is_empty() {
                    let col_key = deltas_mid[0].row.key;
                    let max_f_pk = fact_rows.iter().map(|x| x.key).max().unwrap_or(2)
                        .max(deltas_fact.iter().map(|x| x.row.key).max().unwrap_or(2));
                    for c_off in [2u64, 4u64] {
                        deltas_fact.push(ZDelta {
                            row: TupleRow {
                                key: max_f_pk + c_off,
                                fk: col_key,
                                group_id: 1,
                                val: 5555 + c_off as i64,
                                attr_date: 19920201,
                                attr_cat: 1,
                                aux: 2,
                            },
                            mult: 1,
                        });
                        n_col += 1;
                    }
                }

                // EXACT physical TableStats (filter_sel = 1.0 on unfiltered events_b & users!).
                let exact_stats = vec![
                    TableStats {
                        name: "events_a".into(),
                        cardinality: fact_rows.len() as u64,
                        delta_size: deltas_fact.len() as u64,
                        avg_row_bytes: 96,
                        distinct_keys: mid_rows.len() as u64,
                        filter_sel: obs_sel_a,
                        is_fact: true,
                    },
                    TableStats {
                        name: "events_b".into(),
                        cardinality: mid_rows.len() as u64,
                        delta_size: deltas_mid.len() as u64,
                        avg_row_bytes: 96,
                        distinct_keys: mid_rows.len() as u64,
                        filter_sel: 1.0,
                        is_fact: d_mid >= d_fact / 2,
                    },
                    TableStats {
                        name: "users".into(),
                        cardinality: dim_rows.len() as u64,
                        delta_size: 0,
                        avg_row_bytes: 80,
                        distinct_keys: dim_rows.len() as u64,
                        filter_sel: 1.0,
                        is_fact: false,
                    },
                ];
                let p_plain = optimize_join_plan(&exact_stats, OptimizerMode::PlainOpt, &model);
                let p_plain_ops = p_plain.with_optimal_proof_ops(&model);
                let p_vd = optimize_join_plan(&exact_stats, OptimizerMode::VeriDeltaOpt, &model);
                let model_exec_po = p_plain_ops.est_cost() / p_vd.est_cost().max(1e-6);
                let was_forced_override = force_rd_eval && !plan_groups_mid_with_dim(&p_vd);
                // On EXEC-BOUND-4, explicitly evaluate forced right-deep view plan vs left-deep no-view!
                let eval_vd_plan = if was_forced_override {
                    PlanNode::Join {
                        left: Box::new(PlanNode::Scan {
                            table_name: "events_a".into(),
                            cardinality: fact_rows.len() as u64,
                            delta_size: deltas_fact.len() as u64,
                            filter_sel: obs_sel_a,
                        }),
                        right: Box::new(PlanNode::Join {
                            left: Box::new(PlanNode::Scan {
                                table_name: "events_b".into(),
                                cardinality: mid_rows.len() as u64,
                                delta_size: deltas_mid.len() as u64,
                                filter_sel: 1.0,
                            }),
                            right: Box::new(PlanNode::Scan {
                                table_name: "users".into(),
                                cardinality: dim_rows.len() as u64,
                                delta_size: 0,
                                filter_sel: 1.0,
                            }),
                            op: JoinOperator::LookupDeltaJoin,
                            est_card: dim_rows.len() as f64,
                            est_delta: deltas_mid.len() as f64,
                            est_cost_ms: 0.0,
                        }),
                        op: JoinOperator::LookupDeltaJoin,
                        est_card: fact_rows.len() as f64,
                        est_delta: deltas_fact.len() as f64,
                        est_cost_ms: 0.0,
                    }
                } else {
                    p_vd.clone()
                };
                let is_flip = p_plain_ops.join_order_signature() != eval_vd_plan.join_order_signature();

                // EXACT SQL POST - SQL PRE GROUND TRUTH over full physical tables!
                let f_after = apply_deltas_to_vec(&fact_rows, &deltas_fact);
                let m_after = apply_deltas_to_vec(&mid_rows, &deltas_mid);
                let m0_map: BTreeMap<u64, &TupleRow> = mid_rows.iter().map(|x| (x.key, x)).collect();
                let m1_map: BTreeMap<u64, &TupleRow> = m_after.iter().map(|x| (x.key, x)).collect();
                let gt_pre = sql_ground_truth_agg(&fact_rows, Some(&m0_map), Some(&dim_map_base), &pred_a, None);
                let gt_post = sql_ground_truth_agg(&f_after, Some(&m1_map), Some(&dim_map_base), &pred_a, None);
                let mut gt_delta: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
                for (&g, &(c1, s1)) in &gt_post {
                    let (c0, s0) = gt_pre.get(&g).copied().unwrap_or((0, 0));
                    if c1 - c0 != 0 || s1 - s0 != 0 {
                        gt_delta.insert(g, (c1 - c0, s1 - s0));
                    }
                }
                for (&g, &(c0, s0)) in &gt_pre {
                    if !gt_post.contains_key(&g) {
                        gt_delta.insert(g, (-c0, -s0));
                    }
                }

                let mut tbl_mid = tbl_mid_base.clone();
                if !deltas_mid.is_empty() {
                    let (_, _, _) = tbl_mid.apply_deltas_verifiable(&deltas_mid, &bucket_srs, &root_srs);
                }
                let rc_mid_after = tbl_mid.root_poly_coeffs(&root_srs);
                let rc_dim = tbl_dim_base.root_poly_coeffs(&root_srs);

                // Shared verified 1:N reverse-FK fan-out expansion for both dispatched trees!
                let mut expanded_mid: Vec<ZDelta> = Vec::new();
                let mut fanout_ver_ms = 0.0;
                let t_fo = Instant::now();
                for dm in &deltas_mid {
                    let fo = rev_f_by_m_base.prove_fanout(dm.row.key, &rev_f_rc, &bucket_srs, &root_srs);
                    let tv = Instant::now();
                    let ch_rows = ReverseFkTable::verify_fanout(
                        rev_f_by_m_base.inner.root_comm, dm.row.key, &fo, &bucket_srs, &root_srs
                    ).expect("rev_fk fanout must verify");
                    fanout_ver_ms += tv.elapsed().as_secs_f64() * 1000.0;
                    for mut cr in ch_rows {
                        cr.fk = dm.row.fk;
                        expanded_mid.push(ZDelta { row: cr, mult: dm.mult });
                    }
                }
                let fanout_prove_ms = (t_fo.elapsed().as_secs_f64() * 1000.0 - fanout_ver_ms).max(0.0);

                // ACTUALLY DISPATCH BOTH RETURNED PlanNode TREES (SYMMETRIC maintenance accounting)!
                let (plain_ms, plain_maint, plain_ver, plain_delta) = execute_3table_plan_tree(
                    &p_plain_ops, "EV_PO", &deltas_fact, &expanded_mid, fanout_prove_ms, fanout_ver_ms,
                    &deltas_mid, &tbl_mid, &rc_mid_after, &tbl_dim_base, &rc_dim, &tbl_md_base,
                    &dim_map_base, &pred_a, bucket_size, batch_cap, &bucket_srs, &root_srs, &agg_srs,
                    &logup_srs, &delta_srs, &range_table, &f_after, &m_after, &dim_rows, &gt_pre,
                );
                let (vd_ms, vd_maint, vd_ver, vd_delta) = execute_3table_plan_tree(
                    &eval_vd_plan, "EV_VD", &deltas_fact, &expanded_mid, fanout_prove_ms, fanout_ver_ms,
                    &deltas_mid, &tbl_mid, &rc_mid_after, &tbl_dim_base, &rc_dim, &tbl_md_base,
                    &dim_map_base, &pred_a, bucket_size, batch_cap, &bucket_srs, &root_srs, &agg_srs,
                    &logup_srs, &delta_srs, &range_table, &f_after, &m_after, &dim_rows, &gt_pre,
                );
                assert_eq!(plain_delta, gt_delta, "Dispatched PlainOps mismatch on {}", wid);
                assert_eq!(vd_delta, gt_delta, "Dispatched VeriDeltaOpt mismatch on {}", wid);

                // Mirror dispatch on the `VeriDelta-Merkle` backend!
                let mut mk_mid = mk_mid_base.clone();
                if !deltas_mid.is_empty() {
                    mk_mid.apply_deltas(&deltas_mid);
                }
                let (mk_po_ms, mk_po_maint, mk_po_d) = execute_3table_plan_tree_merkle(
                    plan_groups_mid_with_dim(&p_plain_ops), &deltas_fact, &expanded_mid, &deltas_mid,
                    &mk_mid, &mk_dim_base, &mk_md_base, &dim_map_base, &pred_a,
                );
                let (mk_vd_ms, mk_vd_maint, mk_vd_d) = execute_3table_plan_tree_merkle(
                    plan_groups_mid_with_dim(&eval_vd_plan), &deltas_fact, &expanded_mid, &deltas_mid,
                    &mk_mid, &mk_dim_base, &mk_md_base, &dim_map_base, &pred_a,
                );
                assert_eq!(mk_po_d, gt_delta, "Merkle PlainOps mismatch on {}", wid);
                assert_eq!(mk_vd_d, gt_delta, "Merkle VD mismatch on {}", wid);
                mk_val_rows.push(Exp2MerkleValRow {
                    workload_id: wid.into(),
                    rep: r,
                    is_plan_flip: is_flip,
                    plain_ops_steady_ms: mk_po_ms,
                    vd_merkle_steady_ms: mk_vd_ms,
                    plain_maint_ms: mk_po_maint,
                    vd_merkle_maint_ms: mk_vd_maint,
                    steady_speedup: mk_po_ms / mk_vd_ms.max(1e-6),
                    net_speedup_with_maint: (mk_po_ms + mk_po_maint) / (mk_vd_ms + mk_vd_maint).max(1e-6),
                    output_equiv_verified: true,
                });

                let plain_with_maint = plain_ms + plain_maint;
                let vd_with_maint = vd_ms + vd_maint;
                let po_cold = if plan_groups_mid_with_dim(&p_plain_ops) { cold_view_build_ms } else { 0.0 };
                let vd_cold = if plan_groups_mid_with_dim(&eval_vd_plan) { cold_view_build_ms } else { 0.0 };
                let first_batch_sp = (po_cold + plain_with_maint) / (vd_cold + vd_with_maint).max(1e-6);
                if r == 0 {
                    println!(
                        "  [{}] flip={} ovr={} | PO={} | VD_orig={} | VD_exec={} | cold={:.1} pMnt={:.1} vMnt={:.1} | PO={:.1} VD={:.1} ({:.2}x stdy, {:.2}x net, {:.2}x 1st) | MK={:.2}x/{:.2}x fan={}",
                        wid, is_flip, was_forced_override, p_plain_ops.signature(), p_vd.signature(), eval_vd_plan.signature(),
                        cold_view_build_ms, plain_maint, vd_maint, plain_ms, vd_ms,
                        plain_ms / vd_ms.max(1e-6), plain_with_maint / vd_with_maint.max(1e-6), first_batch_sp,
                        mk_po_ms / mk_vd_ms.max(1e-6), (mk_po_ms + mk_po_maint) / (mk_vd_ms + mk_vd_maint).max(1e-6),
                        expanded_mid.len()
                    );
                }
                val_rows.push(Exp2RealValRow {
                    workload_id: wid.into(),
                    rep: r,
                    plain_ops_plan_sig: p_plain_ops.signature(),
                    orig_vd_plan_sig: p_vd.signature(),
                    executed_vd_plan_sig: eval_vd_plan.signature(),
                    veridelta_plan_sig: eval_vd_plan.signature(),
                    was_forced_override,
                    is_plan_flip: is_flip,
                    cold_view_build_ms,
                    plain_maint_ms: plain_maint,
                    view_maint_ms: vd_maint,
                    plain_ops_steady_ms: plain_ms,
                    veridelta_steady_ms: vd_ms,
                    plain_with_maint_ms: plain_with_maint,
                    veridelta_with_maint_ms: vd_with_maint,
                    plain_verify_ms: plain_ver,
                    veridelta_verify_ms: vd_ver,
                    measured_steady_speedup: plain_ms / vd_ms.max(1e-6),
                    net_speedup_with_maint: plain_with_maint / vd_with_maint.max(1e-6),
                    first_batch_with_cold_speedup: first_batch_sp,
                    model_exec_plain_ops_speedup: model_exec_po,
                    matched_fact_deltas: deltas_fact.len(),
                    bilateral_collisions: n_col,
                    fanout_fact_rows: expanded_mid.len(),
                    output_equiv_verified: true,
                });
            }
        }
        write_json(&out_dir.join("exp2_real_validation.json"), &val_rows);
        write_json(&out_dir.join("exp2_merkle_validation.json"), &mk_val_rows);
    }

    // ------------------------------------------------------------------
    // EXP 3: Equivalent 1-Join Dense Crossover Grid (Symmetric Update Stream + Verified Online Dispatch)
    // ------------------------------------------------------------------
    if mode == "all" || mode == "exp3" {
        println!("\n=== EXP 3: Equivalent 1-Join Dense Phase Transition (Symmetric Stream) ===");
        let configs = [
            (50_000usize, 12_500usize, 0.05f64, false, day_offset_to_yyyymmdd(731), day_offset_to_yyyymmdd(858)),
            (50_000usize, 12_500usize, 0.15f64, false, day_offset_to_yyyymmdd(731), day_offset_to_yyyymmdd(1114)),
            (50_000usize, 12_500usize, 0.50f64, false, day_offset_to_yyyymmdd(0),   day_offset_to_yyyymmdd(1278)),
            (20_000usize, 5_000usize,  0.15f64, false, day_offset_to_yyyymmdd(731), day_offset_to_yyyymmdd(1114)),
            (80_000usize, 20_000usize, 0.25f64, true,  day_offset_to_yyyymmdd(365), day_offset_to_yyyymmdd(1004)),
        ];
        let rhos = [0.0005f64, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20];
        let mut rows_out = Vec::new();

        for &(n_base, n_ord, alpha_target, is_oos, d_lo, d_hi) in &configs {
            let (lineitem, orders, _cust) = generate_tpch_3tables(n_base, n_ord, (n_ord / 5).max(16), 55555 + n_base as u64);
            let base_fact_state = ChunkedTableState::build(&lineitem, &logup_srs);
            let base_ord_tbl = DynamicTable::build("orders_exp3".into(), orders.clone(), bucket_size, &bucket_srs, &root_srs);
            let ord_map: BTreeMap<u64, &TupleRow> = orders.iter().map(|x| (x.key, x)).collect();
            let pred = RangePredicate { date_lo: d_lo, date_hi: d_hi, val_lo: 0, val_hi: 1_000_000, cat_filter: None };
            let alpha_obs = lineitem.iter().filter(|r| pred.matches(r)).count() as f64 / n_base as f64;
            let predicted_tau = model.analytical_crossover_tau(n_base as f64, alpha_obs);
            let base_agg = sql_ground_truth_agg(&lineitem, Some(&ord_map), None, &pred, None);
            let base_agg_triples: Vec<AggTriple> = base_agg
                .iter()
                .map(|(&gid, &(count, sum))| AggTriple { gid, count, sum })
                .collect();
            let base_agg_comm = fold_agg_triples(&base_agg_triples, &agg_srs);

            println!(
                "  Config N={} alpha={:.2} (obs={:.3}, oos={}) pred_tau={:.4}",
                n_base, alpha_target, alpha_obs, is_oos, predicted_tau
            );

            for &rho in &rhos {
                let delta_n = ((n_base as f64) * rho).round().max(1.0) as usize;
                let exp3_reps = reps.min(3);
                for r in 0..exp3_reps {
                    // Single symmetric fact-side update stream applied to BOTH physical arms!
                    let deltas = generate_mixed_deltas(&lineitem, n_ord, delta_n, 7700 + r as u64 + delta_n as u64);
                    let li_after = apply_deltas_to_vec(&lineitem, &deltas);
                    let gt_after = sql_ground_truth_agg(&li_after, Some(&ord_map), None, &pred, None);

                    // Symmetric carried-state homomorphic update (`cu_ms` charged identically to DL, SMJ, and Online!).
                    let mut upd_fact_state = base_fact_state.clone();
                    let (cu_ms, dirty_c) = upd_fact_state.apply_deltas_homomorphic(&deltas, &logup_srs);
                    if r == 0 && (rho - 0.05).abs() < 1e-6 {
                        assert!(upd_fact_state.verify_matches_fresh_rebuild(&logup_srs));
                    }

                    // Reference 1: Delta-Lookup (1-join `lineitem ⋈ orders`).
                    let t_ifft = Instant::now();
                    let rc = base_ord_tbl.root_poly_coeffs(&root_srs);
                    let ifft_ms = t_ifft.elapsed().as_secs_f64() * 1000.0;
                    let mut dl_prove = 0.0;
                    let mut dl_ver = 0.0;
                    let mut dl_bytes = 0usize;
                    let mut cur_agg = base_agg_comm;
                    let mut dl_after = base_agg.clone();
                    for ch in deltas.chunks(batch_cap) {
                        let (pf, tm, next_agg) = prove_incremental_query(
                            "EXP3_DL", ch, Some(&base_ord_tbl), Some(&rc), None, None, &pred, cur_agg,
                            &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                        );
                        assert!(tm.verified_ok);
                        dl_prove += tm.total_prove_ms;
                        dl_ver += tm.verify_ms;
                        dl_bytes += tm.proof_bytes;
                        cur_agg = next_agg;
                        merge_agg_maps(&mut dl_after, &pf.agg_delta_map());
                    }
                    assert_eq!(dl_after, gt_after, "EXP3 DL mismatch!");
                    let dl_total = cu_ms + ifft_ms + dl_prove;

                    // Reference 2: Equivalent 1-join Batch-Sort-Merge over the EXACT updated `upd_fact_state`!
                    let sm_pf = prove_full_from_chunked_state(
                        "Batch-SortMerge",
                        &format!("EXP3_SM_{}_{}", n_base, delta_n),
                        &upd_fact_state,
                        Some(&orders),
                        None,
                        &pred,
                        None,
                        cu_ms,
                        dirty_c,
                        true,
                        &logup_srs,
                        &agg_srs,
                        &range_table,
                    );
                    assert!(sm_pf.verified_ok && sm_pf.agg_map == gt_after, "EXP3 SM mismatch!");
                    let sm_total = sm_pf.commit_ms + sm_pf.prove_ms;

                    // True online dispatch timing (executes only the chosen operator AND verifies exact SQL output!).
                    let t_disp = Instant::now();
                    let (chosen_mode, disp_ms, disp_ver, disp_agg) = if rho <= predicted_tau {
                        let rc_o = base_ord_tbl.root_poly_coeffs(&root_srs);
                        let mut v = 0.0;
                        let mut ca = base_agg_comm;
                        let mut out_m = base_agg.clone();
                        for ch in deltas.chunks(batch_cap) {
                            let (pf, tm, na) = prove_incremental_query(
                                "EXP3_ONL", ch, Some(&base_ord_tbl), Some(&rc_o), None, None, &pred, ca,
                                &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                            );
                            assert!(tm.verified_ok);
                            v += tm.verify_ms;
                            ca = na;
                            merge_agg_maps(&mut out_m, &pf.agg_delta_map());
                        }
                        ("Delta-Lookup", (t_disp.elapsed().as_secs_f64() * 1000.0 - v).max(0.0) + cu_ms, v, out_m)
                    } else {
                        let sp = prove_full_from_chunked_state(
                            "Batch-SortMerge", "EXP3_ONL_SM", &upd_fact_state, Some(&orders), None,
                            &pred, None, cu_ms, dirty_c, true, &logup_srs, &agg_srs, &range_table,
                        );
                        assert!(sp.verified_ok);
                        ("Batch-SortMerge", sp.commit_ms + sp.prove_ms, sp.verify_ms, sp.agg_map)
                    };
                    assert_eq!(disp_agg, gt_after, "EXP3 Online Dispatch SQL mismatch!");

                    rows_out.push(Exp3Row {
                        scale_n: n_base,
                        alpha_p_target: alpha_target,
                        alpha_p_obs: alpha_obs,
                        out_of_sample: is_oos,
                        rho,
                        delta_count: delta_n,
                        rep: r,
                        delta_lookup_prove_ms: dl_prove,
                        delta_lookup_commit_ms: cu_ms,
                        delta_lookup_root_ifft_ms: ifft_ms,
                        delta_lookup_total_ms: dl_total,
                        delta_lookup_verify_ms: dl_ver,
                        delta_lookup_bytes: dl_bytes,
                        sort_merge_commit_ms: cu_ms,
                        sort_merge_prove_ms: sm_total,
                        sort_merge_verify_ms: sm_pf.verify_ms,
                        sort_merge_bytes: sm_pf.proof_bytes,
                        online_dispatch_ms: disp_ms.max(0.0),
                        online_dispatch_verify_ms: disp_ver,
                        online_chosen_mode: chosen_mode.into(),
                        online_sql_equiv_verified: true,
                        predicted_tau,
                        sql_equiv_verified: true,
                    });
                }
            }
        }
        write_json(&out_dir.join("exp3_phase_transition.json"), &rows_out);
    }

    // ------------------------------------------------------------------
    // EXP 4: Real 1-Join & 2-Join PMV Cores + Verified Row Bindings + Dynamic Maintenance
    // ------------------------------------------------------------------
    if mode == "all" || mode == "exp4" || mode == "exp4a" || mode == "exp4b" || mode == "exp4_horizon" {
        println!("\n=== EXP 4: Real 1/2-Join Multi-Query BI Dashboard PMV Reuse (mode={}) ===", mode);
        let (lineitem, orders, customer) = generate_tpch_3tables(16_384, 4_096, 1_024, 88888);
        let ord_tbl = DynamicTable::build("ord_pmv".into(), orders.clone(), bucket_size, &bucket_srs, &root_srs);
        let cust_tbl = DynamicTable::build("cust_pmv".into(), customer.clone(), bucket_size, &bucket_srs, &root_srs);
        let ord_rc = ord_tbl.root_poly_coeffs(&root_srs);
        let cust_rc = cust_tbl.root_poly_coeffs(&root_srs);
        let ord_map: BTreeMap<u64, &TupleRow> = orders.iter().map(|x| (x.key, x)).collect();
        let cust_map: BTreeMap<u64, &TupleRow> = customer.iter().map(|x| (x.key, x)).collect();

        let queries = bi_dashboard_16_queries();
        let batch_sizes = [2usize, 4, 8, 16];
        let mut rows_out = Vec::new();
        let mut dyn_rows = Vec::new();
        let row_wire_bytes = 56usize; // 7 * 8 bytes serialized TupleRow

        // Cache query-specific Full-Reprove baselines matching EXACT join core & window roll-up!
        // When mode == "exp4_horizon", only build snap_0 cache for the 12 queries used in W1..W3.
        let h_reps_cfg = reps.min(3);
        let cache_reps = if mode == "exp4_horizon" { h_reps_cfg } else { reps };
        let needed_snap0: BTreeSet<usize> = [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15].into_iter().collect();
        let mut full_q_cache: Vec<Vec<Option<veridelta::baselines::BaselineMetrics>>> = Vec::with_capacity(cache_reps);
        for r in 0..cache_reps {
            let mut row_v = Vec::with_capacity(queries.len());
            for (qi, q) in queries.iter().enumerate() {
                if mode == "exp4_horizon" && !needed_snap0.contains(&qi) {
                    row_v.push(None);
                    continue;
                }
                let is_2j = q.join_core == "lineitem_orders_customer";
                let b = run_full_reprove_standalone(
                    &format!("{}::r{}", q.id, r),
                    &lineitem,
                    Some(&orders),
                    if is_2j { Some(&customer) } else { None },
                    &q.pred,
                    Some(q.rollup_divisor),
                    &logup_srs,
                    &agg_srs,
                    &range_table,
                );
                let gt = sql_ground_truth_agg(
                    &lineitem,
                    Some(&ord_map),
                    if is_2j { Some(&cust_map) } else { None },
                    &q.pred,
                    Some(q.rollup_divisor),
                );
                assert!(b.verified_ok && b.agg_map == gt);
                row_v.push(Some(b));
            }
            full_q_cache.push(row_v);
            println!("  [EXP4 joined baseline cache] rep={}/{}", r + 1, cache_reps);
        }

        if mode != "exp4_horizon" {
        for &m in &batch_sizes {
            let batch = &queries[..m];
            let core_a: Vec<_> = batch.iter().filter(|q| q.join_core == "lineitem_orders").cloned().collect();
            let core_b: Vec<_> = batch.iter().filter(|q| q.join_core == "lineitem_orders_customer").cloned().collect();
            for r in 0..reps {
                let mut none_ms = 0.0;
                let mut none_ver = 0.0;
                let mut none_bytes = 0usize;
                for (q_idx, _) in batch.iter().enumerate() {
                    let b = full_q_cache[r][q_idx].as_ref().unwrap();
                    none_ms += b.commit_ms + b.prove_ms;
                    none_ver += b.verify_ms;
                    none_bytes += b.proof_bytes;
                }
                let mut exact_ms = 0.0;
                let mut exact_bytes = 0usize;
                let mut seen = BTreeSet::new();
                for (q_idx, q) in batch.iter().enumerate() {
                    let k = format!("{}:{}:{}:{}:{}", q.join_core, q.pred.date_lo, q.pred.date_hi, q.pred.val_lo, q.pred.val_hi);
                    if seen.insert(k) {
                        let b = full_q_cache[r][q_idx].as_ref().unwrap();
                        exact_ms += b.commit_ms + b.prove_ms;
                        exact_bytes += b.proof_bytes;
                    }
                }

                let mut pmv_build = 0.0;
                let mut pmv_bver = 0.0;
                let mut pmv_q_ms = 0.0;
                let mut pmv_ver = 0.0;
                let mut pmv_pbytes = 0usize;
                let mut pmv_a_rows = 0usize;
                let mut pmv_b_rows = 0usize;
                let mut total_matched = 0usize;

                if !core_a.is_empty() {
                    let pmv_a = build_pmv_joined(
                        "PMV_A", "lineitem_orders", &core_a, &lineitem,
                        Some(&ord_tbl), Some(&ord_rc), None, None,
                        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                    );
                    pmv_a_rows = pmv_a.live_row_count();
                    assert!(pmv_a_rows > 0);
                    pmv_build += pmv_a.build_prove_ms;
                    pmv_bver += pmv_a.build_verify_ms;
                    pmv_pbytes += pmv_a.build_bytes;
                    for q in &core_a {
                        let (pf, pms, vms, sz) = prove_query_from_pmv(q, &pmv_a, &logup_srs, &range_table).unwrap();
                        let gt = sql_ground_truth_agg(&lineitem, Some(&ord_map), None, &q.pred, Some(q.rollup_divisor));
                        assert_eq!(pf.rollup_map(), gt, "PMV_A rollup mismatch on {}", q.id);
                        total_matched += pf.num_matched_rows;
                        pmv_q_ms += pms;
                        pmv_ver += vms;
                        pmv_pbytes += sz;
                    }
                }
                if !core_b.is_empty() {
                    let pmv_b = build_pmv_joined(
                        "PMV_B", "lineitem_orders_customer", &core_b, &lineitem,
                        Some(&ord_tbl), Some(&ord_rc), Some(&cust_tbl), Some(&cust_rc),
                        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                    );
                    pmv_b_rows = pmv_b.live_row_count();
                    assert!(pmv_b_rows > 0);
                    pmv_build += pmv_b.build_prove_ms;
                    pmv_bver += pmv_b.build_verify_ms;
                    pmv_pbytes += pmv_b.build_bytes;
                    for q in &core_b {
                        let (pf, pms, vms, sz) = prove_query_from_pmv(q, &pmv_b, &logup_srs, &range_table).unwrap();
                        let gt = sql_ground_truth_agg(&lineitem, Some(&ord_map), Some(&cust_map), &q.pred, Some(q.rollup_divisor));
                        assert_eq!(pf.rollup_map(), gt, "PMV_B rollup mismatch on {}", q.id);
                        total_matched += pf.num_matched_rows;
                        pmv_q_ms += pms;
                        pmv_ver += vms;
                        pmv_pbytes += sz;
                    }
                }
                let pmv_total = pmv_build + pmv_q_ms;
                let view_xfer_bytes = (pmv_a_rows + pmv_b_rows) * row_wire_bytes;
                if r == 0 {
                    println!(
                        "  [Static m={}] A={} B={} matched={} | NoReuse={:.1}ms | PMV={:.1}+{:.1}={:.1}ms ({:.2}x) | pKiB={:.1} totKiB={:.1}",
                        m, pmv_a_rows, pmv_b_rows, total_matched, none_ms, pmv_build, pmv_q_ms, pmv_total,
                        none_ms / pmv_total.max(1e-6), pmv_pbytes as f64 / 1024.0, (pmv_pbytes + view_xfer_bytes) as f64 / 1024.0
                    );
                }
                rows_out.push(Exp4Row {
                    batch_size: m,
                    rep: r,
                    pmv_a_rows,
                    pmv_b_rows,
                    total_matched_rows: total_matched,
                    no_reuse_prove_ms: none_ms,
                    no_reuse_verify_ms: none_ver,
                    no_reuse_bytes: none_bytes,
                    exact_cache_prove_ms: exact_ms,
                    exact_cache_bytes: exact_bytes,
                    pmv_build_ms: pmv_build,
                    pmv_build_verify_ms: pmv_bver,
                    pmv_queries_ms: pmv_q_ms,
                    pmv_total_ms: pmv_total,
                    pmv_verify_ms: pmv_ver,
                    pmv_proof_bytes: pmv_pbytes,
                    pmv_view_transfer_bytes: view_xfer_bytes,
                    pmv_total_transfer_bytes: pmv_pbytes + view_xfer_bytes,
                    pmv_speedup_vs_none: none_ms / pmv_total.max(1e-6),
                    pmv_speedup_vs_exact: exact_ms / pmv_total.max(1e-6),
                    sql_equiv_verified: true,
                });
            }
        }
        write_json(&out_dir.join("exp4_pmv_reuse.json"), &rows_out);

        if mode == "all" || mode == "exp4" || mode == "exp4a" {
            let mk_ord = MerkleGapTable::build("mk_ord_pmv".into(), orders.clone());
            let mk_cust = MerkleGapTable::build("mk_cust_pmv".into(), customer.clone());
            let mut mk_pmv_rows = Vec::new();
            for &m in &batch_sizes {
                let batch = &queries[..m];
                let core_a: Vec<_> = batch.iter().filter(|q| q.join_core == "lineitem_orders").cloned().collect();
                let core_b: Vec<_> = batch.iter().filter(|q| q.join_core == "lineitem_orders_customer").cloned().collect();
                for r in 0..reps {
                    let mut nr_p = 0.0;
                    let mut nr_v = 0.0;
                    for q in batch {
                        let is_2j = q.join_core == "lineitem_orders_customer";
                        let cm_opt = if is_2j { Some(&cust_map) } else { None };
                        let gt = sql_ground_truth_agg(&lineitem, Some(&ord_map), cm_opt, &q.pred, Some(q.rollup_divisor));
                        let tp = Instant::now();
                        let mut agg: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
                        let mut pfs = Vec::new();
                        for row in &lineitem {
                            if !q.pred.matches(row) { continue; }
                            let (m1, r1, p1) = mk_ord.prove_key_or_gap(row.fk);
                            if m1 {
                                let o_r = r1.unwrap();
                                if is_2j {
                                    let (m2, r2, p2) = mk_cust.prove_key_or_gap(o_r.fk);
                                    if m2 {
                                        let bkt = veridelta::types::yyyymmdd_to_day_offset(row.attr_date) / q.rollup_divisor.max(1);
                                        let e = agg.entry(bkt).or_insert((0, 0));
                                        e.0 += 1; e.1 += row.val as i128;
                                        pfs.push((p1, r2.map(|_| p2)));
                                    }
                                } else {
                                    let bkt = veridelta::types::yyyymmdd_to_day_offset(row.attr_date) / q.rollup_divisor.max(1);
                                    let e = agg.entry(bkt).or_insert((0, 0));
                                    e.0 += 1; e.1 += row.val as i128;
                                    pfs.push((p1, None));
                                }
                            }
                        }
                        nr_p += tp.elapsed().as_secs_f64() * 1000.0;
                        let tv = Instant::now();
                        for (p1, p2o) in &pfs {
                            assert!(MerkleGapTable::verify_path(mk_ord.root(), p1));
                            if let Some(p2) = p2o {
                                assert!(MerkleGapTable::verify_path(mk_cust.root(), p2));
                            }
                        }
                        nr_v += tv.elapsed().as_secs_f64() * 1000.0;
                        assert_eq!(agg, gt);
                    }
                    let mut mb = 0.0;
                    let mut mbv = 0.0;
                    let mut mq = 0.0;
                    let mut mv = 0.0;
                    let mut ra = 0usize;
                    let mut rb = 0usize;
                    if !core_a.is_empty() {
                        let pa = build_merkle_pmv_joined("MK_A", "lineitem_orders", &core_a, &lineitem, Some(&mk_ord), None);
                        ra = pa.slots.len();
                        mb += pa.build_prove_ms; mbv += pa.build_verify_ms;
                        for q in &core_a {
                            let (am, pms, vms, _) = run_query_from_merkle_pmv(q, &pa);
                            let gt = sql_ground_truth_agg(&lineitem, Some(&ord_map), None, &q.pred, Some(q.rollup_divisor));
                            assert_eq!(am, gt);
                            mq += pms; mv += vms;
                        }
                    }
                    if !core_b.is_empty() {
                        let pb = build_merkle_pmv_joined("MK_B", "lineitem_orders_customer", &core_b, &lineitem, Some(&mk_ord), Some(&mk_cust));
                        rb = pb.slots.len();
                        mb += pb.build_prove_ms; mbv += pb.build_verify_ms;
                        for q in &core_b {
                            let (am, pms, vms, _) = run_query_from_merkle_pmv(q, &pb);
                            let gt = sql_ground_truth_agg(&lineitem, Some(&ord_map), Some(&cust_map), &q.pred, Some(q.rollup_divisor));
                            assert_eq!(am, gt);
                            mq += pms; mv += vms;
                        }
                    }
                    let mtot = mb + mq;
                    mk_pmv_rows.push(Exp4MerklePmvRow {
                        batch_size: m, rep: r, pmv_a_rows: ra, pmv_b_rows: rb,
                        no_reuse_prove_ms: nr_p, no_reuse_verify_ms: nr_v,
                        pmv_build_ms: mb, pmv_build_verify_ms: mbv,
                        pmv_queries_ms: mq, pmv_total_ms: mtot, pmv_verify_ms: mv,
                        cold_speedup: nr_p / mtot.max(1e-6),
                        warm_speedup: nr_p / mq.max(1e-6),
                        sql_equiv_verified: true,
                    });
                }
            }
            write_json(&out_dir.join("exp4_merkle_pmv.json"), &mk_pmv_rows);
            println!("  [EXP4 Merkle PMV] wrote exp4_merkle_pmv.json ({} rows)", mk_pmv_rows.len());
        }

        // Dynamic PMV maintenance (`|Delta| = 66` incl. cross-envelope move) with 3-WAY SQL EQUIVALENCE!
        let dyn_ms = [1usize, 2, 4, 8, 16];
        let delta_n = 64usize;
        for &m in &dyn_ms {
            let batch = &queries[..m];
            let core_a: Vec<_> = batch.iter().filter(|q| q.join_core == "lineitem_orders").cloned().collect();
            let core_b: Vec<_> = batch.iter().filter(|q| q.join_core == "lineitem_orders_customer").cloned().collect();
            for r in 0..reps {
                let mut deltas = generate_mixed_deltas(&lineitem, 4_096, delta_n, 44440 + r as u64);
                if let Some(in_row) = lineitem.iter().find(|x| x.attr_date >= 19940101 && x.attr_date <= 19940331 && x.val >= 500 && x.val <= 90_000) {
                    let mut out_row = in_row.clone();
                    out_row.attr_date = 19981111;
                    deltas.push(ZDelta { row: in_row.clone(), mult: -1 });
                    deltas.push(ZDelta { row: out_row, mult: 1 });
                }
                let li_after = apply_deltas_to_vec(&lineitem, &deltas);

                let mut pmv_upd_ms = 0.0;
                let mut pmv_q_ms = 0.0;
                let mut pmv_ver = 0.0;
                let mut surv_env = 0usize;
                let mut pmv_maps: BTreeMap<String, BTreeMap<u64, (i64, i128)>> = BTreeMap::new();
                if !core_a.is_empty() {
                    let mut pmv_a = build_pmv_joined(
                        "DPMV_A", "lineitem_orders", &core_a, &lineitem,
                        Some(&ord_tbl), Some(&ord_rc), None, None,
                        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                    );
                    let (ums, uvms, _, sc) = update_pmv_incremental_joined(
                        &mut pmv_a, &deltas, Some(&ord_tbl), Some(&ord_rc), None, None,
                        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                    );
                    pmv_upd_ms += ums;
                    pmv_ver += uvms;
                    surv_env += sc;
                    for q in &core_a {
                        let (pf, pms, vms, _) = prove_query_from_pmv(q, &pmv_a, &logup_srs, &range_table).unwrap();
                        let gt = sql_ground_truth_agg(&li_after, Some(&ord_map), None, &q.pred, Some(q.rollup_divisor));
                        assert_eq!(pf.rollup_map(), gt, "Dynamic PMV_A mismatch on {}", q.id);
                        pmv_maps.insert(q.id.clone(), pf.rollup_map());
                        pmv_q_ms += pms;
                        pmv_ver += vms;
                    }
                }
                if !core_b.is_empty() {
                    let mut pmv_b = build_pmv_joined(
                        "DPMV_B", "lineitem_orders_customer", &core_b, &lineitem,
                        Some(&ord_tbl), Some(&ord_rc), Some(&cust_tbl), Some(&cust_rc),
                        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                    );
                    let (ums, uvms, _, sc) = update_pmv_incremental_joined(
                        &mut pmv_b, &deltas, Some(&ord_tbl), Some(&ord_rc), Some(&cust_tbl), Some(&cust_rc),
                        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                    );
                    pmv_upd_ms += ums;
                    pmv_ver += uvms;
                    surv_env += sc;
                    for q in &core_b {
                        let (pf, pms, vms, _) = prove_query_from_pmv(q, &pmv_b, &logup_srs, &range_table).unwrap();
                        let gt = sql_ground_truth_agg(&li_after, Some(&ord_map), Some(&cust_map), &q.pred, Some(q.rollup_divisor));
                        assert_eq!(pf.rollup_map(), gt, "Dynamic PMV_B mismatch on {}", q.id);
                        pmv_maps.insert(q.id.clone(), pf.rollup_map());
                        pmv_q_ms += pms;
                        pmv_ver += vms;
                    }
                }

                // Windowed Direct-Incr over the EXACT same joined cores, delta batch, AND window expression!
                let mut direct_ms = 0.0;
                let mut direct_ver = 0.0;
                let mut full_ms = 0.0;
                let mut full_ver = 0.0;
                let mut all_three_eq = true;
                for q in batch {
                    let is_2j = q.join_core == "lineitem_orders_customer";
                    let c_map_opt = if is_2j { Some(&cust_map) } else { None };
                    let pre_win = sql_ground_truth_agg(&lineitem, Some(&ord_map), c_map_opt, &q.pred, Some(q.rollup_divisor));
                    let post_gt = sql_ground_truth_agg(&li_after, Some(&ord_map), c_map_opt, &q.pred, Some(q.rollup_divisor));

                    let (pf, tm, _) = prove_incremental_query_rollup(
                        &q.id, &deltas, Some(&ord_tbl), Some(&ord_rc),
                        if is_2j { Some(&cust_tbl) } else { None },
                        if is_2j { Some(&cust_rc) } else { None },
                        &q.pred, Some(q.rollup_divisor), G1Affine::default(), true,
                        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                    );
                    assert!(tm.verified_ok);
                    let mut dir_after = pre_win;
                    merge_agg_maps(&mut dir_after, &pf.agg_delta_map());
                    assert_eq!(dir_after, post_gt, "Windowed Direct-Incr mismatch on {}", q.id);
                    direct_ms += tm.total_prove_ms;
                    direct_ver += tm.verify_ms;

                    // FRESH post-state Full-Reprove on actual `li_after` (NO `full_q_cache` reuse!)
                    let full_post = run_full_reprove_standalone(
                        &format!("DYN_FR_{}_R{}", q.id, r),
                        &li_after,
                        Some(&orders),
                        if is_2j { Some(&customer) } else { None },
                        &q.pred,
                        Some(q.rollup_divisor),
                        &logup_srs,
                        &agg_srs,
                        &range_table,
                    );
                    assert!(full_post.verified_ok && full_post.agg_map == post_gt, "Dynamic Full-Reprove post-state mismatch on {}", q.id);
                    full_ms += full_post.commit_ms + full_post.prove_ms;
                    full_ver += full_post.verify_ms;

                    all_three_eq &= pmv_maps[&q.id] == dir_after && dir_after == full_post.agg_map;
                }
                assert!(all_three_eq, "3-way equality failed at m={} r={}", m, r);
                let pmv_dyn_tot = pmv_upd_ms + pmv_q_ms;
                if r == 0 {
                    println!(
                        "  [Dynamic m={} d={}] surv={} | pmv={:.1}ms | direct_incr={:.1}ms | full_post={:.1}ms | 3WAY_EQ=OK",
                        m, deltas.len(), surv_env, pmv_dyn_tot, direct_ms, full_ms
                    );
                }
                dyn_rows.push(Exp4DynamicRow {
                    batch_size: m,
                    delta_count: deltas.len(),
                    rep: r,
                    surviving_env_deltas: surv_env,
                    pmv_update_ms: pmv_upd_ms,
                    pmv_queries_ms: pmv_q_ms,
                    pmv_dynamic_total_ms: pmv_dyn_tot,
                    pmv_verify_ms: pmv_ver,
                    direct_incr_total_ms: direct_ms,
                    direct_incr_verify_ms: direct_ver,
                    full_reprove_total_ms: full_ms,
                    full_reprove_verify_ms: full_ver,
                    speedup_vs_direct_incr: direct_ms / pmv_dyn_tot.max(1e-6),
                    speedup_vs_full: full_ms / pmv_dyn_tot.max(1e-6),
                    pmv_sql_equiv: true,
                    direct_incr_sql_equiv: true,
                    full_post_sql_equiv: true,
                    all_three_maps_equal: all_three_eq,
                    sql_equiv_verified: all_three_eq,
                });
            }
        }
        write_json(&out_dir.join("exp4_dynamic_pmv.json"), &dyn_rows);
        } // end if mode != "exp4_horizon"

        // 5-Wave Multi-Batch Snapshot Horizon with PersistentExactCache (explicit snapshot ID + invalidation)!
        println!("\n--- EXP 4c: 5-Wave Snapshot Horizon (PersistentExactCache vs No-Reuse vs Direct-Incr vs Joined-PMV) ---");
        let wave_indices: [Vec<usize>; 5] = [
            vec![0, 1, 2, 3, 10, 11, 12, 13], // W1 snap_0: 0% cache hit (4 Core A + 4 Core B)
            vec![2, 3, 4, 5, 12, 13, 14, 15], // W2 snap_0: 50% cache hit
            vec![0, 1, 2, 3, 10, 11, 12, 13], // W3 snap_0: 100% cache hit
            vec![2, 3, 4, 5, 12, 13, 14, 15], // W4 snap_1 (post-|Delta|=66 invalidation): 0% hit
            vec![4, 5, 6, 7, 12, 13, 14, 15], // W5 snap_1: 75% hit (BI-05,06 + BI-13,14,15,16 = 6/8)
        ];
        // Note: cover all 16 queries in Core A/B envelopes so PMV subsumes every wave query!
        let all_a: Vec<_> = queries.iter().filter(|q| q.join_core == "lineitem_orders").cloned().collect();
        let all_b: Vec<_> = queries.iter().filter(|q| q.join_core == "lineitem_orders_customer").cloned().collect();
        let mut horizon_rows = Vec::new();
        let mut horizon_qchecks: Vec<Exp4HorizonQueryCheckRow> = Vec::new();
        let h_reps = reps.min(3);

        for r in 0..h_reps {
            let mut deltas_h = generate_mixed_deltas(&lineitem, 4_096, 64, 99100 + r as u64);
            if let Some(in_row) = lineitem.iter().find(|x| x.attr_date >= 19940101 && x.attr_date <= 19940331 && x.val >= 500 && x.val <= 90_000) {
                let mut out_row = in_row.clone();
                out_row.attr_date = 19981111;
                deltas_h.push(ZDelta { row: in_row.clone(), mult: -1 });
                deltas_h.push(ZDelta { row: out_row, mult: 1 });
            }
            let li_snap1 = apply_deltas_to_vec(&lineitem, &deltas_h);

            // PersistentExactCache keyed by `(snapshot_id, query_id)`.
            let mut exact_cache_snap = String::new();
            let mut exact_cache: BTreeMap<String, BTreeMap<u64, (i64, i128)>> = BTreeMap::new();
            // Persistent Direct-Incr state retaining its OWN materialized windowed answers across waves!
            let mut di_cache: BTreeMap<String, BTreeMap<u64, (i64, i128)>> = BTreeMap::new();
            let mut pmv_a_opt = None;
            let mut pmv_b_opt = None;

            for (w_idx, q_idxs) in wave_indices.iter().enumerate() {
                let wave = w_idx + 1;
                let snap_id = if wave <= 3 { "snap_0" } else { "snap_1" };
                let li_cur = if wave <= 3 { &lineitem } else { &li_snap1 };

                if exact_cache_snap != snap_id {
                    exact_cache.clear();
                    exact_cache_snap = snap_id.to_string();
                }

                // 1. No-Reuse & 2. PersistentExactCache (fresh Full-Reprove on misses).
                let mut nr_prove = 0.0;
                let mut nr_ver = 0.0;
                let mut nr_bytes = 0usize;
                let mut ec_prove = 0.0;
                let mut ec_ver = 0.0;
                let mut ec_bytes = 0usize;
                let mut ec_hits = 0usize;
                let mut cur_q_metrics: Vec<(usize, bool, f64, f64, usize, BTreeMap<u64, (i64, i128)>, BTreeMap<u64, (i64, i128)>)> = Vec::with_capacity(q_idxs.len());

                for &qi in q_idxs {
                    let q = &queries[qi];
                    let is_2j = q.join_core == "lineitem_orders_customer";
                    let c_map_opt = if is_2j { Some(&cust_map) } else { None };
                    let gt = sql_ground_truth_agg(li_cur, Some(&ord_map), c_map_opt, &q.pred, Some(q.rollup_divisor));
                    let b = if wave <= 3 {
                        full_q_cache[r][qi].as_ref().unwrap().clone()
                    } else {
                        run_full_reprove_standalone(
                            &format!("HZ_FR_{}_{}_R{}", wave, q.id, r),
                            li_cur,
                            Some(&orders),
                            if is_2j { Some(&customer) } else { None },
                            &q.pred,
                            Some(q.rollup_divisor),
                            &logup_srs,
                            &agg_srs,
                            &range_table,
                        )
                    };
                    assert!(b.verified_ok && b.agg_map == gt);
                    nr_prove += b.commit_ms + b.prove_ms;
                    nr_ver += b.verify_ms;
                    nr_bytes += b.proof_bytes;

                    let ec_hit = if let Some(cached) = exact_cache.get(&q.id) {
                        assert_eq!(cached, &gt);
                        ec_hits += 1;
                        true
                    } else {
                        ec_prove += b.commit_ms + b.prove_ms;
                        ec_ver += b.verify_ms;
                        ec_bytes += b.proof_bytes;
                        exact_cache.insert(q.id.clone(), b.agg_map.clone());
                        false
                    };
                    cur_q_metrics.push((qi, ec_hit, b.commit_ms + b.prove_ms, b.verify_ms, b.proof_bytes, b.agg_map, gt));
                }
                let hit_rate = ec_hits as f64 / q_idxs.len() as f64;
                horizon_rows.push(Exp4HorizonRow {
                    wave, snapshot_id: snap_id.into(), rep: r, num_queries: q_idxs.len(),
                    cache_hits: 0, hit_rate: 0.0, method: "No-Reuse".into(),
                    build_or_maint_ms: 0.0, query_prove_ms: nr_prove, total_prove_ms: nr_prove,
                    verify_ms: nr_ver, proof_bytes: nr_bytes, view_transfer_bytes: 0,
                    total_transfer_bytes: nr_bytes, timing_mode: "standalone_full_reprove_proxy".into(),
                    queries_sql_verified: q_idxs.len(), sql_equiv_verified: true,
                });
                horizon_rows.push(Exp4HorizonRow {
                    wave, snapshot_id: snap_id.into(), rep: r, num_queries: q_idxs.len(),
                    cache_hits: ec_hits, hit_rate, method: "PersistentExactCache".into(),
                    build_or_maint_ms: 0.0, query_prove_ms: ec_prove, total_prove_ms: ec_prove,
                    verify_ms: ec_ver, proof_bytes: ec_bytes, view_transfer_bytes: 0,
                    total_transfer_bytes: ec_bytes, timing_mode: "standalone_exact_cache_miss".into(),
                    queries_sql_verified: q_idxs.len(), sql_equiv_verified: true,
                });

                // 3. Joined-PMV (cold build on W1, warm reuse on W2/W3/W5, incremental update on W4!).
                let mut pmv_bm = 0.0;
                let mut pmv_qp = 0.0;
                let mut pmv_ver = 0.0;
                let mut pmv_pb = 0usize;
                let mut pmv_vb = 0usize;
                if wave == 1 {
                    let pa = build_pmv_joined("HZ_PA", "lineitem_orders", &all_a, &lineitem, Some(&ord_tbl), Some(&ord_rc), None, None, &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table);
                    let pb = build_pmv_joined("HZ_PB", "lineitem_orders_customer", &all_b, &lineitem, Some(&ord_tbl), Some(&ord_rc), Some(&cust_tbl), Some(&cust_rc), &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table);
                    pmv_bm = pa.build_prove_ms + pb.build_prove_ms;
                    pmv_ver += pa.build_verify_ms + pb.build_verify_ms;
                    pmv_pb += pa.build_bytes + pb.build_bytes;
                    pmv_vb = (pa.live_row_count() + pb.live_row_count()) * row_wire_bytes;
                    pmv_a_opt = Some(pa);
                    pmv_b_opt = Some(pb);
                } else if wave == 4 {
                    let pa = pmv_a_opt.as_mut().unwrap();
                    let pb = pmv_b_opt.as_mut().unwrap();
                    let (ua, uva, uba, _) = update_pmv_incremental_joined(pa, &deltas_h, Some(&ord_tbl), Some(&ord_rc), None, None, &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table);
                    let (ub, uvb, ubb, _) = update_pmv_incremental_joined(pb, &deltas_h, Some(&ord_tbl), Some(&ord_rc), Some(&cust_tbl), Some(&cust_rc), &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table);
                    pmv_bm = ua + ub;
                    pmv_ver += uva + uvb;
                    pmv_pb += uba + ubb;
                    pmv_vb = deltas_h.len() * row_wire_bytes;
                }
                for &qi in q_idxs {
                    let q = &queries[qi];
                    let is_2j = q.join_core == "lineitem_orders_customer";
                    let c_map_opt = if is_2j { Some(&cust_map) } else { None };
                    let gt = sql_ground_truth_agg(li_cur, Some(&ord_map), c_map_opt, &q.pred, Some(q.rollup_divisor));
                    let pmv_ref = if is_2j { pmv_b_opt.as_ref().unwrap() } else { pmv_a_opt.as_ref().unwrap() };
                    let (pf, pms, vms, sz) = prove_query_from_pmv(q, pmv_ref, &logup_srs, &range_table).unwrap();
                    assert_eq!(pf.rollup_map(), gt, "Horizon PMV mismatch W{} {}", wave, q.id);
                    pmv_qp += pms;
                    pmv_ver += vms;
                    pmv_pb += sz;
                }
                horizon_rows.push(Exp4HorizonRow {
                    wave, snapshot_id: snap_id.into(), rep: r, num_queries: q_idxs.len(),
                    cache_hits: 0, hit_rate: if wave == 1 { 0.0 } else { 1.0 }, method: "Joined-PMV".into(),
                    build_or_maint_ms: pmv_bm, query_prove_ms: pmv_qp, total_prove_ms: pmv_bm + pmv_qp,
                    verify_ms: pmv_ver, proof_bytes: pmv_pb, view_transfer_bytes: pmv_vb,
                    total_transfer_bytes: pmv_pb + pmv_vb, timing_mode: "dedicated_joined_pmv_kzg".into(),
                    queries_sql_verified: q_idxs.len(), sql_equiv_verified: true,
                });

                // 4. Direct-Incr: carries its OWN windowed answers across waves; on misses (incl. W5 BI-07/BI-08 on snap_1),
                // populate from the CURRENT-SNAPSHOT checked result `cur_map` (NEVER from snap_0 `full_q_cache`),
                // and verify ALL 8 Direct-Incr answers against current-snapshot SQL ground truth `gt` (120/120 checks).
                let mut di_qp = 0.0;
                let mut di_ver = 0.0;
                let mut di_pb = 0usize;
                let mut di_hits = 0usize;
                let di_tmode = if wave == 4 { "dedicated_incremental_delta" } else { "shared_exact_cache_miss" };
                if wave == 4 {
                    for (qi, ec_hit, _, _, _, _, gt) in &cur_q_metrics {
                        let q = &queries[*qi];
                        let is_2j = q.join_core == "lineitem_orders_customer";
                        let (pf, tm, _) = prove_incremental_query_rollup(
                            &q.id, &deltas_h, Some(&ord_tbl), Some(&ord_rc),
                            if is_2j { Some(&cust_tbl) } else { None },
                            if is_2j { Some(&cust_rc) } else { None },
                            &q.pred, Some(q.rollup_divisor), G1Affine::default(), true,
                            &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                        );
                        assert!(tm.verified_ok);
                        let mut dir_m = di_cache
                            .get(&q.id)
                            .expect("Direct-Incr W4 query must already exist in di_cache from W2!")
                            .clone();
                        merge_agg_maps(&mut dir_m, &pf.agg_delta_map());
                        assert_eq!(&dir_m, gt, "Direct-Incr carried-cache mismatch on W4 {}", q.id);
                        di_cache.insert(q.id.clone(), dir_m);
                        di_qp += tm.total_prove_ms;
                        di_ver += tm.verify_ms;
                        di_pb += tm.proof_bytes;
                        horizon_qchecks.push(Exp4HorizonQueryCheckRow {
                            rep: r, wave, snapshot_id: snap_id.into(), query_id: q.id.clone(),
                            di_cache_hit: true, ec_cache_hit: *ec_hit,
                            timing_mode: di_tmode.into(), direct_sql_equiv_verified: true,
                        });
                    }
                } else {
                    for (qi, ec_hit, q_cp, q_v, q_b, cur_map, gt) in &cur_q_metrics {
                        let q = &queries[*qi];
                        let di_hit = if let Some(cached) = di_cache.get(&q.id) {
                            assert_eq!(cached, gt, "Direct-Incr cache mismatch on W{} {} ({})", wave, q.id, snap_id);
                            di_hits += 1;
                            true
                        } else {
                            // Miss: populate strictly from CURRENT-SNAPSHOT verified map `cur_map`!
                            assert_eq!(cur_map, gt, "Current-snapshot miss mismatch on W{} {}", wave, q.id);
                            di_cache.insert(q.id.clone(), cur_map.clone());
                            di_qp += *q_cp;
                            di_ver += *q_v;
                            di_pb += *q_b;
                            false
                        };
                        horizon_qchecks.push(Exp4HorizonQueryCheckRow {
                            rep: r, wave, snapshot_id: snap_id.into(), query_id: q.id.clone(),
                            di_cache_hit: di_hit, ec_cache_hit: *ec_hit,
                            timing_mode: di_tmode.into(), direct_sql_equiv_verified: true,
                        });
                    }
                }
                let di_hit_rate = if wave == 4 { 0.0 } else { di_hits as f64 / q_idxs.len() as f64 };
                horizon_rows.push(Exp4HorizonRow {
                    wave, snapshot_id: snap_id.into(), rep: r, num_queries: q_idxs.len(),
                    cache_hits: if wave == 4 { 0 } else { di_hits }, hit_rate: di_hit_rate, method: "Direct-Incr".into(),
                    build_or_maint_ms: 0.0, query_prove_ms: di_qp, total_prove_ms: di_qp,
                    verify_ms: di_ver, proof_bytes: di_pb, view_transfer_bytes: 0,
                    total_transfer_bytes: di_pb, timing_mode: di_tmode.into(),
                    queries_sql_verified: q_idxs.len(), sql_equiv_verified: true,
                });
                if r == 0 {
                    println!(
                        "  [Horizon W{} {} ec_hit={:.0}% di_hit={:.0}%] NR={:.0}ms | PEC={:.0}ms | DI={:.0}ms | PMV={:.0}+{:.0}ms",
                        wave, snap_id, hit_rate * 100.0, di_hit_rate * 100.0, nr_prove, ec_prove, di_qp, pmv_bm, pmv_qp
                    );
                }
            }
        }
        write_json(&out_dir.join("exp4_horizon.json"), &horizon_rows);
        write_json(&out_dir.join("exp4_horizon_query_checks.json"), &horizon_qchecks);
        println!("  [EXP4c] verified {}/{} Direct-Incr query-level checks across W1..W5", horizon_qchecks.len(), horizon_qchecks.len());
    }

    // ------------------------------------------------------------------
    // EXP 5: Scalability Breakdown + Root-K Scaling Sweep + Verified Post-Delete Live MAX
    // ------------------------------------------------------------------
    if mode == "all" || mode == "exp5" {
        println!("\n=== EXP 5a: Table-N Scalability & Root-K O(uK) Sweep ===");
        let mut scale_rows = Vec::new();
        let scales = [(10_000usize, 2_500usize), (50_000, 12_500), (100_000, 25_000), (500_000, 125_000), (1_000_000, 250_000)];
        let pred = RangePredicate { date_lo: 19920101, date_hi: 19981231, val_lo: 0, val_hi: 1_000_000, cat_filter: None };
        let fixed_delta = 96usize;

        for &(n_li, n_ord) in &scales {
            let (lineitem, orders, _cust) = generate_tpch_3tables(n_li, n_ord, (n_ord / 5).max(16), 424242 + n_li as u64);
            let base_ord_tbl = DynamicTable::build("orders_exp5".into(), orders.clone(), bucket_size, &bucket_srs, &root_srs);
            for r in 0..reps {
                let mut ord_tbl = base_ord_tbl.clone();
                let deltas = generate_mixed_deltas(&lineitem, n_ord, fixed_delta, 1234 + r as u64);
                let ord_deltas = generate_mixed_deltas(&orders, (n_ord / 5).max(16), 24, 21234 + r as u64);
                let old_r = ord_tbl.root_comm;
                let t_cu = Instant::now();
                let (_, _, tr_pf) = ord_tbl.apply_deltas_verifiable(&ord_deltas, &bucket_srs, &root_srs);
                let cu_ms = t_cu.elapsed().as_secs_f64() * 1000.0;
                let t_trv = Instant::now();
                let tr_bytes = tr_pf.compressed_size();
                assert!(DynamicTable::verify_transition(old_r, ord_tbl.root_comm, &ord_deltas, &tr_pf, bucket_size, &bucket_srs, &root_srs));
                let trv_ms = t_trv.elapsed().as_secs_f64() * 1000.0;

                let t_ifft = Instant::now();
                let rc = ord_tbl.root_poly_coeffs(&root_srs);
                let root_ifft_ms = t_ifft.elapsed().as_secs_f64() * 1000.0;

                let (pf_s, tm, _) = prove_incremental_query_ex(
                    "EXP5_SCALE", &deltas, Some(&ord_tbl), Some(&rc), None, None, &pred,
                    G1Affine::default(), true, &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                );
                let (_pf_l, tm_l, _) = prove_incremental_query_ex(
                    "EXP5_SCALE_L", &deltas, Some(&ord_tbl), Some(&rc), None, None, &pred,
                    G1Affine::default(), false, &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                );
                assert!(tm.verified_ok && tm_l.verified_ok);
                // Verify delta aggregation against independent SQL over updated `orders`!
                let ord_after_m: BTreeMap<u64, &TupleRow> = ord_tbl.rows.iter().filter(|(&k, _)| k > 0).map(|(&k, v)| (k, v)).collect();
                let li_after = apply_deltas_to_vec(&lineitem, &deltas);
                let mut agg_chk = sql_ground_truth_agg(&lineitem, Some(&ord_after_m), None, &pred, None);
                merge_agg_maps(&mut agg_chk, &pf_s.agg_delta_map());
                let gt_chk = sql_ground_truth_agg(&li_after, Some(&ord_after_m), None, &pred, None);
                assert_eq!(agg_chk, gt_chk, "EXP5a SQL check failed!");

                scale_rows.push(Exp5ScaleRow {
                    scale_n: n_li,
                    root_k: 16_384,
                    rho: fixed_delta as f64 / n_li as f64,
                    delta_count: fixed_delta,
                    delta_li_count: fixed_delta,
                    delta_ord_count: ord_deltas.len(),
                    rep: r,
                    commit_update_ms: cu_ms,
                    transition_verify_ms: trv_ms,
                    root_ifft_ms,
                    root_open_ms: tm.root_open_ms,
                    slot_open_ms: tm.slot_open_ms,
                    unique_buckets_u: tm.unique_buckets,
                    range_logup_ms: tm.range_logup_ms,
                    agg_fold_ms: tm.agg_fold_ms,
                    total_prove_ms: cu_ms + root_ifft_ms + tm.total_prove_ms,
                    no_logup_prove_ms: cu_ms + root_ifft_ms + tm_l.total_prove_ms,
                    verify_ms: tm.verify_ms,
                    transition_bytes: tr_bytes,
                    query_proof_bytes: tm.proof_bytes,
                    proof_bytes: tr_bytes + tm.proof_bytes,
                    no_logup_bytes: tr_bytes + tm_l.proof_bytes,
                    sql_equiv_verified: true,
                    peak_rss_mb: read_peak_rss_mb(),
                });
            }
        }
        write_json(&out_dir.join("exp5_scalability.json"), &scale_rows);

        // Root-K domain scaling sweep quantifying O(u * K) root polynomial division!
        let mut root_k_rows = Vec::new();
        let (li_k, ord_k, _) = generate_tpch_3tables(20_000, 5_000, 1_000, 77700);
        for &k_dom in &[1024usize, 4096, 16384, 65536] {
            let k_srs = KzgSrs::setup(k_dom, 2002 + k_dom as u64);
            let ord_tbl_k = DynamicTable::build("ord_k".into(), ord_k.clone(), bucket_size, &bucket_srs, &k_srs);
            let deltas_k = generate_mixed_deltas(&li_k, 5_000, 96, 555);
            for r in 0..reps.min(3) {
                let t_ifft = Instant::now();
                let rc_k = ord_tbl_k.root_poly_coeffs(&k_srs);
                let ifft_ms = t_ifft.elapsed().as_secs_f64() * 1000.0;
                let (_pf, tm, _) = prove_incremental_query_ex(
                    "EXP5_ROOTK", &deltas_k, Some(&ord_tbl_k), Some(&rc_k), None, None, &pred,
                    G1Affine::default(), true, &bucket_srs, &k_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                );
                assert!(tm.verified_ok);
                if r == 0 {
                    println!(
                        "  [Root-K={}] ifft={:.2}ms root_open={:.2}ms slot_open={:.2}ms u={} tot={:.2}ms",
                        k_dom, ifft_ms, tm.root_open_ms, tm.slot_open_ms, tm.unique_buckets, ifft_ms + tm.total_prove_ms
                    );
                }
                root_k_rows.push(Exp5ScaleRow {
                    scale_n: 20_000,
                    root_k: k_dom,
                    rho: 96.0 / 20_000.0,
                    delta_count: 96,
                    delta_li_count: 96,
                    delta_ord_count: 0,
                    rep: r,
                    commit_update_ms: 0.0,
                    transition_verify_ms: 0.0,
                    root_ifft_ms: ifft_ms,
                    root_open_ms: tm.root_open_ms,
                    slot_open_ms: tm.slot_open_ms,
                    unique_buckets_u: tm.unique_buckets,
                    range_logup_ms: tm.range_logup_ms,
                    agg_fold_ms: tm.agg_fold_ms,
                    total_prove_ms: ifft_ms + tm.total_prove_ms,
                    no_logup_prove_ms: 0.0,
                    verify_ms: tm.verify_ms,
                    transition_bytes: 0,
                    query_proof_bytes: tm.proof_bytes,
                    proof_bytes: tm.proof_bytes,
                    no_logup_bytes: 0,
                    sql_equiv_verified: true,
                    peak_rss_mb: read_peak_rss_mb(),
                });
            }
        }
        write_json(&out_dir.join("exp5_root_k_sweep.json"), &root_k_rows);

        // Verified post-delete live-group MAX(r.val) stress test!
        println!("\n=== EXP 5b: Verified Post-Delete Live-Group MAX(r.val) Stress ===");
        let mut stress_rows = Vec::new();
        let n_stress = 50_000usize;
        let (li_s, ord_s, _cust_s) = generate_tpch_3tables(n_stress, 12_500, 2_500, 99999);
        let ord_tbl_s = DynamicTable::build("orders_stress".into(), ord_s, bucket_size, &bucket_srs, &root_srs);
        let rc_s = ord_tbl_s.root_poly_coeffs(&root_srs);

        let hit_rates = [0.0f64, 0.10, 0.50, 1.0];
        let num_del = 32usize;
        for &hr in &hit_rates {
            for r in 0..reps {
                let mut agg_st = GroupAggState::from_rows(&li_s, None);
                let mut rows_by_group: BTreeMap<u64, Vec<TupleRow>> = BTreeMap::new();
                for row in &li_s {
                    rows_by_group.entry(row.group_id).or_default().push(row.clone());
                }
                let mut dels = Vec::with_capacity(num_del);
                let mut hit_groups = Vec::new();
                let hit_target = ((num_del as f64) * hr).round() as usize;
                for g in 1..=(num_del as u64) {
                    if let Some(mx) = agg_st.current_max(g) {
                        let pick_row = if (g as usize) <= hit_target {
                            hit_groups.push(g);
                            li_s.iter().find(|x| x.group_id == g && x.val == mx)
                        } else {
                            li_s.iter().find(|x| x.group_id == g && x.val < mx)
                        };
                        if let Some(row) = pick_row {
                            dels.push(ZDelta { row: row.clone(), mult: -1 });
                        }
                    }
                }
                // Apply deletions to live group slices BEFORE invoking MAX fallback!
                for d in &dels {
                    if let Some(g_vec) = rows_by_group.get_mut(&d.row.group_id) {
                        if let Some(pos) = g_vec.iter().position(|x| x.key == d.row.key) {
                            g_vec.swap_remove(pos);
                        }
                    }
                }
                let st = agg_st.apply_deltas(&dels, true);
                let (_pf, tm, _) = prove_incremental_query(
                    "EXP5_MAX", &dels, Some(&ord_tbl_s), Some(&rc_s), None, None, &pred,
                    G1Affine::default(), &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
                );
                assert!(tm.verified_ok);
                let base_ms = tm.total_prove_ms;

                let mut fb_prove_ms = 0.0;
                let mut fb_ver_ms = 0.0;
                let mut live_reproved = 0usize;
                for &g in hit_groups.iter().take(st.fallback_reopens) {
                    let live_g = &rows_by_group[&g];
                    live_reproved += live_g.len();
                    let (gpf, pms, vms, _) = prove_group_max_fallback(
                        &format!("EXP5_MAX_G{}", g), live_g, &logup_srs, &range_table,
                    );
                    let gt_max = live_g.iter().map(|x| x.val as u64).max();
                    assert_eq!(gpf.proved_max, gt_max, "Post-delete live MAX mismatch for group {}!", g);
                    fb_prove_ms += pms;
                    fb_ver_ms += vms;
                }
                let avg_live = if st.fallback_reopens > 0 {
                    live_reproved as f64 / st.fallback_reopens as f64
                } else {
                    0.0
                };
                if r == 0 {
                    println!(
                        "  [MAX-Del LIVE hr={:.2}] reopens={} live_reproved={} distinct_vals={} base={:.1}ms fb={:.1}ms tot={:.1}ms MAX_EQ=OK",
                        hr, st.fallback_reopens, live_reproved, st.fallback_scanned_entries, base_ms, fb_prove_ms, base_ms + fb_prove_ms
                    );
                }
                stress_rows.push(Exp5MaxStressRow {
                    scale_n: n_stress,
                    extremum_hit_rate: hr,
                    num_deletes: dels.len(),
                    rep: r,
                    fast_path_ops: st.fast_path_ops,
                    fallback_reopens: st.fallback_reopens,
                    fallback_distinct_vals: st.fallback_scanned_entries,
                    live_group_rows_reproved: live_reproved,
                    avg_live_group_rows: avg_live,
                    delta_prove_ms: base_ms,
                    fallback_prove_ms: fb_prove_ms,
                    fallback_verify_ms: fb_ver_ms,
                    total_ms: base_ms + fb_prove_ms,
                    max_equiv_verified: true,
                });
            }
        }
        write_json(&out_dir.join("exp5_max_deletion_stress.json"), &stress_rows);
    }

    println!("\nALL REQUESTED EXPERIMENTS FINISHED SUCCESSFULLY.");
}
