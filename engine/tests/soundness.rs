use ark_bn254::{Fr, G1Affine, G1Projective};
use ark_ec::CurveGroup;
use ark_ff::{One, Zero};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use std::collections::BTreeMap;
use veridelta::baselines::{
    apply_deltas_to_vec, run_merkle_gap_query, sort_merge_relational_agg, sql_ground_truth_agg,
    verify_merkle_from_wire_bytes, ChunkedTableState, MerkleFactState, MerkleGapProofBundle,
    MerkleGapTable,
};
use veridelta::commit::{commit_delta_batch, DynamicTable, KzgSrs, ReverseFkTable};
use veridelta::lookup::{
    prove_logup_fixed, prove_permutation, prove_sorted_permutation, verify_permutation,
    verify_sorted_permutation, FixedRangeTable,
};
use veridelta::optimizer::{
    exhaustive_optimal_plan, optimize_join_plan, CalibratedCostModel, OptimizerMode,
};
use veridelta::pmv::{
    build_pmv, build_pmv_joined, prove_query_from_pmv, update_pmv_incremental,
    update_pmv_incremental_joined, verify_pmv_reuse, BIQuery,
};
use veridelta::prover::{
    fold_agg_triples, merge_agg_maps, prove_batch_sort_merge, prove_group_max_fallback,
    prove_incremental_query, prove_incremental_query_ex, prove_incremental_query_rollup,
    run_verified_bilateral_epoch, run_verified_bilateral_epoch_chained, verify_batch_sort_merge,
    verify_group_max_fallback, verify_incremental_query, verify_veridelta_from_wire_bytes,
    ClientAuditorCheckpoint,
};
use veridelta::tpch::{
    bi_dashboard_16_queries, generate_mixed_deltas, generate_tpch_3tables, plan_flip_22_workloads,
};
use veridelta::types::{
    day_offset_to_yyyymmdd, yyyymmdd_to_day_offset, FsTranscript, RangePredicate, TupleRow,
    ZDelta, TPCH_TOTAL_DAYS,
};

#[test]
fn calendar_roundtrip_and_nonempty_tpch_dates() {
    for d in 0..TPCH_TOTAL_DAYS {
        let ymd = day_offset_to_yyyymmdd(d);
        assert_eq!(yyyymmdd_to_day_offset(ymd), d);
        assert!((19920101..=19981231).contains(&ymd));
    }
    let (li, ord, cust) = generate_tpch_3tables(512, 128, 32, 777);
    assert_eq!(li.len(), 512);
    assert_eq!(ord.len(), 128);
    assert_eq!(cust.len(), 32);
    let q3 = RangePredicate {
        date_lo: 19950315,
        date_hi: 19981231,
        val_lo: 0,
        val_hi: 1_000_000,
        cat_filter: Some(1),
    };
    let q14 = RangePredicate {
        date_lo: 19950901,
        date_hi: 19950930,
        val_lo: 0,
        val_hi: 1_000_000,
        cat_filter: None,
    };
    assert!(li.iter().filter(|r| q3.matches(r)).count() > 0);
    assert!(li.iter().filter(|r| q14.matches(r)).count() > 0);
}

#[test]
fn pareto_dp_matches_exhaustive_oracle_on_all_22_workloads() {
    let model = CalibratedCostModel::default();
    for (wid, tables) in plan_flip_22_workloads() {
        let dp_plan = optimize_join_plan(&tables, OptimizerMode::VeriDeltaOpt, &model);
        let ex_plan = exhaustive_optimal_plan(&tables, &model);
        let gap = (dp_plan.est_cost() - ex_plan.est_cost()).abs() / ex_plan.est_cost().max(1e-9);
        assert!(
            gap < 1e-6,
            "Pareto DP suboptimality on {}: dp={} exhaustive={}",
            wid,
            dp_plan.est_cost(),
            ex_plan.est_cost()
        );
    }
}

#[test]
fn soundness_valid_and_seventeen_adversarial_attacks() {
    let bucket_srs = KzgSrs::setup(64, 11);
    let root_srs = KzgSrs::setup(128, 22);
    let logup_srs = KzgSrs::setup(4096, 33);
    let agg_srs = KzgSrs::setup(128, 44);
    let delta_srs = KzgSrs::setup(128, 55);
    let range_table = FixedRangeTable::new(&logup_srs);

    let (lineitem, orders, customer) = generate_tpch_3tables(512, 128, 32, 777);
    let ord_tbl =
        DynamicTable::build("orders".into(), orders.clone(), 64, &bucket_srs, &root_srs);
    let cust_tbl =
        DynamicTable::build("customer".into(), customer.clone(), 64, &bucket_srs, &root_srs);
    let rc_ord = ord_tbl.root_poly_coeffs(&root_srs);
    let rc_cust = cust_tbl.root_poly_coeffs(&root_srs);

    let pred = RangePredicate {
        date_lo: 19920101,
        date_hi: 19981231,
        val_lo: 0,
        val_hi: 1_000_000,
        cat_filter: None,
    };

    let deltas = generate_mixed_deltas(&lineitem, 128, 24, 888);
    let delta_comm = commit_delta_batch(&deltas, &delta_srs);
    let old_agg = G1Affine::default();
    let old_ord_root = ord_tbl.root_comm;
    let cust_root = cust_tbl.root_comm;

    let (valid_proof, timing, _new_agg) = prove_incremental_query(
        "TEST_Q",
        &deltas,
        Some(&ord_tbl),
        Some(&rc_ord),
        Some(&cust_tbl),
        Some(&rc_cust),
        &pred,
        old_agg,
        &bucket_srs,
        &root_srs,
        &agg_srs,
        &logup_srs,
        &delta_srs,
        &range_table,
    );
    assert!(timing.verified_ok && timing.num_matched > 0);

    // Also verify VeriDelta-Light (`enable_logup = false`) AND Merkle-Gap-IVM agree bit-exactly!
    let (light_pf, light_tm, _) = prove_incremental_query_ex(
        "TEST_Q_LIGHT",
        &deltas,
        Some(&ord_tbl),
        Some(&rc_ord),
        Some(&cust_tbl),
        Some(&rc_cust),
        &pred,
        old_agg,
        false,
        &bucket_srs,
        &root_srs,
        &agg_srs,
        &logup_srs,
        &delta_srs,
        &range_table,
    );
    assert!(light_tm.verified_ok);
    assert_eq!(valid_proof.agg_delta_map(), light_pf.agg_delta_map());
    let om = MerkleGapTable::build("ord".into(), orders.clone());
    let cm = MerkleGapTable::build("cust".into(), customer.clone());
    let mk = run_merkle_gap_query(&deltas, Some(&om), Some(&cm), &pred, None, 0.0);
    assert!(mk.verified_ok);
    assert_eq!(mk.agg_map, valid_proof.agg_delta_map());

    // Attack 1: Omitted join match.
    let mut atk1 = valid_proof.clone();
    if let Some(pos) = atk1.hop1_entries.iter().position(|x| x.0) {
        atk1.hop1_entries[pos].0 = false;
        assert!(!verify_incremental_query(
            &atk1, 2, old_ord_root, cust_root, delta_comm, old_agg, &pred,
            &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
        ));
    }

    // Attack 2: Forged tuple payload.
    let mut atk2 = valid_proof.clone();
    atk2.hop1_entries[0].2.payload_fr += Fr::one();
    assert!(!verify_incremental_query(
        &atk2, 2, old_ord_root, cust_root, delta_comm, old_agg, &pred,
        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
    ));

    // Attack 3: Stale snapshot root mismatch.
    let mut ord_clone = ord_tbl.clone();
    let upd = vec![ZDelta {
        row: TupleRow {
            key: 9999,
            fk: 2,
            group_id: 1,
            val: 42,
            attr_date: 19950101,
            attr_cat: 0,
            aux: 1,
        },
        mult: 1,
    }];
    let _ = ord_clone.apply_deltas(&upd, &bucket_srs, &root_srs);
    assert!(!verify_incremental_query(
        &valid_proof, 2, ord_clone.root_comm, cust_root, delta_comm, old_agg, &pred,
        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
    ));

    // Attack 4: Flipped Z-Set sign (naive).
    let mut atk4 = valid_proof.clone();
    atk4.agg_delta_triples[0].sum = -atk4.agg_delta_triples[0].sum;
    assert!(!verify_incremental_query(
        &atk4, 2, old_ord_root, cust_root, delta_comm, old_agg, &pred,
        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
    ));

    // Attack 5: Out-of-envelope PMV subsumption + tampered rollup_comm.
    let q_in = BIQuery {
        id: "Q_IN".into(),
        join_core: "lo".into(),
        pred: RangePredicate {
            date_lo: 19940101,
            date_hi: 19950101,
            val_lo: 100,
            val_hi: 90_000,
            cat_filter: None,
        },
        rollup_divisor: 30,
    };
    let q_wide = BIQuery {
        id: "Q_WIDE".into(),
        join_core: "lo".into(),
        pred: RangePredicate {
            date_lo: 19920101,
            date_hi: 19960101,
            val_lo: 0,
            val_hi: 999_999,
            cat_filter: None,
        },
        rollup_divisor: 30,
    };
    let pmv = build_pmv("PMV_T", "lo", &[q_in.clone()], &lineitem, &logup_srs, &range_table);
    let (mut pmv_pf, _, _, _) =
        prove_query_from_pmv(&q_in, &pmv, &logup_srs, &range_table).expect("valid subsumption");
    assert!(verify_pmv_reuse(
        &pmv_pf, &pmv.slots, &pmv.view_comms, &q_in.pred, &pmv.envelope, q_in.rollup_divisor,
        &logup_srs, &range_table
    ));
    assert!(prove_query_from_pmv(&q_wide, &pmv, &logup_srs, &range_table).is_none());
    pmv_pf.rollup_pairs[0].sum += 1;
    assert!(!verify_pmv_reuse(
        &pmv_pf, &pmv.slots, &pmv.view_comms, &q_in.pred, &pmv.envelope, q_in.rollup_divisor,
        &logup_srs, &range_table
    ));

    // Attack 6: Forged LogUp range table commitment.
    let mut atk6 = valid_proof.clone();
    atk6.range_logup.as_mut().unwrap().comm_table_vals = G1Affine::default();
    assert!(!verify_incremental_query(
        &atk6, 2, old_ord_root, cust_root, delta_comm, old_agg, &pred,
        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
    ));

    // Attack 7: Forged LogUp sum bypassing sumcheck.
    let mut atk7 = valid_proof.clone();
    atk7.range_logup.as_mut().unwrap().sum_q = Fr::zero();
    atk7.range_logup.as_mut().unwrap().sum_t = Fr::zero();
    assert!(!verify_incremental_query(
        &atk7, 2, old_ord_root, cust_root, delta_comm, old_agg, &pred,
        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
    ));

    // Attack 8: Zero-accumulator permutation forgery.
    {
        let inp = vec![Fr::from(1u64), Fr::from(2u64), Fr::from(3u64)];
        let out_bad = vec![Fr::from(9u64), Fr::from(8u64), Fr::from(7u64)];
        let mut p =
            prove_permutation(&inp, &out_bad, &bucket_srs, &mut FsTranscript::new(b"atk8"));
        p.comm_acc = G1Affine::default();
        p.comm_h = G1Affine::default();
        p.eval_acc = Fr::zero();
        p.eval_acc_next = Fr::zero();
        p.eval_h = Fr::zero();
        p.open_acc = G1Affine::default();
        p.open_acc_next = G1Affine::default();
        p.open_h = G1Affine::default();
        assert!(!verify_permutation(&p, &bucket_srs, &mut FsTranscript::new(b"atk8")));
    }

    // Attack 9 (ADAPTIVE): Tampered degree-shift commitment rejected by pairing check.
    let mut atk9 = valid_proof.clone();
    atk9.range_logup.as_mut().unwrap().comm_iq_shift = G1Affine::default();
    assert!(!verify_incremental_query(
        &atk9, 2, old_ord_root, cust_root, delta_comm, old_agg, &pred,
        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
    ));

    // Attack 10 (ADAPTIVE): Flipped Z-Set sign WITH recomputed aggregate commitments.
    let mut atk10 = valid_proof.clone();
    atk10.agg_delta_triples[0].sum = -atk10.agg_delta_triples[0].sum;
    atk10.delta_agg_comm = fold_agg_triples(&atk10.agg_delta_triples, &agg_srs);
    atk10.new_agg_comm = (G1Projective::from(atk10.old_agg_comm)
        + G1Projective::from(atk10.delta_agg_comm))
    .into_affine();
    assert!(!verify_incremental_query(
        &atk10, 2, old_ord_root, cust_root, delta_comm, old_agg, &pred,
        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
    ));

    // Attack 11 (ADAPTIVE): Dummy [0] LogUp bypassing comm_queries binding.
    let mut atk11 = valid_proof.clone();
    let mut tr_d = FsTranscript::new(b"TEST_Q");
    tr_d.absorb_u64(b"num_joins", 2);
    tr_d.absorb_g1(b"base_root_hop1", &old_ord_root);
    tr_d.absorb_g1(b"base_root_hop2", &cust_root);
    tr_d.absorb_g1(b"comm_deltas", &delta_comm);
    tr_d.absorb_g1(b"old_agg_comm", &old_agg);
    veridelta::prover::absorb_predicate(&mut tr_d, &pred);
    atk11.range_logup = Some(prove_logup_fixed(&[0], &range_table, &logup_srs, &mut tr_d));
    assert!(!verify_incremental_query(
        &atk11, 2, old_ord_root, cust_root, delta_comm, old_agg, &pred,
        &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
    ));

    // Attack 12 (UPGRADED): Genuine self-consistent PermutationProof of unsorted [6, 2, 4]
    // substituted into MonotonicSortProof must be rejected!
    {
        let unsorted = vec![6u64, 2, 4];
        let sorted = vec![2u64, 4, 6];
        let ms_ok = prove_sorted_permutation(
            &unsorted,
            &sorted,
            &logup_srs,
            &range_table,
            &mut FsTranscript::new(b"ms_ok"),
        );
        assert!(verify_sorted_permutation(
            &ms_ok,
            &logup_srs,
            &range_table,
            &mut FsTranscript::new(b"ms_ok")
        ));
        let mut ms_unsorted = ms_ok.clone();
        let u_fr = vec![Fr::from(6u64), Fr::from(2u64), Fr::from(4u64)];
        ms_unsorted.perm_proof =
            prove_permutation(&u_fr, &u_fr, &logup_srs, &mut FsTranscript::new(b"ms_ok"));
        assert!(
            !verify_sorted_permutation(
                &ms_unsorted,
                &logup_srs,
                &range_table,
                &mut FsTranscript::new(b"ms_ok")
            ),
            "Attack 12 (self-consistent unsorted [6,2,4] permutation) must be rejected"
        );
    }

    // Attack 13: Mod-r wraparound `[r - 5, 2]` rejected by boundary range check `first_val < 2^24`.
    {
        let ms_ok = prove_sorted_permutation(
            &[2u64, 5],
            &[2u64, 5],
            &logup_srs,
            &range_table,
            &mut FsTranscript::new(b"atk13"),
        );
        let mut ms_wrap = ms_ok.clone();
        ms_wrap.first_val = (1u64 << 24) + 5; // outside 24-bit integer bound
        assert!(
            !verify_sorted_permutation(
                &ms_wrap,
                &logup_srs,
                &range_table,
                &mut FsTranscript::new(b"atk13")
            ),
            "Attack 13 (out-of-range / mod-r wraparound endpoint) must be rejected"
        );
    }

    // Attack 14: Unbound BatchSortMergeProof (wrong input commitment) + GroupMaxFallback forgery!
    {
        let (bsm_ok, _, _, _) =
            prove_batch_sort_merge("BSM", &lineitem[..32], &pred, &logup_srs, &agg_srs, &range_table);
        assert!(verify_batch_sort_merge(
            "BSM", &bsm_ok, &bsm_ok.input_key_comms, &pred, false, &logup_srs, &agg_srs, &range_table
        ));
        let wrong_comms = vec![G1Affine::default()];
        assert!(
            !verify_batch_sort_merge(
                "BSM", &bsm_ok, &wrong_comms, &pred, false, &logup_srs, &agg_srs, &range_table
            ),
            "Attack 14a (unbound BatchSortMergeProof input commitment) must be rejected"
        );
        let (mut gmax_ok, _, _, _) =
            prove_group_max_fallback("GMAX", &lineitem[..32], &logup_srs, &range_table);
        assert!(verify_group_max_fallback(
            "GMAX", &gmax_ok, &gmax_ok.val_comms, &logup_srs, &range_table
        ));
        gmax_ok.proved_max = Some(gmax_ok.proved_max.unwrap() - 1);
        assert!(
            !verify_group_max_fallback(
                "GMAX", &gmax_ok, &gmax_ok.val_comms, &logup_srs, &range_table
            ),
            "Attack 14b (forged GroupMaxFallback MAX value) must be rejected"
        );
    }

    // Attack 15: PMV row-swap attack (same slot count, tampered row) + repeated key update/delete/reinsert!
    {
        let mut pmv_d = build_pmv("PMV_ATK15", "lo", &[q_in.clone()], &lineitem, &logup_srs, &range_table);
        let mut tampered_slots = pmv_d.slots.clone();
        if let Some(pos) = tampered_slots.iter().position(|s| s.live && q_in.pred.matches(&s.row)) {
            tampered_slots[pos].row.attr_date = 19981231; // move row outside q_in while keeping len() identical!
        }
        let (mut pf_forged, _, _, _) = {
            let mut fake_pmv = pmv_d.clone();
            fake_pmv.slots = tampered_slots.clone();
            fake_pmv.view_comms = veridelta::pmv::compute_pmv_comms(&tampered_slots, &logup_srs);
            prove_query_from_pmv(&q_in, &fake_pmv, &logup_srs, &range_table).expect("self-consistent on fake")
        };
        pf_forged.pmv_comms = pmv_d.view_comms.clone();
        assert!(
            !verify_pmv_reuse(
                &pf_forged,
                &tampered_slots,
                &pmv_d.view_comms, // real authenticated commitment!
                &q_in.pred,
                &pmv_d.envelope,
                q_in.rollup_divisor,
                &logup_srs,
                &range_table
            ),
            "Attack 15a (PMV row-swap omission preserving row count) must be rejected by view-root check"
        );

        // Legitimate same-key insert -> update -> delete -> reinsert cycle (with negative aux/val safety!).
        let k_new = 777_778u64;
        let r1 = TupleRow { key: k_new, fk: 2, group_id: 1, val: 5000, attr_date: 19940501, attr_cat: 0, aux: 1 };
        let r2 = TupleRow { key: k_new, fk: 2, group_id: 1, val: 7000, attr_date: 19940501, attr_cat: 0, aux: 1 };
        let cyc = vec![
            ZDelta { row: r1.clone(), mult: 1 },
            ZDelta { row: r1, mult: -1 },
            ZDelta { row: r2.clone(), mult: 1 },
            ZDelta { row: r2, mult: -1 },
        ];
        let _ = update_pmv_incremental(&mut pmv_d, &cyc, &logup_srs, &range_table);
        let (pf_after, _, _, _) =
            prove_query_from_pmv(&q_in, &pmv_d, &logup_srs, &range_table).expect("post-cycle verify");
        assert!(verify_pmv_reuse(
            &pf_after, &pmv_d.slots, &pmv_d.view_comms, &q_in.pred, &pmv_d.envelope,
            q_in.rollup_divisor, &logup_srs, &range_table
        ));
    }

    // Attack 16: Forged stateless table state transition `C_S^{(t)} -> C_S^{(t+1)}`!
    {
        let mut ord_t = DynamicTable::build("ord_tr".into(), orders.clone(), 64, &bucket_srs, &root_srs);
        let r_old = ord_t.root_comm;
        let o_deltas = generate_mixed_deltas(&orders, 32, 10, 991);
        let (_, _, tr_pf) = ord_t.apply_deltas_verifiable(&o_deltas, &bucket_srs, &root_srs);
        assert!(DynamicTable::verify_transition(
            r_old, ord_t.root_comm, &o_deltas, &tr_pf, 64, &bucket_srs, &root_srs
        ));
        let mut fake_deltas = o_deltas.clone();
        fake_deltas[0].row.val += 999; // tampered payload vs. committed transition
        assert!(
            !DynamicTable::verify_transition(
                r_old, ord_t.root_comm, &fake_deltas, &tr_pf, 64, &bucket_srs, &root_srs
            ),
            "Attack 16 (forged stateless table transition) must be rejected"
        );
    }

    // Attack 17: Omitted referencing child row in 1:N ReverseFkTable fan-out proof!
    {
        let rev_li = ReverseFkTable::build("rev_li".into(), &lineitem, 64, &bucket_srs, &root_srs);
        let rev_rc = rev_li.inner.root_poly_coeffs(&root_srs);
        // Pick an order key that has >= 1 referencing lineitem row.
        let target_fk = lineitem.iter().find(|r| r.fk > 0 && r.fk % 2 == 0).unwrap().fk;
        let fo = rev_li.prove_fanout(target_fk, &rev_rc, &bucket_srs, &root_srs);
        let verified = ReverseFkTable::verify_fanout(rev_li.inner.root_comm, target_fk, &fo, &bucket_srs, &root_srs)
            .expect("honest reverse-FK fanout must verify");
        let expected_cnt = lineitem.iter().filter(|r| r.fk == target_fk).count();
        assert_eq!(verified.len(), expected_cnt);
        let mut fo_omit = fo.clone();
        fo_omit.chain.pop();
        fo_omit.matched_rev_rows.pop();
        assert!(
            ReverseFkTable::verify_fanout(rev_li.inner.root_comm, target_fk, &fo_omit, &bucket_srs, &root_srs)
                .is_none(),
            "Attack 17 (omitted reverse-FK child row) must be rejected"
        );
    }
}

#[test]
fn bilateral_multiepoch_exact_sql_equivalence() {
    let bucket_srs = KzgSrs::setup(64, 11);
    let root_srs = KzgSrs::setup(128, 22);
    let logup_srs = KzgSrs::setup(4096, 33);
    let agg_srs = KzgSrs::setup(128, 44);
    let delta_srs = KzgSrs::setup(128, 55);
    let range_table = FixedRangeTable::new(&logup_srs);

    let (mut li, mut ord, mut cust) = generate_tpch_3tables(400, 100, 25, 4242);
    let mut ord_tbl = DynamicTable::build("ord".into(), ord.clone(), 64, &bucket_srs, &root_srs);
    let mut cust_tbl = DynamicTable::build("cust".into(), cust.clone(), 64, &bucket_srs, &root_srs);
    let mut rev_li = ReverseFkTable::build("rev_li".into(), &li, 64, &bucket_srs, &root_srs);
    let mut rev_ord = ReverseFkTable::build("rev_ord".into(), &ord, 64, &bucket_srs, &root_srs);

    let pred = RangePredicate {
        date_lo: 19920101,
        date_hi: 19981231,
        val_lo: 0,
        val_hi: 1_000_000,
        cat_filter: None,
    };
    let o_map: BTreeMap<u64, &TupleRow> = ord.iter().map(|r| (r.key, r)).collect();
    let c_map: BTreeMap<u64, &TupleRow> = cust.iter().map(|r| (r.key, r)).collect();
    let mut cur_state = sql_ground_truth_agg(&li, Some(&o_map), Some(&c_map), &pred, None);
    let init_agg_triples: Vec<veridelta::types::AggTriple> = cur_state
        .iter()
        .map(|(&gid, &(count, sum))| veridelta::types::AggTriple { gid, count, sum })
        .collect();
    let mut agg_chain = fold_agg_triples(&init_agg_triples, &agg_srs);

    // Deterministic bilateral collision epoch: simultaneously update an existing order AND insert a new lineitem referencing it!
    let target_ord = ord[0].clone();
    let mut new_ord = target_ord.clone();
    new_ord.fk = cust[1].key; // switch customer!
    let delta_ord = vec![
        ZDelta { row: target_ord.clone(), mult: -1 },
        ZDelta { row: new_ord, mult: 1 },
    ];
    let delta_li = vec![ZDelta {
        row: TupleRow {
            key: 9998,
            fk: target_ord.key, // collides with delta_ord!
            group_id: 1,
            val: 12345,
            attr_date: 19950615,
            attr_cat: 1,
            aux: 3,
        },
        mult: 1,
    }];
    let target_cust = cust[2].clone();
    let mut new_cust = target_cust.clone();
    new_cust.group_id = 17;
    let delta_cust = vec![
        ZDelta { row: target_cust, mult: -1 },
        ZDelta { row: new_cust, mult: 1 },
    ];

    let bm = run_verified_bilateral_epoch(
        "EP_TEST",
        2,
        &pred,
        &delta_li,
        &delta_ord,
        &delta_cust,
        &mut ord_tbl,
        &mut cust_tbl,
        &mut rev_li,
        &mut rev_ord,
        96,
        &bucket_srs,
        &root_srs,
        &agg_srs,
        &logup_srs,
        &delta_srs,
        &range_table,
    );
    assert!(bm.verified_ok);
    merge_agg_maps(&mut cur_state, &bm.delta_agg_map);

    li = apply_deltas_to_vec(&li, &delta_li);
    ord = apply_deltas_to_vec(&ord, &delta_ord);
    cust = apply_deltas_to_vec(&cust, &delta_cust);
    let o2: BTreeMap<u64, &TupleRow> = ord.iter().map(|r| (r.key, r)).collect();
    let c2: BTreeMap<u64, &TupleRow> = cust.iter().map(|r| (r.key, r)).collect();
    let gt_after = sql_ground_truth_agg(&li, Some(&o2), Some(&c2), &pred, None);
    assert_eq!(cur_state, gt_after, "Bilateral delta must match exact post-update SQL truth!");
    let bm2 = run_verified_bilateral_epoch_chained(
        "EP_CHAIN",
        2,
        &pred,
        &[],
        &[],
        &[],
        agg_chain,
        &mut ord_tbl,
        &mut cust_tbl,
        &mut rev_li,
        &mut rev_ord,
        96,
        &bucket_srs,
        &root_srs,
        &agg_srs,
        &logup_srs,
        &delta_srs,
        &range_table,
    );
    assert!(bm2.verified_ok && bm2.new_agg_comm == agg_chain);
    agg_chain = bm2.new_agg_comm;
    let _ = agg_chain;
}

#[test]
fn chunked_table_state_homomorphic_matches_rebuild_and_independent_smj() {
    let logup_srs = KzgSrs::setup(4096, 33);
    let (li, ord, cust) = generate_tpch_3tables(4_200, 1_050, 210, 12345);
    let mut st = ChunkedTableState::build(&li, &logup_srs);
    assert!(st.verify_matches_fresh_rebuild(&logup_srs));
    let deltas = generate_mixed_deltas(&li, 1_050, 300, 54321);
    let (_, dirty) = st.apply_deltas_homomorphic(&deltas, &logup_srs);
    assert!(dirty > 0);
    assert!(
        st.verify_matches_fresh_rebuild(&logup_srs),
        "Homomorphic ChunkedTableState update (incl. chunk extension) must equal fresh rebuild"
    );
    let li_after = apply_deltas_to_vec(&li, &deltas);
    let om: BTreeMap<u64, &TupleRow> = ord.iter().map(|r| (r.key, r)).collect();
    let cm: BTreeMap<u64, &TupleRow> = cust.iter().map(|r| (r.key, r)).collect();
    let pred = RangePredicate {
        date_lo: 19940101,
        date_hi: 19961231,
        val_lo: 500,
        val_hi: 90_000,
        cat_filter: None,
    };
    let live = st.live_rows();
    for (o_opt, om_opt, c_opt, cm_opt, div) in [
        (None, None, None, None, None),
        (Some(ord.as_slice()), Some(&om), None, None, None),
        (Some(ord.as_slice()), Some(&om), Some(cust.as_slice()), Some(&cm), Some(30u64)),
    ] {
        let m_smj = sort_merge_relational_agg(&live, o_opt, c_opt, &pred, div);
        let m_gt = sql_ground_truth_agg(&li_after, om_opt, cm_opt, &pred, div);
        assert_eq!(m_smj, m_gt, "Independent two-pointer SMJ must equal BTreeMap SQL ground truth");
    }
}

#[test]
fn windowed_direct_incr_matches_pmv_and_post_sql_all_16_bi_queries() {
    let bucket_srs = KzgSrs::setup(64, 11);
    let root_srs = KzgSrs::setup(256, 22);
    let logup_srs = KzgSrs::setup(4096, 33);
    let agg_srs = KzgSrs::setup(1024, 44);
    let delta_srs = KzgSrs::setup(1024, 55);
    let range_table = FixedRangeTable::new(&logup_srs);

    let (li, ord, cust) = generate_tpch_3tables(1_024, 256, 64, 88888);
    let ord_tbl = DynamicTable::build("ord_bi".into(), ord.clone(), 64, &bucket_srs, &root_srs);
    let cust_tbl = DynamicTable::build("cust_bi".into(), cust.clone(), 64, &bucket_srs, &root_srs);
    let ord_rc = ord_tbl.root_poly_coeffs(&root_srs);
    let cust_rc = cust_tbl.root_poly_coeffs(&root_srs);
    let om: BTreeMap<u64, &TupleRow> = ord.iter().map(|r| (r.key, r)).collect();
    let cm: BTreeMap<u64, &TupleRow> = cust.iter().map(|r| (r.key, r)).collect();
    let queries = bi_dashboard_16_queries();

    let core_a: Vec<_> = queries.iter().filter(|q| q.join_core == "lineitem_orders").cloned().collect();
    let core_b: Vec<_> = queries.iter().filter(|q| q.join_core == "lineitem_orders_customer").cloned().collect();

    for r in 0..5u64 {
        let mut deltas = generate_mixed_deltas(&li, 256, 64, 44440 + r);
        if let Some(in_row) = li.iter().find(|x| x.attr_date >= 19940101 && x.attr_date <= 19940331 && x.val >= 500 && x.val <= 90_000) {
            let mut out_row = in_row.clone();
            out_row.attr_date = 19981111;
            deltas.push(ZDelta { row: in_row.clone(), mult: -1 });
            deltas.push(ZDelta { row: out_row, mult: 1 });
        }
        let li_after = apply_deltas_to_vec(&li, &deltas);

        let mut pmv_a = build_pmv_joined("PA", "lineitem_orders", &core_a, &li, Some(&ord_tbl), Some(&ord_rc), None, None, &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table);
        let _ = update_pmv_incremental_joined(&mut pmv_a, &deltas, Some(&ord_tbl), Some(&ord_rc), None, None, &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table);
        let mut pmv_b = build_pmv_joined("PB", "lineitem_orders_customer", &core_b, &li, Some(&ord_tbl), Some(&ord_rc), Some(&cust_tbl), Some(&cust_rc), &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table);
        let _ = update_pmv_incremental_joined(&mut pmv_b, &deltas, Some(&ord_tbl), Some(&ord_rc), Some(&cust_tbl), Some(&cust_rc), &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table);

        for q in &queries {
            let is_2j = q.join_core == "lineitem_orders_customer";
            let c_opt = if is_2j { Some(&cm) } else { None };
            let pre_gt = sql_ground_truth_agg(&li, Some(&om), c_opt, &q.pred, Some(q.rollup_divisor));
            let post_gt = sql_ground_truth_agg(&li_after, Some(&om), c_opt, &q.pred, Some(q.rollup_divisor));

            let pmv_ref = if is_2j { &pmv_b } else { &pmv_a };
            let (pmv_pf, _, _, _) = prove_query_from_pmv(q, pmv_ref, &logup_srs, &range_table).unwrap();
            assert_eq!(pmv_pf.rollup_map(), post_gt, "PMV mismatch on {} r={}", q.id, r);

            let (dir_pf, dir_tm, _) = prove_incremental_query_rollup(
                &q.id, &deltas, Some(&ord_tbl), Some(&ord_rc),
                if is_2j { Some(&cust_tbl) } else { None },
                if is_2j { Some(&cust_rc) } else { None },
                &q.pred, Some(q.rollup_divisor), G1Affine::default(), true,
                &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
            );
            assert!(dir_tm.verified_ok);
            let mut dir_after = pre_gt.clone();
            merge_agg_maps(&mut dir_after, &dir_pf.agg_delta_map());
            assert_eq!(
                dir_after, post_gt,
                "Windowed Direct-Incr mismatch on {} r={} (windowed rollup mismatch)",
                q.id, r
            );
            assert_eq!(dir_after, pmv_pf.rollup_map());
        }
    }
}

#[test]
fn r5_wire_roundtrip_client_checkpoint_and_revfk_bounds() {
    let bucket_srs = KzgSrs::setup(64, 11);
    let root_srs = KzgSrs::setup(256, 22);
    let logup_srs = KzgSrs::setup(4096, 33);
    let agg_srs = KzgSrs::setup(1024, 44);
    let delta_srs = KzgSrs::setup(1024, 55);
    let range_table = FixedRangeTable::new(&logup_srs);

    let (li, ord, cust) = generate_tpch_3tables(512, 128, 32, 77777);
    let ord_tbl = DynamicTable::build("ord_r5".into(), ord.clone(), 64, &bucket_srs, &root_srs);
    let cust_tbl = DynamicTable::build("cust_r5".into(), cust.clone(), 64, &bucket_srs, &root_srs);
    let ord_rc = ord_tbl.root_poly_coeffs(&root_srs);
    let cust_rc = cust_tbl.root_poly_coeffs(&root_srs);
    let ord_m = MerkleGapTable::build("om_r5".into(), ord.clone());
    let cust_m = MerkleGapTable::build("cm_r5".into(), cust.clone());
    let deltas = generate_mixed_deltas(&li, 128, 32, 55555);
    let pred = RangePredicate {
        date_lo: 19920101,
        date_hi: 19981231,
        val_lo: 0,
        val_hi: 1_000_000,
        cat_filter: None,
    };

    // 1. MerkleFactState homomorphic dirty-chunk update matches fresh rebuild.
    let mut mf = MerkleFactState::build(&li, 128);
    let (_, dirty) = mf.apply_deltas(&deltas);
    assert!(dirty > 0 && mf.verify_matches_fresh_rebuild());

    // 2. VeriDelta & VeriDelta-Light wire round-trip (valid accepted, tampered rejected).
    for use_lu in [true, false] {
        let (pf, tm, _) = prove_incremental_query_ex(
            "R5_VD", &deltas, Some(&ord_tbl), Some(&ord_rc), Some(&cust_tbl), Some(&cust_rc),
            &pred, G1Affine::default(), use_lu,
            &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table,
        );
        assert!(tm.verified_ok && tm.wire_roundtrip_verified);
        let mut wire = Vec::new();
        pf.serialize_compressed(&mut wire).unwrap();
        assert!(verify_veridelta_from_wire_bytes(
            &wire, 2, ord_tbl.root_comm, cust_tbl.root_comm, pf.comm_deltas, G1Affine::default(),
            &pred, None, &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
        ).is_some());
        let mid = wire.len() / 2;
        wire[mid] ^= 0xFF;
        assert!(verify_veridelta_from_wire_bytes(
            &wire, 2, ord_tbl.root_comm, cust_tbl.root_comm, pf.comm_deltas, G1Affine::default(),
            &pred, None, &bucket_srs, &root_srs, &agg_srs, &logup_srs, &delta_srs, &range_table
        ).is_none());
    }

    // 3. Merkle-Gap-IVM wire round-trip & tamper rejection.
    let mk = run_merkle_gap_query(&deltas, Some(&ord_m), Some(&cust_m), &pred, None, 0.0);
    assert!(mk.verified_ok && mk.wire_roundtrip_verified && mk.total_wire_bytes >= mk.proof_only_bytes);
    let mut dummy_wire = Vec::new();
    let bad_bundle = MerkleGapProofBundle {
        query_id: "bad".into(), num_joins: 2, rollup_divisor: None,
        ord_root: ord_m.root(), cust_root: cust_m.root(),
        deltas: deltas.clone(), hop1_pfs: vec![], hop2_pfs: vec![], agg_delta_triples: vec![],
    };
    bad_bundle.serialize_compressed(&mut dummy_wire).unwrap();
    assert!(verify_merkle_from_wire_bytes(&dummy_wire, ord_m.root(), cust_m.root(), &pred, None).is_none());

    // 4. ClientAuditorCheckpoint drop + byte-deserialization round-trip.
    let ckpt = ClientAuditorCheckpoint {
        fact_chunk_comms: vec![ord_tbl.root_comm],
        ord_root: ord_tbl.root_comm,
        cust_root: cust_tbl.root_comm,
        rev_li_root: ord_tbl.root_comm,
        rev_ord_root: cust_tbl.root_comm,
        cur_agg_comm: G1Affine::default(),
    };
    let expected_hex = ckpt.compute_state_digest_hex();
    let mut buf = Vec::new();
    ckpt.serialize_compressed(&mut buf).unwrap();
    drop(ckpt);
    let restored = ClientAuditorCheckpoint::deserialize_compressed(&buf[..]).unwrap();
    assert_eq!(restored.compute_state_digest_hex(), expected_hex);

    // 5. ReverseFkTable rejects out-of-range (>= 2^24) key/fk instead of silently dropping.
    let bad_row = TupleRow {
        key: 1u64 << 24,
        fk: 1,
        group_id: 1,
        val: 10,
        attr_date: 19940101,
        attr_cat: 1,
        aux: 0,
    };
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ReverseFkTable::build("bad_rfk".into(), &[bad_row], 64, &bucket_srs, &root_srs)
    }));
    assert!(panicked.is_err(), "ReverseFkTable must reject key >= 2^24!");
}
