use ark_bn254::{Fr, G1Affine, G1Projective};
use ark_ec::CurveGroup;
use ark_ff::Zero;
use ark_poly::EvaluationDomain;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::commit::{
    commit_delta_batch, hash_g1_to_fr, slot_eval_fr, BucketEntryProof, DynamicTable, KzgSrs,
    ReverseFkTable,
};
use crate::lookup::{
    encode_strict_gap_limbs, prove_logup_fixed, prove_sorted_permutation, push_filter_limbs,
    verify_logup, verify_sorted_permutation, FixedRangeTable, LogUpProof, MonotonicSortProof,
    ROWS_PER_FILTER_CHUNK,
};
use crate::types::{
    i64_to_fr, yyyymmdd_to_day_offset, AggTriple, FsTranscript, RangePredicate, TupleRow, ZDelta,
    KEY_NEG_INF, KEY_POS_INF,
};
use blake3::Hasher;

/// Compact cryptographic anchor state held by a stateless client auditor across epochs.
/// Contains ONLY public commitments (zero base rows, zero server-supplied digest strings).
/// Optional grouped answer maps for displaying cumulative query results are serialized separately.
#[derive(Clone, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct ClientAuditorCheckpoint {
    pub fact_chunk_comms: Vec<G1Affine>,
    pub ord_root: G1Affine,
    pub cust_root: G1Affine,
    pub rev_li_root: G1Affine,
    pub rev_ord_root: G1Affine,
    pub cur_agg_comm: G1Affine,
}

impl ClientAuditorCheckpoint {
    pub fn compute_state_digest_hex(&self) -> String {
        let mut h = Hasher::new();
        h.update(b"veridelta::client_ckpt::v2");
        h.update(&(self.fact_chunk_comms.len() as u64).to_le_bytes());
        let mut buf = Vec::with_capacity(64);
        for c in &self.fact_chunk_comms {
            buf.clear();
            c.serialize_compressed(&mut buf).unwrap();
            h.update(&buf);
        }
        for c in [
            self.ord_root,
            self.cust_root,
            self.rev_li_root,
            self.rev_ord_root,
            self.cur_agg_comm,
        ] {
            buf.clear();
            c.serialize_compressed(&mut buf).unwrap();
            h.update(&buf);
        }
        h.finalize().to_hex().to_string()
    }
}

/// Fold `(group_id, delta_count, delta_sum)` triples into a Lagrange KZG aggregate commitment.
/// Each group occupies two deterministic slots: `(2 * gid) % dom` (`COUNT`) and `(2 * gid + 1) % dom` (`SUM`).
pub fn fold_agg_triples(triples: &[AggTriple], agg_srs: &KzgSrs) -> G1Affine {
    let dom = agg_srs.domain.size();
    let mut slot_sums: BTreeMap<usize, Fr> = BTreeMap::new();
    for t in triples {
        let s_cnt = ((t.gid as usize) * 2) % dom;
        let s_sum = ((t.gid as usize) * 2 + 1) % dom;
        *slot_sums.entry(s_cnt).or_insert(Fr::zero()) += i64_to_fr(t.count);
        let ds_fr = if t.sum >= 0 {
            Fr::from(t.sum as u128)
        } else {
            -Fr::from((-t.sum) as u128)
        };
        *slot_sums.entry(s_sum).or_insert(Fr::zero()) += ds_fr;
    }
    let updates: Vec<(usize, Fr)> = slot_sums.into_iter().collect();
    agg_srs.update_lagrange_commitment(G1Affine::default(), &updates)
}

/// Complete verifiable incremental proof produced by `VeriDelta` for 0-, 1-, or 2-join
/// dynamic SQL delta steps with cryptographic binding between deltas, KZG openings,
/// optional composable LogUp range limbs, and homomorphic `(COUNT, SUM)` output commitments.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct VeriDeltaProof {
    pub query_id: String,
    pub num_joins: usize,
    pub enable_logup: bool,
    pub rollup_divisor: Option<u64>,
    pub base_root_hop1: G1Affine,
    pub base_root_hop2: G1Affine,
    pub comm_deltas: G1Affine,
    pub old_agg_comm: G1Affine,
    pub delta_agg_comm: G1Affine,
    pub new_agg_comm: G1Affine,
    pub deltas: Vec<ZDelta>,
    pub num_matched: usize,
    pub num_unmatched_gap: usize,
    pub hop1_entries: Vec<(bool, Option<TupleRow>, BucketEntryProof)>,
    pub hop2_entries: Vec<(bool, Option<TupleRow>, BucketEntryProof)>,
    pub range_logup: Option<LogUpProof>,
    /// Verified `(group_id, delta_count, delta_sum)` triples supporting `COUNT`, `SUM`, and `AVG`.
    pub agg_delta_triples: Vec<AggTriple>,
}

impl VeriDeltaProof {
    pub fn agg_delta_map(&self) -> BTreeMap<u64, (i64, i128)> {
        self.agg_delta_triples
            .iter()
            .map(|t| (t.gid, (t.count, t.sum)))
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct ProofTiming {
    pub commit_update_ms: f64,
    pub root_open_ms: f64,
    pub slot_open_ms: f64,
    pub bucket_open_ms: f64,
    pub unique_buckets: usize,
    pub range_logup_ms: f64,
    pub agg_fold_ms: f64,
    pub total_prove_ms: f64,
    pub verify_ms: f64,
    pub proof_bytes: usize,
    pub proof_only_bytes: usize,
    pub total_wire_bytes: usize,
    pub wire_roundtrip_verified: bool,
    pub touched_buckets: usize,
    pub surviving_deltas: usize,
    pub num_matched: usize,
    pub num_unmatched_gap: usize,
    pub verified_ok: bool,
}

fn limbs_to_comm(limbs: &[u16], logup_srs: &KzgSrs) -> G1Affine {
    let n = logup_srs.domain.size();
    let mut evals = vec![Fr::zero(); n];
    for (i, &l) in limbs.iter().enumerate() {
        evals[i] = Fr::from(l as u64);
    }
    logup_srs.commit_evals(&evals)
}

pub fn absorb_predicate(tr: &mut FsTranscript, pred: &RangePredicate) {
    tr.absorb_u64(b"pred_dlo", pred.date_lo);
    tr.absorb_u64(b"pred_dhi", pred.date_hi);
    tr.absorb_u64(b"pred_vlo", pred.val_lo as u64);
    tr.absorb_u64(b"pred_vhi", pred.val_hi as u64);
    match pred.cat_filter {
        Some(c) => {
            tr.absorb_u64(b"pred_has_cat", 1);
            tr.absorb_u64(b"pred_cat", c);
        }
        None => tr.absorb_u64(b"pred_has_cat", 0),
    }
}

/// Prove an incremental dynamic SQL step over 0, 1, or 2 equi-joins using precomputed
/// snapshot `root_coeffs`. When `enable_logup = true` (`VeriDelta`), emits a composable
/// 12-bit LogUp range proof bound to `C_T`; when `enable_logup = false` (`VeriDelta-Light`),
/// relies directly on plaintext-delta integer predicate & gap checking over KZG openings.
#[allow(clippy::too_many_arguments)]
pub fn prove_incremental_query_rollup(
    query_id: &str,
    delta_r: &[ZDelta],
    table_hop1: Option<&DynamicTable>,
    root_coeffs_hop1: Option<&[Fr]>,
    table_hop2: Option<&DynamicTable>,
    root_coeffs_hop2: Option<&[Fr]>,
    pred: &RangePredicate,
    rollup_divisor: Option<u64>,
    old_agg_comm: G1Affine,
    enable_logup: bool,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> (VeriDeltaProof, ProofTiming, G1Affine) {
    let t_total = Instant::now();
    let num_joins = match (table_hop1, table_hop2) {
        (None, None) => 0,
        (Some(_), None) => 1,
        (Some(_), Some(_)) => 2,
        (None, Some(_)) => panic!("table_hop2 requires table_hop1"),
    };
    let base_root_hop1 = table_hop1.map(|t| t.root_comm).unwrap_or_default();
    let base_root_hop2 = table_hop2.map(|t| t.root_comm).unwrap_or_default();
    let comm_deltas = commit_delta_batch(delta_r, delta_srs);

    let mut active_deltas = Vec::with_capacity(delta_r.len());
    let mut range_limbs: Vec<u16> = Vec::new();
    for d in delta_r {
        if pred.matches(&d.row) {
            active_deltas.push(d);
            if enable_logup {
                push_filter_limbs(
                    &mut range_limbs,
                    d.row.attr_date,
                    d.row.val,
                    pred.date_lo,
                    pred.date_hi,
                    pred.val_lo,
                    pred.val_hi,
                );
            }
        }
    }
    let surviving_deltas = active_deltas.len();

    let t_open = Instant::now();
    let mut hop1_entries: Vec<(bool, Option<TupleRow>, BucketEntryProof)> = Vec::new();
    let mut hop2_entries: Vec<(bool, Option<TupleRow>, BucketEntryProof)> = Vec::new();
    let mut num_matched = 0usize;
    let mut num_unmatched_gap = 0usize;
    let mut group_delta_map: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    let mut root_open_ms = 0.0;
    let mut slot_open_ms = 0.0;
    let mut unique_buckets = 0usize;

    let grp_key_fn = |d: &ZDelta, natural_gid: u64| -> u64 {
        match rollup_divisor {
            Some(div) => yyyymmdd_to_day_offset(d.row.attr_date) / div.max(1),
            None => natural_gid,
        }
    };

    if num_joins == 0 {
        for d in &active_deltas {
            num_matched += 1;
            let e = group_delta_map
                .entry(grp_key_fn(d, d.row.group_id))
                .or_insert((0, 0));
            e.0 += d.mult;
            e.1 += (d.row.val as i128) * (d.mult as i128);
        }
    } else {
        let t1 = table_hop1.unwrap();
        let rc1 = root_coeffs_hop1.unwrap();
        let q1_keys: Vec<u64> = active_deltas.iter().map(|d| d.row.fk).collect();
        let (open1, u1, r1_ms, s1_ms) =
            t1.batch_prove_keys_or_gaps_timed(&q1_keys, rc1, bucket_srs, root_srs);
        unique_buckets += u1;
        root_open_ms += r1_ms;
        slot_open_ms += s1_ms;

        let mut hop2_sources: Vec<(usize, TupleRow)> = Vec::new();
        hop1_entries.reserve(open1.len());

        for (idx, (is_mem1, bp1)) in open1.into_iter().enumerate() {
            let d = active_deltas[idx];
            if is_mem1 {
                let ord_row = t1.rows.get(&d.row.fk).expect("member row must exist").clone();
                debug_assert_eq!(ord_row.digest_fr(), bp1.payload_fr);
                if num_joins == 1 {
                    num_matched += 1;
                    let e = group_delta_map
                        .entry(grp_key_fn(d, ord_row.group_id))
                        .or_insert((0, 0));
                    e.0 += d.mult;
                    e.1 += (d.row.val as i128) * (d.mult as i128);
                } else {
                    hop2_sources.push((idx, ord_row.clone()));
                }
                hop1_entries.push((true, Some(ord_row), bp1));
            } else {
                num_unmatched_gap += 1;
                if enable_logup {
                    let limbs = encode_strict_gap_limbs(bp1.k_cur, d.row.fk, bp1.k_next)
                        .expect("Hop-1 non-member key must lie strictly inside predecessor gap");
                    range_limbs.extend_from_slice(&limbs);
                }
                hop1_entries.push((false, None, bp1));
            }
        }

        if num_joins == 2 && !hop2_sources.is_empty() {
            let t2 = table_hop2.unwrap();
            let rc2 = root_coeffs_hop2.unwrap();
            let q2_keys: Vec<u64> = hop2_sources.iter().map(|(_, ord)| ord.fk).collect();
            let (open2, u2, r2_ms, s2_ms) =
                t2.batch_prove_keys_or_gaps_timed(&q2_keys, rc2, bucket_srs, root_srs);
            unique_buckets += u2;
            root_open_ms += r2_ms;
            slot_open_ms += s2_ms;
            hop2_entries.reserve(open2.len());

            for ((src_idx, ord_row), (is_mem2, bp2)) in
                hop2_sources.into_iter().zip(open2.into_iter())
            {
                let d = active_deltas[src_idx];
                if is_mem2 {
                    let cust_row = t2.rows.get(&ord_row.fk).expect("member row must exist").clone();
                    debug_assert_eq!(cust_row.digest_fr(), bp2.payload_fr);
                    num_matched += 1;
                    let e = group_delta_map
                        .entry(grp_key_fn(d, cust_row.group_id))
                        .or_insert((0, 0));
                    e.0 += d.mult;
                    e.1 += (d.row.val as i128) * (d.mult as i128);
                    hop2_entries.push((true, Some(cust_row), bp2));
                } else {
                    num_unmatched_gap += 1;
                    if enable_logup {
                        let limbs = encode_strict_gap_limbs(bp2.k_cur, ord_row.fk, bp2.k_next)
                            .expect("Hop-2 non-member key must lie strictly inside predecessor gap");
                        range_limbs.extend_from_slice(&limbs);
                    }
                    hop2_entries.push((false, None, bp2));
                }
            }
        }
    }
    let bucket_open_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    let t_logup = Instant::now();
    let range_logup = if enable_logup {
        if range_limbs.is_empty() {
            range_limbs.push(0);
        }
        assert!(
            range_limbs.len() <= logup_srs.domain.size(),
            "range limbs ({}) exceed logup domain ({}); reduce batch_cap",
            range_limbs.len(),
            logup_srs.domain.size()
        );
        let mut tr = FsTranscript::new(query_id.as_bytes());
        tr.absorb_u64(b"num_joins", num_joins as u64);
        tr.absorb_g1(b"base_root_hop1", &base_root_hop1);
        tr.absorb_g1(b"base_root_hop2", &base_root_hop2);
        tr.absorb_g1(b"comm_deltas", &comm_deltas);
        tr.absorb_g1(b"old_agg_comm", &old_agg_comm);
        absorb_predicate(&mut tr, pred);
        if let Some(div) = rollup_divisor {
            tr.absorb_u64(b"rollup_div", div);
        }
        Some(prove_logup_fixed(&range_limbs, range_table, logup_srs, &mut tr))
    } else {
        None
    };
    let range_logup_ms = t_logup.elapsed().as_secs_f64() * 1000.0;

    let t_agg = Instant::now();
    let agg_delta_triples: Vec<AggTriple> = group_delta_map
        .into_iter()
        .map(|(gid, (count, sum))| AggTriple { gid, count, sum })
        .collect();
    let delta_agg_comm = fold_agg_triples(&agg_delta_triples, agg_srs);
    let new_agg_comm =
        (G1Projective::from(old_agg_comm) + G1Projective::from(delta_agg_comm)).into_affine();
    let agg_fold_ms = t_agg.elapsed().as_secs_f64() * 1000.0;
    let total_prove_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let proof = VeriDeltaProof {
        query_id: query_id.to_string(),
        num_joins,
        enable_logup,
        rollup_divisor,
        base_root_hop1,
        base_root_hop2,
        comm_deltas,
        old_agg_comm,
        delta_agg_comm,
        new_agg_comm,
        deltas: delta_r.to_vec(),
        num_matched,
        num_unmatched_gap,
        hop1_entries,
        hop2_entries,
        range_logup,
        agg_delta_triples,
    };
    let mut wire_buf = Vec::new();
    proof.serialize_compressed(&mut wire_buf).unwrap();
    let total_wire_bytes = wire_buf.len();
    let mut delta_buf = Vec::new();
    proof.deltas.serialize_compressed(&mut delta_buf).unwrap();
    let proof_only_bytes = total_wire_bytes.saturating_sub(delta_buf.len());
    let proof_bytes = total_wire_bytes;

    let t_ver = Instant::now();
    let decoded = VeriDeltaProof::deserialize_compressed(&wire_buf[..]).ok();
    let ok = match decoded {
        Some(ref dec_pf) => verify_incremental_query_rollup(
            dec_pf,
            num_joins,
            base_root_hop1,
            base_root_hop2,
            comm_deltas,
            old_agg_comm,
            pred,
            rollup_divisor,
            bucket_srs,
            root_srs,
            agg_srs,
            logup_srs,
            delta_srs,
            range_table,
        ),
        None => false,
    };
    let verify_ms = t_ver.elapsed().as_secs_f64() * 1000.0;

    let timing = ProofTiming {
        commit_update_ms: 0.0,
        root_open_ms,
        slot_open_ms,
        bucket_open_ms,
        unique_buckets,
        range_logup_ms,
        agg_fold_ms,
        total_prove_ms,
        verify_ms,
        proof_bytes,
        proof_only_bytes,
        total_wire_bytes,
        wire_roundtrip_verified: ok,
        touched_buckets: 0,
        surviving_deltas,
        num_matched,
        num_unmatched_gap,
        verified_ok: ok,
    };
    (proof, timing, new_agg_comm)
}

#[allow(clippy::too_many_arguments)]
pub fn prove_incremental_query_ex(
    query_id: &str,
    delta_r: &[ZDelta],
    table_hop1: Option<&DynamicTable>,
    root_coeffs_hop1: Option<&[Fr]>,
    table_hop2: Option<&DynamicTable>,
    root_coeffs_hop2: Option<&[Fr]>,
    pred: &RangePredicate,
    old_agg_comm: G1Affine,
    enable_logup: bool,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> (VeriDeltaProof, ProofTiming, G1Affine) {
    prove_incremental_query_rollup(
        query_id,
        delta_r,
        table_hop1,
        root_coeffs_hop1,
        table_hop2,
        root_coeffs_hop2,
        pred,
        None,
        old_agg_comm,
        enable_logup,
        bucket_srs,
        root_srs,
        agg_srs,
        logup_srs,
        delta_srs,
        range_table,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prove_incremental_query(
    query_id: &str,
    delta_r: &[ZDelta],
    table_hop1: Option<&DynamicTable>,
    root_coeffs_hop1: Option<&[Fr]>,
    table_hop2: Option<&DynamicTable>,
    root_coeffs_hop2: Option<&[Fr]>,
    pred: &RangePredicate,
    old_agg_comm: G1Affine,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> (VeriDeltaProof, ProofTiming, G1Affine) {
    prove_incremental_query_ex(
        query_id,
        delta_r,
        table_hop1,
        root_coeffs_hop1,
        table_hop2,
        root_coeffs_hop2,
        pred,
        old_agg_comm,
        true,
        bucket_srs,
        root_srs,
        agg_srs,
        logup_srs,
        delta_srs,
        range_table,
    )
}

/// Verifier enforcing delta commitment binding, 4-pairing batched KZG openings,
/// strict gap ordering, optional composable LogUp binding, and `(COUNT, SUM)` folding.
#[allow(clippy::too_many_arguments)]
pub fn verify_incremental_query_rollup(
    proof: &VeriDeltaProof,
    expected_num_joins: usize,
    expected_root_hop1: G1Affine,
    expected_root_hop2: G1Affine,
    expected_delta_comm: G1Affine,
    expected_old_agg: G1Affine,
    pred: &RangePredicate,
    expected_rollup_divisor: Option<u64>,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> bool {
    if proof.num_joins != expected_num_joins
        || proof.rollup_divisor != expected_rollup_divisor
        || proof.base_root_hop1 != expected_root_hop1
        || proof.base_root_hop2 != expected_root_hop2
        || proof.comm_deltas != expected_delta_comm
        || proof.old_agg_comm != expected_old_agg
    {
        return false;
    }
    if commit_delta_batch(&proof.deltas, delta_srs) != expected_delta_comm {
        return false;
    }

    let grp_key_fn = |d: &ZDelta, natural_gid: u64| -> u64 {
        match expected_rollup_divisor {
            Some(div) => yyyymmdd_to_day_offset(d.row.attr_date) / div.max(1),
            None => natural_gid,
        }
    };

    let mut filter_limbs: Vec<u16> = Vec::new();
    let mut hop1_gap_limbs: Vec<u16> = Vec::new();
    let mut hop2_gap_limbs: Vec<u16> = Vec::new();
    let mut expected_agg_map: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    let mut hop1_idx = 0usize;
    let mut hop2_idx = 0usize;
    let mut matched = 0usize;
    let mut unmatched = 0usize;

    let mut seen_roots: BTreeSet<([u8; 32], usize, [u8; 32])> = BTreeSet::new();
    let mut root_items: Vec<(G1Affine, Fr, Fr, G1Affine)> = Vec::new();
    let mut slot_items: Vec<(G1Affine, Fr, Fr, G1Affine)> = Vec::new();

    let mut queue_bp = |root_c: G1Affine, bp: &BucketEntryProof| -> bool {
        if bp.bucket_id >= root_srs.domain.size() || bp.slot_in_bucket >= bucket_srs.domain.size() {
            return false;
        }
        let mut r_key = [0u8; 32];
        root_c.serialize_compressed(&mut r_key[..]).unwrap();
        let mut c_key = [0u8; 32];
        bp.bucket_comm.serialize_compressed(&mut c_key[..]).unwrap();
        if seen_roots.insert((r_key, bp.bucket_id, c_key)) {
            let z_root = root_srs.domain.element(bp.bucket_id);
            let b_digest = hash_g1_to_fr(&bp.bucket_comm);
            root_items.push((root_c, z_root, b_digest, bp.root_opening));
        }
        let z_slot = bucket_srs.domain.element(bp.slot_in_bucket);
        let entry_val = slot_eval_fr(bp.k_cur, bp.k_next, bp.payload_fr);
        slot_items.push((bp.bucket_comm, z_slot, entry_val, bp.slot_opening));
        true
    };

    for d in &proof.deltas {
        if !pred.matches(&d.row) {
            continue;
        }
        if proof.enable_logup {
            push_filter_limbs(
                &mut filter_limbs,
                d.row.attr_date,
                d.row.val,
                pred.date_lo,
                pred.date_hi,
                pred.val_lo,
                pred.val_hi,
            );
        }
        if expected_num_joins == 0 {
            matched += 1;
            let e = expected_agg_map
                .entry(grp_key_fn(d, d.row.group_id))
                .or_insert((0, 0));
            e.0 += d.mult;
            e.1 += (d.row.val as i128) * (d.mult as i128);
            continue;
        }

        let (is_mem1, ref opt_ord, ref bp1) = match proof.hop1_entries.get(hop1_idx) {
            Some(e) => e,
            None => return false,
        };
        hop1_idx += 1;
        if !queue_bp(expected_root_hop1, bp1) {
            return false;
        }
        if *is_mem1 {
            if bp1.k_cur != d.row.fk {
                return false;
            }
            let ord_row = match opt_ord {
                Some(r) => r,
                None => return false,
            };
            if ord_row.key != bp1.k_cur || ord_row.digest_fr() != bp1.payload_fr {
                return false;
            }
            if expected_num_joins == 1 {
                matched += 1;
                let e = expected_agg_map
                    .entry(grp_key_fn(d, ord_row.group_id))
                    .or_insert((0, 0));
                e.0 += d.mult;
                e.1 += (d.row.val as i128) * (d.mult as i128);
            } else {
                let (is_mem2, ref opt_cust, ref bp2) = match proof.hop2_entries.get(hop2_idx) {
                    Some(e) => e,
                    None => return false,
                };
                hop2_idx += 1;
                if !queue_bp(expected_root_hop2, bp2) {
                    return false;
                }
                if *is_mem2 {
                    if bp2.k_cur != ord_row.fk {
                        return false;
                    }
                    let cust_row = match opt_cust {
                        Some(r) => r,
                        None => return false,
                    };
                    if cust_row.key != bp2.k_cur || cust_row.digest_fr() != bp2.payload_fr {
                        return false;
                    }
                    matched += 1;
                    let e = expected_agg_map
                        .entry(grp_key_fn(d, cust_row.group_id))
                        .or_insert((0, 0));
                    e.0 += d.mult;
                    e.1 += (d.row.val as i128) * (d.mult as i128);
                } else {
                    if ord_row.fk == KEY_NEG_INF || ord_row.fk == KEY_POS_INF {
                        return false;
                    }
                    if !(bp2.k_cur < ord_row.fk && ord_row.fk < bp2.k_next) {
                        return false;
                    }
                    if proof.enable_logup {
                        let limbs = match encode_strict_gap_limbs(bp2.k_cur, ord_row.fk, bp2.k_next) {
                            Some(l) => l,
                            None => return false,
                        };
                        hop2_gap_limbs.extend_from_slice(&limbs);
                    }
                    unmatched += 1;
                }
            }
        } else {
            if d.row.fk == KEY_NEG_INF || d.row.fk == KEY_POS_INF {
                return false;
            }
            if !(bp1.k_cur < d.row.fk && d.row.fk < bp1.k_next) {
                return false;
            }
            if proof.enable_logup {
                let limbs = match encode_strict_gap_limbs(bp1.k_cur, d.row.fk, bp1.k_next) {
                    Some(l) => l,
                    None => return false,
                };
                hop1_gap_limbs.extend_from_slice(&limbs);
            }
            unmatched += 1;
        }
    }

    if hop1_idx != proof.hop1_entries.len()
        || hop2_idx != proof.hop2_entries.len()
        || matched != proof.num_matched
        || unmatched != proof.num_unmatched_gap
    {
        return false;
    }

    // 4-pairing batched arbitrary-point KZG verification for all root and bucket slot openings.
    if !root_items.is_empty() {
        let mut tr_r = FsTranscript::new(proof.query_id.as_bytes());
        for &(c, z, y, pi) in &root_items {
            tr_r.absorb_g1(b"rc", &c);
            tr_r.absorb_fr(b"rz", &z);
            tr_r.absorb_fr(b"ry", &y);
            tr_r.absorb_g1(b"rp", &pi);
        }
        let eta_r = tr_r.challenge_fr(b"eta_root_batch");
        if !root_srs.verify_batched_arbitrary_points(&root_items, eta_r) {
            return false;
        }
    }
    if !slot_items.is_empty() {
        let mut tr_s = FsTranscript::new(proof.query_id.as_bytes());
        for &(c, z, y, pi) in &slot_items {
            tr_s.absorb_g1(b"sc", &c);
            tr_s.absorb_fr(b"sz", &z);
            tr_s.absorb_fr(b"sy", &y);
            tr_s.absorb_g1(b"sp", &pi);
        }
        let eta_s = tr_s.challenge_fr(b"eta_slot_batch");
        if !bucket_srs.verify_batched_arbitrary_points(&slot_items, eta_s) {
            return false;
        }
    }

    if proof.enable_logup {
        let lu = match &proof.range_logup {
            Some(l) => l,
            None => return false,
        };
        let mut expected_limbs = Vec::with_capacity(
            filter_limbs.len() + hop1_gap_limbs.len() + hop2_gap_limbs.len(),
        );
        expected_limbs.extend_from_slice(&filter_limbs);
        expected_limbs.extend_from_slice(&hop1_gap_limbs);
        expected_limbs.extend_from_slice(&hop2_gap_limbs);
        if expected_limbs.is_empty() {
            expected_limbs.push(0);
        }
        if expected_limbs.len() != lu.num_queries || expected_limbs.len() > logup_srs.domain.size() {
            return false;
        }
        if limbs_to_comm(&expected_limbs, logup_srs) != lu.comm_queries {
            return false;
        }
        let mut tr = FsTranscript::new(proof.query_id.as_bytes());
        tr.absorb_u64(b"num_joins", proof.num_joins as u64);
        tr.absorb_g1(b"base_root_hop1", &proof.base_root_hop1);
        tr.absorb_g1(b"base_root_hop2", &proof.base_root_hop2);
        tr.absorb_g1(b"comm_deltas", &proof.comm_deltas);
        tr.absorb_g1(b"old_agg_comm", &proof.old_agg_comm);
        absorb_predicate(&mut tr, pred);
        if let Some(div) = expected_rollup_divisor {
            tr.absorb_u64(b"rollup_div", div);
        }
        if !verify_logup(lu, Some(range_table.table_comm), logup_srs, &mut tr) {
            return false;
        }
    } else if proof.range_logup.is_some() {
        return false;
    }

    let expected_triples: Vec<AggTriple> = expected_agg_map
        .into_iter()
        .map(|(gid, (count, sum))| AggTriple { gid, count, sum })
        .collect();
    if proof.agg_delta_triples != expected_triples {
        return false;
    }
    let recomputed_delta = fold_agg_triples(&expected_triples, agg_srs);
    if recomputed_delta != proof.delta_agg_comm {
        return false;
    }
    let recomputed_new =
        (G1Projective::from(proof.old_agg_comm) + G1Projective::from(proof.delta_agg_comm))
            .into_affine();
    recomputed_new == proof.new_agg_comm
}

#[allow(clippy::too_many_arguments)]
pub fn verify_incremental_query(
    proof: &VeriDeltaProof,
    expected_num_joins: usize,
    expected_root_hop1: G1Affine,
    expected_root_hop2: G1Affine,
    expected_delta_comm: G1Affine,
    expected_old_agg: G1Affine,
    pred: &RangePredicate,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> bool {
    verify_incremental_query_rollup(
        proof,
        expected_num_joins,
        expected_root_hop1,
        expected_root_hop2,
        expected_delta_comm,
        expected_old_agg,
        pred,
        None,
        bucket_srs,
        root_srs,
        agg_srs,
        logup_srs,
        delta_srs,
        range_table,
    )
}

/// Verified full bilateral 3-table step covering:
///   `Delta(R ⋈ S ⋈ U) = (dR ⋈ S_{t+1} ⋈ U_{t+1}) + (R_t ⋈ dS ⋈ U_{t+1}) + (R_t ⋈ S_t ⋈ dU)`
/// including deterministic cross-terms (`dR ⋈ dS`, `dR ⋈ dU`, `dS ⋈ dU`, `dR ⋈ dS ⋈ dU`),
/// stateless table state transitions, and 1:N reverse-FK completeness proofs.
#[derive(Clone, Debug)]
pub struct BilateralStepMetrics {
    pub transition_prove_ms: f64,
    pub transition_verify_ms: f64,
    pub fact_commit_ms: f64,
    pub rev_tr_prove_ms: f64,
    pub rev_tr_verify_ms: f64,
    pub fact_delta_prove_ms: f64,
    pub dim_fanout_prove_ms: f64,
    pub verify_ms: f64,
    pub total_prove_ms: f64,
    pub proof_bytes: usize,
    pub fact_matched: usize,
    pub dim1_fanout_rows: usize,
    pub dim2_fanout_rows: usize,
    pub verified_ok: bool,
    pub new_agg_comm: G1Affine,
    pub delta_agg_map: BTreeMap<u64, (i64, i128)>,
}

/// Merge `(COUNT, SUM)` delta maps in place.
pub fn merge_agg_maps(dst: &mut BTreeMap<u64, (i64, i128)>, src: &BTreeMap<u64, (i64, i128)>) {
    for (&g, &(dc, ds)) in src {
        let e = dst.entry(g).or_insert((0, 0));
        e.0 += dc;
        e.1 += ds;
        if e.0 == 0 && e.1 == 0 {
            dst.remove(&g);
        }
    }
}

/// Apply and verify a complete bilateral epoch update over 0-, 1-, or 2-join schema.
/// `orders_tbl`, `cust_tbl`, `rev_li_by_ord`, `rev_ord_by_cust` are updated in place to `t+1`,
/// with stateless `TableTransitionProof` verification on BOTH dimension tables AND reverse-FK
/// indexes, plus continuous chaining of `old_agg_comm -> new_agg_comm`.
#[allow(clippy::too_many_arguments)]
pub fn run_verified_bilateral_epoch_chained(
    epoch_label: &str,
    num_joins: usize,
    pred: &RangePredicate,
    delta_li: &[ZDelta],
    delta_ord: &[ZDelta],
    delta_cust: &[ZDelta],
    old_agg_comm: G1Affine,
    orders_tbl: &mut DynamicTable,
    cust_tbl: &mut DynamicTable,
    rev_li_by_ord: &mut ReverseFkTable,
    rev_ord_by_cust: &mut ReverseFkTable,
    batch_cap: usize,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> BilateralStepMetrics {
    let t_all = Instant::now();
    let mut delta_agg_map: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    let mut proof_bytes = 0usize;
    let mut ver_ms = 0.0;
    let mut all_ok = true;

    // Save pre-update reverse-FK roots & coeffs (for R_t ⋈ dS ⋈ U_{t+1} and R_t ⋈ S_t ⋈ dU).
    let pre_rev_li_root = rev_li_by_ord.inner.root_comm;
    let pre_rev_ord_root = rev_ord_by_cust.inner.root_comm;
    let pre_rev_li_rc = if num_joins >= 1 && (!delta_ord.is_empty() || !delta_cust.is_empty()) {
        Some(rev_li_by_ord.inner.root_poly_coeffs(root_srs))
    } else {
        None
    };
    let pre_rev_ord_rc = if num_joins == 2 && !delta_cust.is_empty() {
        Some(rev_ord_by_cust.inner.root_poly_coeffs(root_srs))
    } else {
        None
    };

    // 1. Stateless verified transitions on dimension tables (`O -> O_{t+1}`, `C -> C_{t+1}`).
    let t_tr = Instant::now();
    let old_ord_root = orders_tbl.root_comm;
    let old_cust_root = cust_tbl.root_comm;
    let ord_tr = if num_joins >= 1 && !delta_ord.is_empty() {
        let (_, _, tr) = orders_tbl.apply_deltas_verifiable(delta_ord, bucket_srs, root_srs);
        Some(tr)
    } else {
        None
    };
    let cust_tr = if num_joins == 2 && !delta_cust.is_empty() {
        let (_, _, tr) = cust_tbl.apply_deltas_verifiable(delta_cust, bucket_srs, root_srs);
        Some(tr)
    } else {
        None
    };
    let transition_prove_ms = t_tr.elapsed().as_secs_f64() * 1000.0;

    let t_trv = Instant::now();
    if let Some(ref tr) = ord_tr {
        proof_bytes += tr.compressed_size();
        all_ok &= DynamicTable::verify_transition(
            old_ord_root,
            orders_tbl.root_comm,
            delta_ord,
            tr,
            orders_tbl.bucket_size,
            bucket_srs,
            root_srs,
        );
    }
    if let Some(ref tr) = cust_tr {
        proof_bytes += tr.compressed_size();
        all_ok &= DynamicTable::verify_transition(
            old_cust_root,
            cust_tbl.root_comm,
            delta_cust,
            tr,
            cust_tbl.bucket_size,
            bucket_srs,
            root_srs,
        );
    }
    let transition_verify_ms = t_trv.elapsed().as_secs_f64() * 1000.0;
    ver_ms += transition_verify_ms;

    // 2. Fact-side term: `dL ⋈ O_{t+1} ⋈ C_{t+1}` (captures ALL cross-terms involving dL!).
    let t_f = Instant::now();
    let ord_rc_after = if num_joins >= 1 {
        Some(orders_tbl.root_poly_coeffs(root_srs))
    } else {
        None
    };
    let cust_rc_after = if num_joins == 2 {
        Some(cust_tbl.root_poly_coeffs(root_srs))
    } else {
        None
    };
    let mut fact_matched = 0usize;
    let mut cur_agg = old_agg_comm;
    for (ci, ch) in delta_li.chunks(batch_cap).enumerate() {
        let lbl = format!("{}::f{}", epoch_label, ci);
        let (pf, tm, next_agg) = prove_incremental_query(
            &lbl,
            ch,
            if num_joins >= 1 { Some(orders_tbl) } else { None },
            ord_rc_after.as_deref(),
            if num_joins == 2 { Some(cust_tbl) } else { None },
            cust_rc_after.as_deref(),
            pred,
            cur_agg,
            bucket_srs,
            root_srs,
            agg_srs,
            logup_srs,
            delta_srs,
            range_table,
        );
        all_ok &= tm.verified_ok;
        ver_ms += tm.verify_ms;
        proof_bytes += tm.proof_bytes;
        fact_matched += tm.num_matched;
        merge_agg_maps(&mut delta_agg_map, &pf.agg_delta_map());
        cur_agg = next_agg;
    }
    let fact_delta_prove_ms = t_f.elapsed().as_secs_f64() * 1000.0;

    // 3. Dim-1 term: `L_t ⋈ dO ⋈ C_{t+1}` via verified 1:N reverse-FK fan-out on `pre_rev_li_root`.
    let t_d = Instant::now();
    let mut dim1_fanout_rows = 0usize;
    let mut dim2_fanout_rows = 0usize;
    if num_joins >= 1 && !delta_ord.is_empty() {
        let rc_rev_li = pre_rev_li_rc.as_deref().unwrap();
        let mut expanded_d1: Vec<ZDelta> = Vec::new();
        for do_row in delta_ord {
            let fo = rev_li_by_ord.prove_fanout(do_row.row.key, rc_rev_li, bucket_srs, root_srs);
            proof_bytes += fo.compressed_size();
            let tv = Instant::now();
            let verified_children = ReverseFkTable::verify_fanout(
                pre_rev_li_root,
                do_row.row.key,
                &fo,
                bucket_srs,
                root_srs,
            );
            ver_ms += tv.elapsed().as_secs_f64() * 1000.0;
            if let Some(children) = verified_children {
                for mut ch_row in children {
                    ch_row.fk = do_row.row.fk; // carry new order's customer FK for Hop-2!
                    if num_joins == 1 {
                        ch_row.group_id = do_row.row.group_id;
                    }
                    expanded_d1.push(ZDelta {
                        row: ch_row,
                        mult: do_row.mult,
                    });
                    dim1_fanout_rows += 1;
                }
            } else {
                all_ok = false;
            }
        }
        // Verify expanded dim-1 fan-out deltas cleanly (0-join for 1-join schema, 1-join into C_{t+1} for 2-join).
        for (ci, ch) in expanded_d1.chunks(batch_cap).enumerate() {
            let lbl = format!("{}::d1_{}", epoch_label, ci);
            let (pf, tm, next_agg) = prove_incremental_query(
                &lbl,
                ch,
                if num_joins == 2 { Some(cust_tbl) } else { None },
                if num_joins == 2 { cust_rc_after.as_deref() } else { None },
                None,
                None,
                pred,
                cur_agg,
                bucket_srs,
                root_srs,
                agg_srs,
                logup_srs,
                delta_srs,
                range_table,
            );
            all_ok &= tm.verified_ok;
            ver_ms += tm.verify_ms;
            proof_bytes += tm.proof_bytes;
            merge_agg_maps(&mut delta_agg_map, &pf.agg_delta_map());
            cur_agg = next_agg;
        }
    }

    // 4. Dim-2 term: `L_t ⋈ O_t ⋈ dC` via two-hop verified reverse-FK fan-out on `pre_rev_ord_root` -> `pre_rev_li_root`.
    if num_joins == 2 && !delta_cust.is_empty() {
        let rc_rev_ord = pre_rev_ord_rc.as_deref().unwrap();
        let rc_rev_li = pre_rev_li_rc.as_deref().unwrap();
        let mut expanded_d2: Vec<ZDelta> = Vec::new();
        for dc_row in delta_cust {
            let fo_ord =
                rev_ord_by_cust.prove_fanout(dc_row.row.key, rc_rev_ord, bucket_srs, root_srs);
            proof_bytes += fo_ord.compressed_size();
            let tv1 = Instant::now();
            let ord_children = ReverseFkTable::verify_fanout(
                pre_rev_ord_root,
                dc_row.row.key,
                &fo_ord,
                bucket_srs,
                root_srs,
            );
            ver_ms += tv1.elapsed().as_secs_f64() * 1000.0;
            if let Some(ords) = ord_children {
                for ord_r in ords {
                    let fo_li =
                        rev_li_by_ord.prove_fanout(ord_r.key, rc_rev_li, bucket_srs, root_srs);
                    proof_bytes += fo_li.compressed_size();
                    let tv2 = Instant::now();
                    let li_children = ReverseFkTable::verify_fanout(
                        pre_rev_li_root,
                        ord_r.key,
                        &fo_li,
                        bucket_srs,
                        root_srs,
                    );
                    ver_ms += tv2.elapsed().as_secs_f64() * 1000.0;
                    if let Some(lis) = li_children {
                        for mut lr in lis {
                            lr.group_id = dc_row.row.group_id;
                            expanded_d2.push(ZDelta {
                                row: lr,
                                mult: dc_row.mult,
                            });
                            dim2_fanout_rows += 1;
                        }
                    } else {
                        all_ok = false;
                    }
                }
            } else {
                all_ok = false;
            }
        }
        for (ci, ch) in expanded_d2.chunks(batch_cap).enumerate() {
            let lbl = format!("{}::d2_{}", epoch_label, ci);
            let (pf, tm, next_agg) = prove_incremental_query(
                &lbl,
                ch,
                None,
                None,
                None,
                None,
                pred,
                cur_agg,
                bucket_srs,
                root_srs,
                agg_srs,
                logup_srs,
                delta_srs,
                range_table,
            );
            all_ok &= tm.verified_ok;
            ver_ms += tm.verify_ms;
            proof_bytes += tm.proof_bytes;
            merge_agg_maps(&mut delta_agg_map, &pf.agg_delta_map());
            cur_agg = next_agg;
        }
    }
    let dim_fanout_prove_ms = t_d.elapsed().as_secs_f64() * 1000.0;

    // 5. Advance reverse-FK indexes to epoch `t+1` with stateless `TableTransitionProof`s!
    let t_rtr = Instant::now();
    let rev_li_tr = if num_joins >= 1 && !delta_li.is_empty() {
        rev_li_by_ord.apply_child_deltas_verifiable(delta_li, bucket_srs, root_srs)
    } else {
        None
    };
    let rev_ord_tr = if num_joins == 2 && !delta_ord.is_empty() {
        rev_ord_by_cust.apply_child_deltas_verifiable(delta_ord, bucket_srs, root_srs)
    } else {
        None
    };
    let rev_tr_prove_ms = t_rtr.elapsed().as_secs_f64() * 1000.0;

    let t_rtrv = Instant::now();
    // Client-side auditor explicitly re-derives `rev_d` from authenticated `delta_li`/`delta_ord`
    // (`O(fan-out)` hashing/mapping) rather than blindly trusting prover-supplied `rev_d`.
    if let Some((old_rl_root, ref rev_d, ref tr_pf)) = rev_li_tr {
        let client_rev_d: Vec<ZDelta> = delta_li
            .iter()
            .map(|d| ZDelta {
                row: ReverseFkTable::to_rev_row(&d.row),
                mult: d.mult,
            })
            .collect();
        all_ok &= client_rev_d == *rev_d;
        proof_bytes += tr_pf.compressed_size();
        all_ok &= DynamicTable::verify_transition(
            old_rl_root,
            rev_li_by_ord.inner.root_comm,
            &client_rev_d,
            tr_pf,
            rev_li_by_ord.inner.bucket_size,
            bucket_srs,
            root_srs,
        );
    }
    if let Some((old_ro_root, ref rev_d, ref tr_pf)) = rev_ord_tr {
        let client_rev_d: Vec<ZDelta> = delta_ord
            .iter()
            .map(|d| ZDelta {
                row: ReverseFkTable::to_rev_row(&d.row),
                mult: d.mult,
            })
            .collect();
        all_ok &= client_rev_d == *rev_d;
        proof_bytes += tr_pf.compressed_size();
        all_ok &= DynamicTable::verify_transition(
            old_ro_root,
            rev_ord_by_cust.inner.root_comm,
            &client_rev_d,
            tr_pf,
            rev_ord_by_cust.inner.bucket_size,
            bucket_srs,
            root_srs,
        );
    }
    let rev_tr_verify_ms = t_rtrv.elapsed().as_secs_f64() * 1000.0;
    ver_ms += rev_tr_verify_ms;

    let total_prove_ms = (t_all.elapsed().as_secs_f64() * 1000.0 - ver_ms).max(0.0);
    BilateralStepMetrics {
        transition_prove_ms: transition_prove_ms + rev_tr_prove_ms,
        transition_verify_ms: transition_verify_ms + rev_tr_verify_ms,
        fact_commit_ms: 0.0,
        rev_tr_prove_ms,
        rev_tr_verify_ms,
        fact_delta_prove_ms,
        dim_fanout_prove_ms,
        verify_ms: ver_ms,
        total_prove_ms,
        proof_bytes,
        fact_matched,
        dim1_fanout_rows,
        dim2_fanout_rows,
        verified_ok: all_ok,
        new_agg_comm: cur_agg,
        delta_agg_map,
    }
}

/// Deserialize a `VeriDeltaProof` from raw wire bytes and verify it end-to-end.
#[allow(clippy::too_many_arguments)]
pub fn verify_veridelta_from_wire_bytes(
    wire_bytes: &[u8],
    num_joins: usize,
    base_root_hop1: G1Affine,
    base_root_hop2: G1Affine,
    comm_deltas: G1Affine,
    old_agg_comm: G1Affine,
    pred: &RangePredicate,
    rollup_divisor: Option<u64>,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> Option<VeriDeltaProof> {
    let pf = VeriDeltaProof::deserialize_compressed(wire_bytes).ok()?;
    if verify_incremental_query_rollup(
        &pf,
        num_joins,
        base_root_hop1,
        base_root_hop2,
        comm_deltas,
        old_agg_comm,
        pred,
        rollup_divisor,
        bucket_srs,
        root_srs,
        agg_srs,
        logup_srs,
        delta_srs,
        range_table,
    ) {
        Some(pf)
    } else {
        None
    }
}

/// Backward-compatible wrapper initializing `old_agg_comm` to identity.
#[allow(clippy::too_many_arguments)]
pub fn run_verified_bilateral_epoch(
    epoch_label: &str,
    num_joins: usize,
    pred: &RangePredicate,
    delta_li: &[ZDelta],
    delta_ord: &[ZDelta],
    delta_cust: &[ZDelta],
    orders_tbl: &mut DynamicTable,
    cust_tbl: &mut DynamicTable,
    rev_li_by_ord: &mut ReverseFkTable,
    rev_ord_by_cust: &mut ReverseFkTable,
    batch_cap: usize,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> BilateralStepMetrics {
    run_verified_bilateral_epoch_chained(
        epoch_label,
        num_joins,
        pred,
        delta_li,
        delta_ord,
        delta_cust,
        G1Affine::default(),
        orders_tbl,
        cust_tbl,
        rev_li_by_ord,
        rev_ord_by_cust,
        batch_cap,
        bucket_srs,
        root_srs,
        agg_srs,
        logup_srs,
        delta_srs,
        range_table,
    )
}

/// Helper: commit a slice of `u64` keys into Lagrange chunk commitments over `srs.domain`.
pub fn commit_key_chunks(keys: &[u64], srs: &KzgSrs) -> Vec<G1Affine> {
    let chunk_sz = srs.domain.size() / 2;
    let n = srs.domain.size();
    if keys.is_empty() {
        return vec![srs.commit_evals(&vec![Fr::zero(); n])];
    }
    keys.chunks(chunk_sz)
        .collect::<Vec<_>>()
        .par_iter()
        .map(|ch| {
            let mut evals = vec![Fr::zero(); n];
            for (i, &k) in ch.iter().enumerate() {
                evals[i] = Fr::from(k);
            }
            srs.commit_evals(&evals)
        })
        .collect()
}

/// Commitment-bound chunked batch sort-merge proof certifying:
///  - every `mono_sorts[c]` permutes the committed input chunk `expected_key_comms[c]`,
///  - every key lies in `[0, 2^24)` (via `first_val/last_val` KZG boundary openings),
///  - cross-chunk global monotonicity (`mono_sorts[c].last_val <= mono_sorts[c+1].first_val`) when sorted globally,
///  - predicate filter LogUp chunks are bound to `pred` in Fiat-Shamir transcript,
///  - output `(COUNT, SUM)` aggregate commitment matches `agg_triples`.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct BatchSortMergeProof {
    pub num_rows: usize,
    pub input_key_comms: Vec<G1Affine>,
    pub mono_sorts: Vec<MonotonicSortProof>,
    pub filter_logups: Vec<LogUpProof>,
    pub agg_triples: Vec<AggTriple>,
    pub agg_comm: G1Affine,
}

pub fn prove_batch_sort_merge(
    query_id: &str,
    rows: &[TupleRow],
    pred: &RangePredicate,
    srs: &KzgSrs,
    agg_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> (BatchSortMergeProof, f64, f64, usize) {
    let t0 = Instant::now();
    let sort_chunk = srs.domain.size() / 2;

    // Input key chunks (pre-sort commitments) and globally sorted key chunks.
    let raw_keys: Vec<u64> = rows.iter().map(|r| r.key).collect();
    let input_key_comms = commit_key_chunks(&raw_keys, srs);
    let mut global_sorted = raw_keys.clone();
    global_sorted.sort();

    let key_pairs: Vec<(usize, Vec<u64>, Vec<u64>)> = if raw_keys.is_empty() {
        vec![(0, vec![0], vec![0])]
    } else {
        raw_keys
            .chunks(sort_chunk)
            .enumerate()
            .map(|(cid, ch)| {
                let mut s = ch.to_vec();
                s.sort();
                (cid, ch.to_vec(), s)
            })
            .collect()
    };

    let mono_sorts: Vec<MonotonicSortProof> = key_pairs
        .par_iter()
        .map(|(cid, uns, srt)| {
            let lbl = format!("{}::ms{}", query_id, cid);
            let mut tr = FsTranscript::new(lbl.as_bytes());
            tr.absorb_g1(b"in_comm", &input_key_comms[*cid]);
            prove_sorted_permutation(uns, srt, srs, range_table, &mut tr)
        })
        .collect();

    let filter_chunks: Vec<&[TupleRow]> = rows.chunks(ROWS_PER_FILTER_CHUNK).collect();
    let filter_logups: Vec<LogUpProof> = if filter_chunks.is_empty() {
        let mut tr = FsTranscript::new(format!("{}::fl0", query_id).as_bytes());
        absorb_predicate(&mut tr, pred);
        vec![prove_logup_fixed(&[0], range_table, srs, &mut tr)]
    } else {
        filter_chunks
            .par_iter()
            .enumerate()
            .map(|(cid, ch)| {
                let mut limbs = Vec::with_capacity(ch.len() * 24);
                for r in *ch {
                    if pred.matches(r) {
                        push_filter_limbs(
                            &mut limbs,
                            r.attr_date,
                            r.val,
                            pred.date_lo,
                            pred.date_hi,
                            pred.val_lo,
                            pred.val_hi,
                        );
                    }
                }
                if limbs.is_empty() {
                    limbs.push(0);
                }
                let lbl = format!("{}::fl{}", query_id, cid);
                let mut tr = FsTranscript::new(lbl.as_bytes());
                absorb_predicate(&mut tr, pred);
                tr.absorb_u64(b"num_rows", rows.len() as u64);
                prove_logup_fixed(&limbs, range_table, srs, &mut tr)
            })
            .collect()
    };

    let mut agg_map: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    for r in rows {
        if pred.matches(r) {
            let e = agg_map.entry(r.group_id).or_insert((0, 0));
            e.0 += 1;
            e.1 += r.val as i128;
        }
    }
    let agg_triples: Vec<AggTriple> = agg_map
        .into_iter()
        .map(|(gid, (count, sum))| AggTriple { gid, count, sum })
        .collect();
    let agg_comm = fold_agg_triples(&agg_triples, agg_srs);
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let proof = BatchSortMergeProof {
        num_rows: rows.len(),
        input_key_comms: input_key_comms.clone(),
        mono_sorts,
        filter_logups,
        agg_triples,
        agg_comm,
    };
    let size_bytes = proof.compressed_size();

    let tv = Instant::now();
    let ok = verify_batch_sort_merge(
        query_id,
        &proof,
        &input_key_comms,
        pred,
        false,
        srs,
        agg_srs,
        range_table,
    );
    let verify_ms = tv.elapsed().as_secs_f64() * 1000.0;
    assert!(ok, "batch sort-merge verification must pass");
    (proof, prove_ms, verify_ms, size_bytes)
}

#[allow(clippy::too_many_arguments)]
pub fn verify_batch_sort_merge(
    query_id: &str,
    proof: &BatchSortMergeProof,
    expected_key_comms: &[G1Affine],
    pred: &RangePredicate,
    require_global_chunk_order: bool,
    srs: &KzgSrs,
    agg_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> bool {
    if proof.mono_sorts.is_empty()
        || proof.filter_logups.is_empty()
        || proof.input_key_comms != expected_key_comms
        || proof.mono_sorts.len() != expected_key_comms.len()
    {
        return false;
    }
    let expected_filter_chunks = if proof.num_rows == 0 {
        1
    } else {
        (proof.num_rows + ROWS_PER_FILTER_CHUNK - 1) / ROWS_PER_FILTER_CHUNK
    };
    if proof.filter_logups.len() != expected_filter_chunks {
        return false;
    }
    for (cid, ms) in proof.mono_sorts.iter().enumerate() {
        if ms.perm_proof.comm_in != expected_key_comms[cid] {
            return false;
        }
        let lbl = format!("{}::ms{}", query_id, cid);
        let mut tr = FsTranscript::new(lbl.as_bytes());
        tr.absorb_g1(b"in_comm", &expected_key_comms[cid]);
        if !verify_sorted_permutation(ms, srs, range_table, &mut tr) {
            return false;
        }
        if require_global_chunk_order && cid > 0 && proof.mono_sorts[cid - 1].last_val > ms.first_val
        {
            return false;
        }
    }
    for (cid, fl) in proof.filter_logups.iter().enumerate() {
        let lbl = format!("{}::fl{}", query_id, cid);
        let mut tr = FsTranscript::new(lbl.as_bytes());
        if proof.num_rows > 0 {
            absorb_predicate(&mut tr, pred);
            tr.absorb_u64(b"num_rows", proof.num_rows as u64);
        } else {
            absorb_predicate(&mut tr, pred);
        }
        if !verify_logup(fl, Some(range_table.table_comm), srs, &mut tr) {
            return false;
        }
    }
    fold_agg_triples(&proof.agg_triples, agg_srs) == proof.agg_comm
}

/// Verified post-delete live-group `MAX(val)` fallback proof.
/// Sorts the shifted live target values `r.val` globally into chunks, binds every chunk to
/// `expected_val_comms`, enforces `prev_chunk.last_val <= next_chunk.first_val`, and certifies
/// `proved_max == last_chunk.last_val` (`None` if the live group is empty).
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct GroupMaxFallbackProof {
    pub num_live_rows: usize,
    pub val_comms: Vec<G1Affine>,
    pub mono_sorts: Vec<MonotonicSortProof>,
    pub proved_max: Option<u64>,
}

pub fn prove_group_max_fallback(
    label: &str,
    live_rows: &[TupleRow],
    srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> (GroupMaxFallbackProof, f64, f64, usize) {
    let t0 = Instant::now();
    if live_rows.is_empty() {
        let pf = GroupMaxFallbackProof {
            num_live_rows: 0,
            val_comms: Vec::new(),
            mono_sorts: Vec::new(),
            proved_max: None,
        };
        return (pf, t0.elapsed().as_secs_f64() * 1000.0, 0.0, 0);
    }
    let sort_chunk = srs.domain.size() / 2;
    let mut vals: Vec<u64> = live_rows
        .iter()
        .map(|r| {
            assert!(
                r.val >= 0 && (r.val as u64) < (1u64 << 24),
                "group MAX value {} out of [0, 2^24) range",
                r.val
            );
            r.val as u64
        })
        .collect();
    // Globally sort BEFORE chunking so cross-chunk boundary check certifies exact global MAX.
    vals.sort();
    let val_comms = commit_key_chunks(&vals, srs);

    let chunks: Vec<&[u64]> = vals.chunks(sort_chunk).collect();
    let mono_sorts: Vec<MonotonicSortProof> = chunks
        .par_iter()
        .enumerate()
        .map(|(cid, ch)| {
            let lbl = format!("{}::gmax{}", label, cid);
            let mut tr = FsTranscript::new(lbl.as_bytes());
            tr.absorb_g1(b"val_comm", &val_comms[cid]);
            prove_sorted_permutation(ch, ch, srs, range_table, &mut tr)
        })
        .collect();
    let proved_max = Some(*vals.last().unwrap());
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let pf = GroupMaxFallbackProof {
        num_live_rows: live_rows.len(),
        val_comms: val_comms.clone(),
        mono_sorts,
        proved_max,
    };
    let bytes = pf.compressed_size();

    let tv = Instant::now();
    let ok = verify_group_max_fallback(label, &pf, &val_comms, srs, range_table);
    let verify_ms = tv.elapsed().as_secs_f64() * 1000.0;
    assert!(ok, "group MAX fallback proof must verify");
    (pf, prove_ms, verify_ms, bytes)
}

pub fn verify_group_max_fallback(
    label: &str,
    proof: &GroupMaxFallbackProof,
    expected_val_comms: &[G1Affine],
    srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> bool {
    if proof.num_live_rows == 0 {
        return proof.val_comms.is_empty()
            && proof.mono_sorts.is_empty()
            && proof.proved_max.is_none();
    }
    if proof.val_comms != expected_val_comms
        || proof.mono_sorts.is_empty()
        || proof.mono_sorts.len() != expected_val_comms.len()
    {
        return false;
    }
    for (cid, ms) in proof.mono_sorts.iter().enumerate() {
        if ms.perm_proof.comm_in != expected_val_comms[cid] {
            return false;
        }
        let lbl = format!("{}::gmax{}", label, cid);
        let mut tr = FsTranscript::new(lbl.as_bytes());
        tr.absorb_g1(b"val_comm", &expected_val_comms[cid]);
        if !verify_sorted_permutation(ms, srs, range_table, &mut tr) {
            return false;
        }
        if cid > 0 && proof.mono_sorts[cid - 1].last_val > ms.first_val {
            return false;
        }
    }
    let last_max = proof.mono_sorts.last().unwrap().last_val;
    proof.proved_max == Some(last_max)
}
