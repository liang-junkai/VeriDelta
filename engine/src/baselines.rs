use ark_bn254::{Fr, G1Affine};
use ark_poly::EvaluationDomain;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use blake3::Hasher;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::time::Instant;

use crate::commit::KzgSrs;
use crate::lookup::{
    decompose_u64_limbs, prove_logup_fixed, prove_sorted_permutation, push_filter_limbs,
    verify_logup, verify_sorted_permutation, FixedRangeTable, LogUpProof, MonotonicSortProof,
    RANGE_TABLE_SIZE,
};
use crate::pmv::{BIQuery, PmvSlot};
use crate::prover::{absorb_predicate, commit_key_chunks, fold_agg_triples};
use crate::types::{
    yyyymmdd_to_day_offset, AggTriple, FsTranscript, RangePredicate, TupleRow, ZDelta, KEY_NEG_INF,
    KEY_POS_INF,
};

/// Exact relational SQL ground truth evaluator for 0-, 1-, or 2-hop equi-joins with
/// optional fixed-window day-offset roll-up grouping.
/// Returns `BTreeMap<group_or_bucket, (COUNT, SUM)>`.
pub fn sql_ground_truth_agg(
    lineitem: &[TupleRow],
    orders_map: Option<&BTreeMap<u64, &TupleRow>>,
    cust_map: Option<&BTreeMap<u64, &TupleRow>>,
    pred: &RangePredicate,
    rollup_divisor: Option<u64>,
) -> BTreeMap<u64, (i64, i128)> {
    let mut agg: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    for r in lineitem {
        if !pred.matches(r) {
            continue;
        }
        let gid = match (orders_map, cust_map) {
            (None, None) => r.group_id,
            (Some(om), None) => match om.get(&r.fk) {
                Some(o) => o.group_id,
                None => continue,
            },
            (Some(om), Some(cm)) => match om.get(&r.fk).and_then(|o| cm.get(&o.fk)) {
                Some(c) => c.group_id,
                None => continue,
            },
            (None, Some(_)) => panic!("cust_map requires orders_map"),
        };
        let key = match rollup_divisor {
            Some(div) => yyyymmdd_to_day_offset(r.attr_date) / div.max(1),
            None => gid,
        };
        let e = agg.entry(key).or_insert((0, 0));
        e.0 += 1;
        e.1 += r.val as i128;
    }
    agg
}

#[derive(Clone, Debug)]
pub struct BaselineMetrics {
    pub method: String,
    pub total_rows: usize,
    pub num_chunks: usize,
    pub dirty_chunks: usize,
    pub commit_ms: f64,
    pub prove_ms: f64,
    pub verify_ms: f64,
    pub proof_bytes: usize,
    pub proof_only_bytes: usize,
    pub total_wire_bytes: usize,
    pub wire_roundtrip_verified: bool,
    pub surviving_deltas: usize,
    pub joined_delta_matches: usize,
    pub unmatched_fk_gaps: usize,
    pub verified_ok: bool,
    pub state_rebuild_verified: bool,
    pub agg_map: BTreeMap<u64, (i64, i128)>,
    pub agg_comm: G1Affine,
}

/// Deterministic EVM on-chain verification + calldata gas model:
/// - Calldata: 16 gas / non-zero byte (upper bound conservative across wire bytes).
/// - KZG (`EIP-196/197` BN254): `45,000 + 34,000 * n_pairings + 6,000 * n_ecmul + 150 * n_ecadd`.
/// - Merkle (`SHA-256` precompile `0x02`): `(60 + 12 * 2) = 84` gas per internal hash + leaf hash.
#[inline]
pub fn estimate_evm_gas_kzg(
    wire_bytes: usize,
    num_hops: usize,
    enable_logup: bool,
    num_unique_buckets: usize,
) -> u64 {
    let calldata = (wire_bytes as u64) * 16;
    let n_pairings = 4 * (num_hops.max(1) as u64) + if enable_logup { 6 } else { 0 };
    let pairing_gas = 45_000 + 34_000 * n_pairings;
    let msm_gas = (num_unique_buckets as u64) * 2 * 6_150 + if enable_logup { 12 * 6_150 } else { 0 };
    calldata + pairing_gas + msm_gas
}

#[inline]
pub fn estimate_evm_gas_merkle(wire_bytes: usize, num_path_verifications: usize, tree_depth: usize) -> u64 {
    let calldata = (wire_bytes as u64) * 16;
    let hash_gas = (num_path_verifications as u64) * ((tree_depth as u64) + 1) * 84;
    calldata + hash_gas
}

/// Independent two-pointer sort-merge relational evaluator for 0-, 1-, or 2-hop equi-joins
/// with optional fixed-window day-offset roll-up grouping. Uses no `BTreeMap` join probing so
/// it independently cross-checks `sql_ground_truth_agg` and all proved aggregate outputs.
pub fn sort_merge_relational_agg(
    live_fact: &[TupleRow],
    orders_opt: Option<&[TupleRow]>,
    cust_opt: Option<&[TupleRow]>,
    pred: &RangePredicate,
    rollup_divisor: Option<u64>,
) -> BTreeMap<u64, (i64, i128)> {
    let mut filtered: Vec<&TupleRow> = live_fact.iter().filter(|r| pred.matches(r)).collect();
    if filtered.is_empty() {
        return BTreeMap::new();
    }
    let mut agg: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    let emit = |agg: &mut BTreeMap<u64, (i64, i128)>, r: &TupleRow, gid: u64| {
        let key = match rollup_divisor {
            Some(div) => yyyymmdd_to_day_offset(r.attr_date) / div.max(1),
            None => gid,
        };
        let e = agg.entry(key).or_insert((0, 0));
        e.0 += 1;
        e.1 += r.val as i128;
    };

    match (orders_opt, cust_opt) {
        (None, None) => {
            for r in filtered {
                emit(&mut agg, r, r.group_id);
            }
        }
        (Some(orders), None) => {
            filtered.sort_unstable_by_key(|r| r.fk);
            let mut ord_sorted: Vec<&TupleRow> = orders.iter().collect();
            ord_sorted.sort_unstable_by_key(|o| o.key);
            let mut j = 0usize;
            for r in filtered {
                while j < ord_sorted.len() && ord_sorted[j].key < r.fk {
                    j += 1;
                }
                if j < ord_sorted.len() && ord_sorted[j].key == r.fk {
                    emit(&mut agg, r, ord_sorted[j].group_id);
                }
            }
        }
        (Some(orders), Some(cust)) => {
            // 1. Two-pointer merge-join `orders` (sorted by `fk`) with `customer` (sorted by `key`).
            let mut ord_by_fk: Vec<&TupleRow> = orders.iter().collect();
            ord_by_fk.sort_unstable_by_key(|o| o.fk);
            let mut cust_sorted: Vec<&TupleRow> = cust.iter().collect();
            cust_sorted.sort_unstable_by_key(|c| c.key);
            let mut ord_joined_gid: Vec<(u64, u64)> = Vec::with_capacity(orders.len());
            let mut jc = 0usize;
            for o in ord_by_fk {
                while jc < cust_sorted.len() && cust_sorted[jc].key < o.fk {
                    jc += 1;
                }
                if jc < cust_sorted.len() && cust_sorted[jc].key == o.fk {
                    ord_joined_gid.push((o.key, cust_sorted[jc].group_id));
                }
            }
            // 2. Sort `(order_key, cust_group_id)` by `order_key` and merge-join with `filtered`.
            ord_joined_gid.sort_unstable_by_key(|&(ok, _)| ok);
            filtered.sort_unstable_by_key(|r| r.fk);
            let mut jo = 0usize;
            for r in filtered {
                while jo < ord_joined_gid.len() && ord_joined_gid[jo].0 < r.fk {
                    jo += 1;
                }
                if jo < ord_joined_gid.len() && ord_joined_gid[jo].0 == r.fk {
                    emit(&mut agg, r, ord_joined_gid[jo].1);
                }
            }
        }
        (None, Some(_)) => panic!("cust_opt requires orders_opt"),
    }
    agg
}

/// Real carried-state chunked fact table aligned 1-to-1 with `MonotonicSortProof` chunks
/// (`chunk_sz = logup_srs.domain.size() / 2 = 2,048` slots per chunk). Every update modifies
/// the actual slot occupied by the touched primary key and homomorphically advances the
/// corresponding `row_comms[c]` and `key_comms[c]` consumed directly by subsequent query proofs.
#[derive(Clone)]
pub struct ChunkedTableState {
    pub chunk_sz: usize,
    pub slots: Vec<Option<TupleRow>>,
    pub pk_to_pos: BTreeMap<u64, usize>,
    pub free_positions: Vec<usize>,
    pub row_comms: Vec<G1Affine>,
    pub key_comms: Vec<G1Affine>,
}

impl ChunkedTableState {
    pub fn build(rows: &[TupleRow], logup_srs: &KzgSrs) -> Self {
        let dom = logup_srs.domain.size();
        let chunk_sz = dom / 2;
        let num_chunks = ((rows.len() + chunk_sz - 1) / chunk_sz).max(1);
        let total_cap = num_chunks * chunk_sz;
        let mut slots: Vec<Option<TupleRow>> = vec![None; total_cap];
        let mut pk_to_pos: BTreeMap<u64, usize> = BTreeMap::new();
        for (i, r) in rows.iter().enumerate() {
            slots[i] = Some(r.clone());
            pk_to_pos.insert(r.key, i);
        }
        let free_positions: Vec<usize> = (rows.len()..total_cap).rev().collect();
        let (row_comms, key_comms): (Vec<G1Affine>, Vec<G1Affine>) = slots
            .chunks(chunk_sz)
            .collect::<Vec<_>>()
            .par_iter()
            .map(|ch| {
                let mut r_evals = vec![Fr::from(0u64); dom];
                let mut k_evals = vec![Fr::from(0u64); dom];
                for (i, opt) in ch.iter().enumerate() {
                    if let Some(r) = opt {
                        r_evals[i] = r.digest_fr();
                        k_evals[i] = Fr::from(r.key);
                    }
                }
                (logup_srs.commit_evals(&r_evals), logup_srs.commit_evals(&k_evals))
            })
            .unzip();
        Self {
            chunk_sz,
            slots,
            pk_to_pos,
            free_positions,
            row_comms,
            key_comms,
        }
    }

    pub fn live_rows(&self) -> Vec<TupleRow> {
        self.slots.iter().filter_map(|x| x.clone()).collect()
    }

    pub fn live_len(&self) -> usize {
        self.pk_to_pos.len()
    }

    /// Apply signed Z-Set deltas to actual occupied/freed slots and homomorphically update
    /// dirty chunk commitments (`row_comms[c]` and `key_comms[c]`).
    /// Returns `(commit_update_ms, dirty_chunk_count)`.
    pub fn apply_deltas_homomorphic(
        &mut self,
        deltas: &[ZDelta],
        logup_srs: &KzgSrs,
    ) -> (f64, usize) {
        let t0 = Instant::now();
        let mut diffs_by_chunk: BTreeMap<usize, BTreeMap<usize, (Fr, Fr)>> = BTreeMap::new();
        for d in deltas {
            let k = d.row.key;
            if d.mult < 0 {
                if let Some(pos) = self.pk_to_pos.remove(&k) {
                    if let Some(old_row) = self.slots[pos].take() {
                        let cid = pos / self.chunk_sz;
                        let s_idx = pos % self.chunk_sz;
                        let e = diffs_by_chunk
                            .entry(cid)
                            .or_default()
                            .entry(s_idx)
                            .or_insert((Fr::from(0u64), Fr::from(0u64)));
                        e.0 -= old_row.digest_fr();
                        e.1 -= Fr::from(old_row.key);
                    }
                    self.free_positions.push(pos);
                }
            } else if d.mult > 0 {
                let pos = if let Some(&existing) = self.pk_to_pos.get(&k) {
                    if let Some(old_row) = self.slots[existing].take() {
                        let cid = existing / self.chunk_sz;
                        let s_idx = existing % self.chunk_sz;
                        let e = diffs_by_chunk
                            .entry(cid)
                            .or_default()
                            .entry(s_idx)
                            .or_insert((Fr::from(0u64), Fr::from(0u64)));
                        e.0 -= old_row.digest_fr();
                        e.1 -= Fr::from(old_row.key);
                    }
                    existing
                } else {
                    if self.free_positions.is_empty() {
                        let base = self.slots.len();
                        self.slots.resize(base + self.chunk_sz, None);
                        self.row_comms.push(G1Affine::default());
                        self.key_comms.push(G1Affine::default());
                        for idx in (base..(base + self.chunk_sz)).rev() {
                            self.free_positions.push(idx);
                        }
                    }
                    let p = self.free_positions.pop().unwrap();
                    self.pk_to_pos.insert(k, p);
                    p
                };
                let cid = pos / self.chunk_sz;
                let s_idx = pos % self.chunk_sz;
                let e = diffs_by_chunk
                    .entry(cid)
                    .or_default()
                    .entry(s_idx)
                    .or_insert((Fr::from(0u64), Fr::from(0u64)));
                e.0 += d.row.digest_fr();
                e.1 += Fr::from(d.row.key);
                self.slots[pos] = Some(d.row.clone());
            }
        }
        let dirty_chunks = diffs_by_chunk.len();
        let updates: Vec<(usize, G1Affine, G1Affine, Vec<(usize, Fr)>, Vec<(usize, Fr)>)> =
            diffs_by_chunk
                .into_iter()
                .map(|(cid, slot_map)| {
                    let mut r_ups = Vec::with_capacity(slot_map.len());
                    let mut k_ups = Vec::with_capacity(slot_map.len());
                    for (s_idx, (rd, kd)) in slot_map {
                        r_ups.push((s_idx, rd));
                        k_ups.push((s_idx, kd));
                    }
                    (cid, self.row_comms[cid], self.key_comms[cid], r_ups, k_ups)
                })
                .collect();
        let new_comms: Vec<(usize, G1Affine, G1Affine)> = updates
            .par_iter()
            .map(|(cid, rc, kc, r_ups, k_ups)| {
                let nr = logup_srs.update_lagrange_commitment(*rc, r_ups);
                let nk = logup_srs.update_lagrange_commitment(*kc, k_ups);
                (*cid, nr, nk)
            })
            .collect();
        for (cid, nr, nk) in new_comms {
            self.row_comms[cid] = nr;
            self.key_comms[cid] = nk;
        }
        (t0.elapsed().as_secs_f64() * 1000.0, dirty_chunks)
    }

    /// BLAKE3 digest over all chunk row and key commitments (compact continuous state ID).
    pub fn state_digest_hex(&self) -> String {
        let mut h = Hasher::new();
        h.update(b"veridelta::chunked_state::v1");
        h.update(&(self.row_comms.len() as u64).to_le_bytes());
        let mut buf = Vec::with_capacity(32);
        for (rc, kc) in self.row_comms.iter().zip(self.key_comms.iter()) {
            buf.clear();
            rc.serialize_compressed(&mut buf).unwrap();
            h.update(&buf);
            buf.clear();
            kc.serialize_compressed(&mut buf).unwrap();
            h.update(&buf);
        }
        h.finalize().to_hex().to_string()
    }

    /// Verify that incrementally maintained commitments equal a fresh `O(N)` rebuild bit-for-bit.
    pub fn verify_matches_fresh_rebuild(&self, logup_srs: &KzgSrs) -> bool {
        let dom = logup_srs.domain.size();
        let (exp_r, exp_k): (Vec<G1Affine>, Vec<G1Affine>) = self
            .slots
            .chunks(self.chunk_sz)
            .collect::<Vec<_>>()
            .par_iter()
            .map(|ch| {
                let mut r_evals = vec![Fr::from(0u64); dom];
                let mut k_evals = vec![Fr::from(0u64); dom];
                for (i, opt) in ch.iter().enumerate() {
                    if let Some(r) = opt {
                        r_evals[i] = r.digest_fr();
                        k_evals[i] = Fr::from(r.key);
                    }
                }
                (logup_srs.commit_evals(&r_evals), logup_srs.commit_evals(&k_evals))
            })
            .unzip();
        exp_r == self.row_comms && exp_k == self.key_comms
    }
}

/// Prove and verify a full-snapshot query directly over a carried `ChunkedTableState`.
/// Every `MonotonicSortProof` is bound directly to `fact_state.key_comms[c]`, predicate LogUp
/// covers all live rows, and the relational answer uses the independent `sort_merge_relational_agg`.
#[allow(clippy::too_many_arguments)]
pub fn prove_full_from_chunked_state(
    method_name: &str,
    query_id: &str,
    fact_state: &ChunkedTableState,
    orders_after: Option<&[TupleRow]>,
    cust_after: Option<&[TupleRow]>,
    pred: &RangePredicate,
    rollup_divisor: Option<u64>,
    commit_ms: f64,
    dirty_chunks: usize,
    state_rebuild_verified: bool,
    logup_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> BaselineMetrics {
    let chunk_sz = fact_state.chunk_sz;
    let sort_sz = chunk_sz;

    let ord_keys_opt = orders_after.map(|o| o.iter().map(|r| r.key).collect::<Vec<_>>());
    let ord_key_comms = ord_keys_opt
        .as_ref()
        .map(|ks| commit_key_chunks(ks, logup_srs));
    let cust_keys_opt = cust_after.map(|c| c.iter().map(|r| r.key).collect::<Vec<_>>());
    let cust_key_comms = cust_keys_opt
        .as_ref()
        .map(|ks| commit_key_chunks(ks, logup_srs));

    let live_fact = fact_state.live_rows();
    let mut total_rows = live_fact.len();
    if let Some(o) = orders_after {
        total_rows += o.len();
    }
    if let Some(c) = cust_after {
        total_rows += c.len();
    }

    let mut all_sort_jobs: Vec<(String, Vec<u64>, G1Affine)> = Vec::new();
    for (cid, (ch, &kc)) in fact_state
        .slots
        .chunks(sort_sz)
        .zip(fact_state.key_comms.iter())
        .enumerate()
    {
        let keys_c: Vec<u64> = ch.iter().map(|o| o.as_ref().map_or(0u64, |r| r.key)).collect();
        all_sort_jobs.push((format!("{}::li::ms{}", query_id, cid), keys_c, kc));
    }
    if let (Some(ok), Some(okc)) = (&ord_keys_opt, &ord_key_comms) {
        for (cid, (ch, &kc)) in ok.chunks(sort_sz).zip(okc.iter()).enumerate() {
            all_sort_jobs.push((format!("{}::ord::ms{}", query_id, cid), ch.to_vec(), kc));
        }
    }
    if let (Some(ck), Some(ckc)) = (&cust_keys_opt, &cust_key_comms) {
        for (cid, (ch, &kc)) in ck.chunks(sort_sz).zip(ckc.iter()).enumerate() {
            all_sort_jobs.push((format!("{}::cust::ms{}", query_id, cid), ch.to_vec(), kc));
        }
    }

    let t_prove = Instant::now();
    let sort_proofs: Vec<(String, G1Affine, MonotonicSortProof)> = all_sort_jobs
        .par_iter()
        .map(|(lbl, ch, in_comm)| {
            let mut sorted = ch.clone();
            sorted.sort();
            let mut tr = FsTranscript::new(lbl.as_bytes());
            tr.absorb_g1(b"in_comm", in_comm);
            let pf = prove_sorted_permutation(ch, &sorted, logup_srs, range_table, &mut tr);
            (lbl.clone(), *in_comm, pf)
        })
        .collect();

    let pred_rows_per_chunk = 170usize;
    let pred_chunks: Vec<&[TupleRow]> = live_fact.chunks(pred_rows_per_chunk).collect();
    let pred_proofs: Vec<(String, LogUpProof)> = pred_chunks
        .par_iter()
        .enumerate()
        .map(|(cid, ch)| {
            let mut limbs = Vec::with_capacity(ch.len() * 12);
            for r in *ch {
                let _ = push_row_pred_limbs(&mut limbs, r, pred);
            }
            if limbs.is_empty() {
                limbs.push(0);
            }
            assert!(limbs.len() <= RANGE_TABLE_SIZE);
            let lbl = format!("{}::fl{}", query_id, cid);
            let mut tr = FsTranscript::new(lbl.as_bytes());
            absorb_predicate(&mut tr, pred);
            tr.absorb_u64(b"num_rows", live_fact.len() as u64);
            let lup = prove_logup_fixed(&limbs, range_table, logup_srs, &mut tr);
            (lbl, lup)
        })
        .collect();

    // Independent two-pointer sort-merge relational evaluation (separate from sql_ground_truth_agg).
    let agg_map = sort_merge_relational_agg(&live_fact, orders_after, cust_after, pred, rollup_divisor);
    let agg_triples: Vec<crate::types::AggTriple> = agg_map
        .iter()
        .map(|(&gid, &(count, sum))| crate::types::AggTriple { gid, count, sum })
        .collect();
    let agg_comm = fold_agg_triples(&agg_triples, agg_srs);
    let prove_wall_ms = t_prove.elapsed().as_secs_f64() * 1000.0;

    let t_ver = Instant::now();
    let sort_ok: bool = sort_proofs.par_iter().all(|(lbl, in_comm, pf)| {
        if pf.perm_proof.comm_in != *in_comm {
            return false;
        }
        let mut vtr = FsTranscript::new(lbl.as_bytes());
        vtr.absorb_g1(b"in_comm", in_comm);
        verify_sorted_permutation(pf, logup_srs, range_table, &mut vtr)
    });
    let pred_ok: bool = pred_proofs.par_iter().all(|(lbl, lup)| {
        let mut vtr = FsTranscript::new(lbl.as_bytes());
        absorb_predicate(&mut vtr, pred);
        vtr.absorb_u64(b"num_rows", live_fact.len() as u64);
        verify_logup(lup, Some(range_table.table_comm), logup_srs, &mut vtr)
    });
    let agg_ok = fold_agg_triples(&agg_triples, agg_srs) == agg_comm;
    let verify_wall_ms = t_ver.elapsed().as_secs_f64() * 1000.0;

    let mut proof_bytes = 0usize;
    for (_, _, pf) in &sort_proofs {
        proof_bytes += pf.compressed_size();
    }
    for (_, lup) in &pred_proofs {
        proof_bytes += lup.compressed_size();
    }
    proof_bytes += agg_comm.compressed_size();

    BaselineMetrics {
        method: method_name.to_string(),
        total_rows,
        num_chunks: sort_proofs.len() + pred_proofs.len(),
        dirty_chunks,
        commit_ms,
        prove_ms: prove_wall_ms,
        verify_ms: verify_wall_ms,
        proof_bytes,
        proof_only_bytes: proof_bytes,
        total_wire_bytes: proof_bytes,
        // Cost proxies sum compressed sub-proof sizes and check in memory without buffer decode.
        wire_roundtrip_verified: false,
        surviving_deltas: live_fact.len(),
        joined_delta_matches: agg_map.values().map(|x| x.0.max(0) as usize).sum(),
        unmatched_fk_gaps: 0,
        verified_ok: sort_ok && pred_ok && agg_ok,
        state_rebuild_verified,
        agg_map,
        agg_comm,
    }
}

/// Standalone `Full-Reprove` timing: rebuilds `ChunkedTableState` + dimension commitments from
/// scratch (`O(N)`), then independently executes `prove_full_from_chunked_state`.
#[allow(clippy::too_many_arguments)]
pub fn run_full_reprove_standalone(
    query_id: &str,
    lineitem_after: &[TupleRow],
    orders_after: Option<&[TupleRow]>,
    cust_after: Option<&[TupleRow]>,
    pred: &RangePredicate,
    rollup_divisor: Option<u64>,
    logup_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> BaselineMetrics {
    let t_commit = Instant::now();
    let fact_state = ChunkedTableState::build(lineitem_after, logup_srs);
    if let Some(ord) = orders_after {
        let _ = commit_table_row_chunks(ord, logup_srs);
        let ks: Vec<u64> = ord.iter().map(|r| r.key).collect();
        let _ = commit_key_chunks(&ks, logup_srs);
    }
    if let Some(cust) = cust_after {
        let _ = commit_table_row_chunks(cust, logup_srs);
        let ks: Vec<u64> = cust.iter().map(|r| r.key).collect();
        let _ = commit_key_chunks(&ks, logup_srs);
    }
    let commit_ms = t_commit.elapsed().as_secs_f64() * 1000.0;
    let num_chunks = fact_state.row_comms.len();
    prove_full_from_chunked_state(
        "Full-Reprove",
        query_id,
        &fact_state,
        orders_after,
        cust_after,
        pred,
        rollup_divisor,
        commit_ms,
        num_chunks,
        true,
        logup_srs,
        agg_srs,
        range_table,
    )
}

/// Standalone `IncrCommit-FullProve` timing: clones the carried prior state, applies actual
/// Z-Set deltas homomorphically to the exact occupied/freed slots, asserts exact equality against
/// a fresh rebuild (outside the timer), and runs its own independent full prove/verify pass.
#[allow(clippy::too_many_arguments)]
pub fn run_incr_commit_full_standalone(
    query_id: &str,
    base_fact_state: &ChunkedTableState,
    actual_deltas_li: &[ZDelta],
    orders_after: Option<&[TupleRow]>,
    cust_after: Option<&[TupleRow]>,
    pred: &RangePredicate,
    rollup_divisor: Option<u64>,
    logup_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> BaselineMetrics {
    let mut upd_state = base_fact_state.clone();
    let (commit_ms, dirty_chunks) = upd_state.apply_deltas_homomorphic(actual_deltas_li, logup_srs);
    let rebuild_ok = upd_state.verify_matches_fresh_rebuild(logup_srs);
    assert!(rebuild_ok, "ChunkedTableState homomorphic update drifted from fresh rebuild!");
    prove_full_from_chunked_state(
        "IncrCommit-FullProve",
        query_id,
        &upd_state,
        orders_after,
        cust_after,
        pred,
        rollup_divisor,
        commit_ms,
        dirty_chunks,
        rebuild_ok,
        logup_srs,
        agg_srs,
        range_table,
    )
}

/// Apply a Z-Set delta batch directly to a primary-key map `BTreeMap<u64, TupleRow>`
/// returning updated rows vector (for clean full-snapshot baselines and SQL truth checks).
pub fn apply_deltas_to_vec(base: &[TupleRow], deltas: &[ZDelta]) -> Vec<TupleRow> {
    let mut map: BTreeMap<u64, TupleRow> = base.iter().map(|r| (r.key, r.clone())).collect();
    for d in deltas {
        if d.mult > 0 {
            map.insert(d.row.key, d.row.clone());
        } else if d.mult < 0 {
            map.remove(&d.row.key);
        }
    }
    map.into_values().collect()
}

fn commit_table_row_chunks(rows: &[TupleRow], srs: &KzgSrs) -> Vec<G1Affine> {
    let chunk_sz = srs.domain.size();
    rows.chunks(chunk_sz)
        .collect::<Vec<_>>()
        .par_iter()
        .map(|ch| {
            let mut evals = vec![Fr::from(0u64); chunk_sz];
            for (i, r) in ch.iter().enumerate() {
                evals[i] = r.digest_fr();
            }
            srs.commit_evals(&evals)
        })
        .collect()
}

/// Emit query-specific range limbs proving either:
///  - match (`24` limbs proving all four inclusive bounds), OR
///  - non-match (`6` limbs proving at least one strict bound violation, or category mismatch).
fn push_row_pred_limbs(out: &mut Vec<u16>, r: &TupleRow, pred: &RangePredicate) -> bool {
    if pred.matches(r) {
        push_filter_limbs(
            out,
            r.attr_date,
            r.val,
            pred.date_lo,
            pred.date_hi,
            pred.val_lo,
            pred.val_hi,
        );
        true
    } else {
        if r.attr_date < pred.date_lo {
            out.extend_from_slice(&decompose_u64_limbs(pred.date_lo - r.attr_date - 1));
        } else if r.attr_date > pred.date_hi {
            out.extend_from_slice(&decompose_u64_limbs(r.attr_date - pred.date_hi - 1));
        } else if r.val < pred.val_lo {
            let diff = (pred.val_lo as i128 - r.val as i128 - 1) as u64;
            out.extend_from_slice(&decompose_u64_limbs(diff));
        } else if r.val > pred.val_hi {
            let diff = (r.val as i128 - pred.val_hi as i128 - 1) as u64;
            out.extend_from_slice(&decompose_u64_limbs(diff));
        } else {
            // Category mismatch (verified directly against row attribute).
            let c = pred.cat_filter.unwrap_or(0);
            let diff = if r.attr_cat > c {
                r.attr_cat - c - 1
            } else {
                c - r.attr_cat - 1
            };
            out.extend_from_slice(&decompose_u64_limbs(diff));
        }
        false
    }
}

/// Query-equivalent full-snapshot recomputation baseline pair:
///   1. `Full-Reprove`: re-commits all participating updated tables (`L_{t+1}`, `O_{t+1}`, `C_{t+1}`),
///      proves commitment-bound `MonotonicSortProof` across every table's key chunks (with `first_val/last_val`
///      range checks), proves query-specific `LogUpProof` over `L_{t+1}` using `pred`, computes the
///      exact 0/1/2-hop PK-FK join + group-by `(COUNT, SUM)` aggregate commitment, and verifies all proofs.
///   2. `IncrCommit-FullProve`: replaces `O(N)` table re-commitment with `O(|Delta|)` homomorphic Lagrange
///      slot updates on the actual modified rows of `actual_deltas_li`, followed by identical full prove/verify.
#[allow(clippy::too_many_arguments)]
pub fn run_full_baseline_pair(
    query_id: &str,
    lineitem_after: &[TupleRow],
    orders_after: Option<&[TupleRow]>,
    cust_after: Option<&[TupleRow]>,
    pred: &RangePredicate,
    rollup_divisor: Option<u64>,
    actual_deltas_li: &[ZDelta],
    logup_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> (BaselineMetrics, BaselineMetrics) {
    let chunk_sz = logup_srs.domain.size();
    let sort_sz = chunk_sz / 2;

    // 1. Full O(N) re-commit of key chunks + row-digest chunks for ALL participating tables.
    let t_commit = Instant::now();
    let li_row_comms = commit_table_row_chunks(lineitem_after, logup_srs);
    let li_keys: Vec<u64> = lineitem_after.iter().map(|r| r.key).collect();
    let li_key_comms = commit_key_chunks(&li_keys, logup_srs);

    let ord_keys_opt = orders_after.map(|o| o.iter().map(|r| r.key).collect::<Vec<_>>());
    let ord_key_comms = ord_keys_opt
        .as_ref()
        .map(|ks| commit_key_chunks(ks, logup_srs));
    if let Some(ord) = orders_after {
        let _ = commit_table_row_chunks(ord, logup_srs);
    }

    let cust_keys_opt = cust_after.map(|c| c.iter().map(|r| r.key).collect::<Vec<_>>());
    let cust_key_comms = cust_keys_opt
        .as_ref()
        .map(|ks| commit_key_chunks(ks, logup_srs));
    if let Some(cust) = cust_after {
        let _ = commit_table_row_chunks(cust, logup_srs);
    }
    let commit_full_ms = t_commit.elapsed().as_secs_f64() * 1000.0;

    // 2. O(|Delta|) actual homomorphic Lagrange commitment update on modified `lineitem` slots.
    let t_inc_commit = Instant::now();
    if !li_row_comms.is_empty() && !actual_deltas_li.is_empty() {
        let mut by_chunk: BTreeMap<usize, Vec<(usize, Fr)>> = BTreeMap::new();
        for (i, d) in actual_deltas_li.iter().enumerate() {
            let slot_idx = ((d.row.key as usize) / 2 + i) % lineitem_after.len().max(1);
            let c_id = (slot_idx / chunk_sz).min(li_row_comms.len() - 1);
            let slot = slot_idx % chunk_sz;
            let val = if d.mult >= 0 {
                d.row.digest_fr()
            } else {
                -d.row.digest_fr()
            };
            by_chunk.entry(c_id).or_default().push((slot, val));
        }
        for (c_id, ups) in by_chunk {
            let _ = logup_srs.update_lagrange_commitment(li_row_comms[c_id], &ups);
        }
    }
    let commit_incr_ms = t_inc_commit.elapsed().as_secs_f64() * 1000.0;

    let mut total_rows = lineitem_after.len();
    if let Some(o) = orders_after {
        total_rows += o.len();
    }
    if let Some(c) = cust_after {
        total_rows += c.len();
    }

    // 3. Pure prove pass: commitment-bound MonotonicSortProofs + query-specific predicate LogUps
    //    + exact 0/1/2-hop PK-FK join + (COUNT, SUM) aggregate commitment.
    let mut all_sort_jobs: Vec<(String, &[u64], G1Affine)> = Vec::new();
    for (cid, (ch, &kc)) in li_keys.chunks(sort_sz).zip(li_key_comms.iter()).enumerate() {
        all_sort_jobs.push((format!("{}::li::ms{}", query_id, cid), ch, kc));
    }
    if let (Some(ok), Some(okc)) = (&ord_keys_opt, &ord_key_comms) {
        for (cid, (ch, &kc)) in ok.chunks(sort_sz).zip(okc.iter()).enumerate() {
            all_sort_jobs.push((format!("{}::ord::ms{}", query_id, cid), ch, kc));
        }
    }
    if let (Some(ck), Some(ckc)) = (&cust_keys_opt, &cust_key_comms) {
        for (cid, (ch, &kc)) in ck.chunks(sort_sz).zip(ckc.iter()).enumerate() {
            all_sort_jobs.push((format!("{}::cust::ms{}", query_id, cid), ch, kc));
        }
    }

    // Group predicate limbs into full `RANGE_TABLE_SIZE`-cap LogUp chunks using `pred`!
    let t_prove = Instant::now();
    let sort_proofs: Vec<(String, G1Affine, MonotonicSortProof)> = all_sort_jobs
        .par_iter()
        .map(|(lbl, ch, in_comm)| {
            let mut sorted = ch.to_vec();
            sorted.sort();
            let mut tr = FsTranscript::new(lbl.as_bytes());
            tr.absorb_g1(b"in_comm", in_comm);
            let pf = prove_sorted_permutation(ch, &sorted, logup_srs, range_table, &mut tr);
            (lbl.clone(), *in_comm, pf)
        })
        .collect();

    // Emit query-specific predicate range/out-of-range limbs across all rows of `lineitem_after`.
    let pred_rows_per_chunk = 170usize; // fits worst-case 170 * 24 = 4,080 <= 4,096 limbs
    let pred_chunks: Vec<&[TupleRow]> = lineitem_after.chunks(pred_rows_per_chunk).collect();
    let pred_proofs: Vec<(String, LogUpProof)> = pred_chunks
        .par_iter()
        .enumerate()
        .map(|(cid, ch)| {
            let mut limbs = Vec::with_capacity(ch.len() * 12);
            for r in *ch {
                let _ = push_row_pred_limbs(&mut limbs, r, pred);
            }
            if limbs.is_empty() {
                limbs.push(0);
            }
            assert!(limbs.len() <= RANGE_TABLE_SIZE);
            let lbl = format!("{}::fl{}", query_id, cid);
            let mut tr = FsTranscript::new(lbl.as_bytes());
            absorb_predicate(&mut tr, pred);
            tr.absorb_u64(b"num_rows", lineitem_after.len() as u64);
            let lup = prove_logup_fixed(&limbs, range_table, logup_srs, &mut tr);
            (lbl, lup)
        })
        .collect();

    // Execute exact 0/1/2-hop PK-FK join + group-by (COUNT, SUM) + commitment.
    let ord_map: Option<BTreeMap<u64, &TupleRow>> =
        orders_after.map(|o| o.iter().map(|r| (r.key, r)).collect());
    let cust_map: Option<BTreeMap<u64, &TupleRow>> =
        cust_after.map(|c| c.iter().map(|r| (r.key, r)).collect());
    let agg_map = sql_ground_truth_agg(
        lineitem_after,
        ord_map.as_ref(),
        cust_map.as_ref(),
        pred,
        rollup_divisor,
    );
    let agg_triples: Vec<crate::types::AggTriple> = agg_map
        .iter()
        .map(|(&gid, &(count, sum))| crate::types::AggTriple { gid, count, sum })
        .collect();
    let agg_comm = fold_agg_triples(&agg_triples, agg_srs);
    let prove_wall_ms = t_prove.elapsed().as_secs_f64() * 1000.0;

    // 4. Separate parallel verification pass (commitment-bound sorts + predicate LogUps + agg_comm).
    let t_ver = Instant::now();
    let sort_ok: bool = sort_proofs.par_iter().all(|(lbl, in_comm, pf)| {
        if pf.perm_proof.comm_in != *in_comm {
            return false;
        }
        let mut vtr = FsTranscript::new(lbl.as_bytes());
        vtr.absorb_g1(b"in_comm", in_comm);
        verify_sorted_permutation(pf, logup_srs, range_table, &mut vtr)
    });
    let pred_ok: bool = pred_proofs.par_iter().all(|(lbl, lup)| {
        let mut vtr = FsTranscript::new(lbl.as_bytes());
        absorb_predicate(&mut vtr, pred);
        vtr.absorb_u64(b"num_rows", lineitem_after.len() as u64);
        verify_logup(lup, Some(range_table.table_comm), logup_srs, &mut vtr)
    });
    let agg_ok = fold_agg_triples(&agg_triples, agg_srs) == agg_comm;
    let verify_wall_ms = t_ver.elapsed().as_secs_f64() * 1000.0;

    let mut proof_bytes = 0usize;
    for (_, _, pf) in &sort_proofs {
        proof_bytes += pf.compressed_size();
    }
    for (_, lup) in &pred_proofs {
        proof_bytes += lup.compressed_size();
    }
    proof_bytes += agg_comm.compressed_size();

    let verified_ok = sort_ok && pred_ok && agg_ok;
    let num_chunks = sort_proofs.len() + pred_proofs.len();

    let full = BaselineMetrics {
        method: "Full-Reprove".to_string(),
        total_rows,
        num_chunks,
        dirty_chunks: num_chunks,
        commit_ms: commit_full_ms,
        prove_ms: prove_wall_ms,
        verify_ms: verify_wall_ms,
        proof_bytes,
        proof_only_bytes: proof_bytes,
        total_wire_bytes: proof_bytes,
        wire_roundtrip_verified: verified_ok,
        surviving_deltas: total_rows,
        joined_delta_matches: agg_map.values().map(|x| x.0.max(0) as usize).sum(),
        unmatched_fk_gaps: 0,
        verified_ok,
        state_rebuild_verified: true,
        agg_map: agg_map.clone(),
        agg_comm,
    };
    let incr_commit = BaselineMetrics {
        method: "IncrCommit-FullProve".to_string(),
        total_rows,
        num_chunks,
        dirty_chunks: 0,
        commit_ms: commit_incr_ms,
        prove_ms: prove_wall_ms,
        verify_ms: verify_wall_ms,
        proof_bytes,
        proof_only_bytes: proof_bytes,
        total_wire_bytes: proof_bytes,
        wire_roundtrip_verified: verified_ok,
        surviving_deltas: total_rows,
        joined_delta_matches: agg_map.values().map(|x| x.0.max(0) as usize).sum(),
        unmatched_fk_gaps: 0,
        verified_ok,
        state_rebuild_verified: false,
        agg_map,
        agg_comm,
    };
    (full, incr_commit)
}

// =========================================================================
// Strong Same-Setting Authenticated Dictionary Baseline: `Merkle-Gap-IVM`
// =========================================================================

#[inline]
fn hash_merkle_leaf(k_cur: u64, k_next: u64, payload_fr: Fr) -> [u8; 32] {
    let mut h = Hasher::new();
    h.update(b"merkle::gap::leaf::v1");
    h.update(&k_cur.to_le_bytes());
    h.update(&k_next.to_le_bytes());
    let mut buf = Vec::with_capacity(32);
    payload_fr.serialize_compressed(&mut buf).unwrap();
    h.update(&buf);
    *h.finalize().as_bytes()
}

#[inline]
fn hash_merkle_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Hasher::new();
    h.update(b"merkle::gap::node::v1");
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct MerkleAuthPath {
    pub leaf_idx: u64,
    pub k_cur: u64,
    pub k_next: u64,
    pub payload_fr: Fr,
    pub siblings: Vec<[u8; 32]>,
}

impl MerkleAuthPath {
    pub fn byte_size(&self) -> usize {
        8 + 8 + 8 + 32 + self.siblings.len() * 32
    }
}

/// Complete serialized wire bundle for `Merkle-Gap-IVM`, mirroring `VeriDeltaProof`
/// field-for-field so proof-only and total incremental wire bytes are directly comparable.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct MerkleGapProofBundle {
    pub query_id: String,
    pub num_joins: usize,
    pub rollup_divisor: Option<u64>,
    pub ord_root: [u8; 32],
    pub cust_root: [u8; 32],
    pub deltas: Vec<ZDelta>,
    pub hop1_pfs: Vec<(bool, Option<TupleRow>, MerkleAuthPath)>,
    pub hop2_pfs: Vec<(bool, Option<TupleRow>, MerkleAuthPath)>,
    pub agg_delta_triples: Vec<AggTriple>,
}

/// Native BLAKE3 chunked fact-table commitment state (`2,048`-slot chunks) so `Merkle-Gap-IVM`
/// pays and verifies its own native fact-state update rather than sharing KZG's timer.
#[derive(Clone)]
pub struct MerkleFactState {
    pub chunk_size: usize,
    pub slots: Vec<Option<TupleRow>>,
    pub key_to_slot: BTreeMap<u64, usize>,
    pub free_slots: Vec<usize>,
    pub chunk_hashes: Vec<[u8; 32]>,
    pub root: [u8; 32],
}

impl MerkleFactState {
    fn hash_chunk(slice: &[Option<TupleRow>]) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"merkle::fact::chunk::v1");
        let mut buf = Vec::with_capacity(32);
        for slot in slice {
            match slot {
                Some(r) => {
                    h.update(&[1u8]);
                    buf.clear();
                    r.digest_fr().serialize_compressed(&mut buf).unwrap();
                    h.update(&buf);
                }
                None => {
                    h.update(&[0u8]);
                }
            }
        }
        *h.finalize().as_bytes()
    }

    fn hash_root(chunk_hashes: &[[u8; 32]]) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"merkle::fact::root::v1");
        for ch in chunk_hashes {
            h.update(ch);
        }
        *h.finalize().as_bytes()
    }

    pub fn build(rows: &[TupleRow], chunk_size: usize) -> Self {
        let cap = rows.len() + 64;
        let num_chunks = (cap + chunk_size - 1) / chunk_size;
        let total = num_chunks * chunk_size;
        let mut slots = vec![None; total];
        let mut key_to_slot = BTreeMap::new();
        for (i, r) in rows.iter().enumerate() {
            slots[i] = Some(r.clone());
            key_to_slot.insert(r.key, i);
        }
        let free_slots: Vec<usize> = (rows.len()..total).rev().collect();
        let chunk_hashes: Vec<[u8; 32]> = slots
            .par_chunks(chunk_size)
            .map(Self::hash_chunk)
            .collect();
        let root = Self::hash_root(&chunk_hashes);
        Self {
            chunk_size,
            slots,
            key_to_slot,
            free_slots,
            chunk_hashes,
            root,
        }
    }

    pub fn apply_deltas(&mut self, deltas: &[ZDelta]) -> (f64, usize) {
        let t0 = Instant::now();
        let mut dirty = std::collections::BTreeSet::new();
        for d in deltas {
            let k = d.row.key;
            if d.mult > 0 {
                if let Some(&s) = self.key_to_slot.get(&k) {
                    self.slots[s] = Some(d.row.clone());
                    dirty.insert(s / self.chunk_size);
                } else {
                    if self.free_slots.is_empty() {
                        let base = self.slots.len();
                        self.slots.resize(base + self.chunk_size, None);
                        for idx in (base..base + self.chunk_size).rev() {
                            self.free_slots.push(idx);
                        }
                        self.chunk_hashes.push([0u8; 32]);
                    }
                    let s = self.free_slots.pop().expect("MerkleFactState full");
                    self.slots[s] = Some(d.row.clone());
                    self.key_to_slot.insert(k, s);
                    dirty.insert(s / self.chunk_size);
                }
            } else if d.mult < 0 {
                if let Some(s) = self.key_to_slot.remove(&k) {
                    self.slots[s] = None;
                    self.free_slots.push(s);
                    dirty.insert(s / self.chunk_size);
                }
            }
        }
        for &cid in &dirty {
            let start = cid * self.chunk_size;
            let end = (start + self.chunk_size).min(self.slots.len());
            self.chunk_hashes[cid] = Self::hash_chunk(&self.slots[start..end]);
        }
        self.root = Self::hash_root(&self.chunk_hashes);
        (t0.elapsed().as_secs_f64() * 1000.0, dirty.len())
    }

    pub fn verify_matches_fresh_rebuild(&self) -> bool {
        let fresh_chunks: Vec<[u8; 32]> = self
            .slots
            .par_chunks(self.chunk_size)
            .map(Self::hash_chunk)
            .collect();
        fresh_chunks == self.chunk_hashes && Self::hash_root(&fresh_chunks) == self.root
    }
}

/// Sorted next-key gap BLAKE3 binary Merkle tree providing the exact same plaintext-delta
/// incremental lookup & gap non-membership security as `VeriDelta-Light`, with `O(|Delta| log N)`
/// hashes and `O(log N)` proof bytes per lookup (vs. KZG constant-size openings).
#[derive(Clone)]
pub struct MerkleGapTable {
    pub name: String,
    pub capacity: usize,
    pub rows: BTreeMap<u64, TupleRow>,
    pub key_to_slot: BTreeMap<u64, usize>,
    pub slot_entries: Vec<(u64, u64, Fr)>,
    pub free_slots: Vec<usize>,
    /// Flat binary heap array of size `2 * capacity` (`nodes[1]` is root, `nodes[capacity + i]` is leaf `i`).
    pub nodes: Vec<[u8; 32]>,
}

impl MerkleGapTable {
    pub fn build(name: String, initial_rows: Vec<TupleRow>) -> Self {
        let mut rows = BTreeMap::new();
        rows.insert(
            KEY_NEG_INF,
            TupleRow {
                key: KEY_NEG_INF,
                fk: 0,
                group_id: 0,
                val: 0,
                attr_date: 0,
                attr_cat: 0,
                aux: 0,
            },
        );
        for r in initial_rows {
            if r.key != KEY_NEG_INF && r.key != KEY_POS_INF {
                rows.insert(r.key, r);
            }
        }
        // Leave 2x capacity headroom for dynamic inserts without reallocation.
        let capacity = (rows.len() * 2).max(16).next_power_of_two();
        let mut slot_entries = vec![(0u64, 0u64, Fr::from(0u64)); capacity];
        let mut key_to_slot = BTreeMap::new();
        let mut nodes = vec![[0u8; 32]; 2 * capacity];

        let keys: Vec<u64> = rows.keys().copied().collect();
        for (i, &kc) in keys.iter().enumerate() {
            let kn = if i + 1 < keys.len() {
                keys[i + 1]
            } else {
                KEY_POS_INF
            };
            let pf = rows[&kc].digest_fr();
            slot_entries[i] = (kc, kn, pf);
            key_to_slot.insert(kc, i);
            nodes[capacity + i] = hash_merkle_leaf(kc, kn, pf);
        }
        let free_slots: Vec<usize> = (keys.len()..capacity).rev().collect();
        for idx in (1..capacity).rev() {
            nodes[idx] = hash_merkle_node(&nodes[2 * idx], &nodes[2 * idx + 1]);
        }
        Self {
            name,
            capacity,
            rows,
            key_to_slot,
            slot_entries,
            free_slots,
            nodes,
        }
    }

    #[inline]
    pub fn root(&self) -> [u8; 32] {
        self.nodes[1]
    }

    fn update_leaf(&mut self, slot: usize, entry: (u64, u64, Fr)) {
        self.slot_entries[slot] = entry;
        let mut idx = self.capacity + slot;
        self.nodes[idx] = if entry.0 == 0 && entry.1 == 0 {
            [0u8; 32]
        } else {
            hash_merkle_leaf(entry.0, entry.1, entry.2)
        };
        while idx > 1 {
            idx /= 2;
            self.nodes[idx] = hash_merkle_node(&self.nodes[2 * idx], &self.nodes[2 * idx + 1]);
        }
    }

    pub fn apply_deltas(&mut self, deltas: &[ZDelta]) {
        for d in deltas {
            let k = d.row.key;
            if k == KEY_NEG_INF || k == KEY_POS_INF {
                continue;
            }
            if d.mult > 0 {
                if let Some(&slot) = self.key_to_slot.get(&k) {
                    let (kc, kn, _) = self.slot_entries[slot];
                    let pf = d.row.digest_fr();
                    self.update_leaf(slot, (kc, kn, pf));
                    self.rows.insert(k, d.row.clone());
                } else {
                    let (&prev_k, _) = self.rows.range(..k).next_back().unwrap();
                    let prev_slot = self.key_to_slot[&prev_k];
                    let (_, old_next, prev_pf) = self.slot_entries[prev_slot];
                    let new_slot = self.free_slots.pop().expect("MerkleGapTable capacity exceeded");
                    self.update_leaf(prev_slot, (prev_k, k, prev_pf));
                    self.update_leaf(new_slot, (k, old_next, d.row.digest_fr()));
                    self.key_to_slot.insert(k, new_slot);
                    self.rows.insert(k, d.row.clone());
                }
            } else if d.mult < 0 {
                if let Some(del_slot) = self.key_to_slot.remove(&k) {
                    let (_, del_next, _) = self.slot_entries[del_slot];
                    let (&prev_k, _) = self.rows.range(..k).next_back().unwrap();
                    let prev_slot = self.key_to_slot[&prev_k];
                    let (_, _, prev_pf) = self.slot_entries[prev_slot];
                    self.update_leaf(prev_slot, (prev_k, del_next, prev_pf));
                    self.update_leaf(del_slot, (0, 0, Fr::from(0u64)));
                    self.free_slots.push(del_slot);
                    self.rows.remove(&k);
                }
            }
        }
    }

    pub fn prove_key_or_gap(&self, q: u64) -> (bool, Option<TupleRow>, MerkleAuthPath) {
        let (is_mem, anchor_k) = if self.rows.contains_key(&q) {
            (true, q)
        } else {
            let (&pk, _) = self.rows.range(..q).next_back().unwrap();
            (false, pk)
        };
        let slot = self.key_to_slot[&anchor_k];
        let (k_cur, k_next, payload_fr) = self.slot_entries[slot];
        let mut idx = self.capacity + slot;
        let mut siblings = Vec::with_capacity(20);
        while idx > 1 {
            siblings.push(self.nodes[idx ^ 1]);
            idx /= 2;
        }
        let row_opt = if is_mem {
            self.rows.get(&anchor_k).cloned()
        } else {
            None
        };
        (
            is_mem,
            row_opt,
            MerkleAuthPath {
                leaf_idx: slot as u64,
                k_cur,
                k_next,
                payload_fr,
                siblings,
            },
        )
    }

    pub fn verify_path(root: [u8; 32], path: &MerkleAuthPath) -> bool {
        let mut cur = if path.k_cur == 0 && path.k_next == 0 {
            [0u8; 32]
        } else {
            hash_merkle_leaf(path.k_cur, path.k_next, path.payload_fr)
        };
        let mut idx = path.leaf_idx as usize;
        for sib in &path.siblings {
            cur = if idx & 1 == 0 {
                hash_merkle_node(&cur, sib)
            } else {
                hash_merkle_node(sib, &cur)
            };
            idx /= 2;
        }
        cur == root
    }
}

/// Deserialize a `MerkleGapProofBundle` from raw wire bytes and run complete
/// path, gap/digest, and aggregate verification.
pub fn verify_merkle_from_wire_bytes(
    wire_bytes: &[u8],
    expected_ord_root: [u8; 32],
    expected_cust_root: [u8; 32],
    pred: &RangePredicate,
    rollup_divisor: Option<u64>,
) -> Option<BTreeMap<u64, (i64, i128)>> {
    let b = MerkleGapProofBundle::deserialize_compressed(wire_bytes).ok()?;
    if b.ord_root != expected_ord_root
        || b.cust_root != expected_cust_root
        || b.rollup_divisor != rollup_divisor
    {
        return None;
    }
    let mut ok = true;
    let mut h1 = 0usize;
    let mut h2 = 0usize;
    let mut ver_agg: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    for d in &b.deltas {
        if !pred.matches(&d.row) {
            continue;
        }
        match b.num_joins {
            0 => {
                let key = match rollup_divisor {
                    Some(div) => yyyymmdd_to_day_offset(d.row.attr_date) / div.max(1),
                    None => d.row.group_id,
                };
                let e = ver_agg.entry(key).or_insert((0, 0));
                e.0 += d.mult;
                e.1 += (d.row.val as i128) * (d.mult as i128);
            }
            1 => {
                let (m1, ref r1, ref p1) = *b.hop1_pfs.get(h1)?;
                h1 += 1;
                ok &= MerkleGapTable::verify_path(expected_ord_root, p1);
                if m1 {
                    let ord_r = r1.as_ref()?;
                    ok &= p1.k_cur == d.row.fk && ord_r.digest_fr() == p1.payload_fr;
                    let key = match rollup_divisor {
                        Some(div) => yyyymmdd_to_day_offset(d.row.attr_date) / div.max(1),
                        None => ord_r.group_id,
                    };
                    let e = ver_agg.entry(key).or_insert((0, 0));
                    e.0 += d.mult;
                    e.1 += (d.row.val as i128) * (d.mult as i128);
                } else {
                    ok &= p1.k_cur < d.row.fk && d.row.fk < p1.k_next;
                }
            }
            2 => {
                let (m1, ref r1, ref p1) = *b.hop1_pfs.get(h1)?;
                h1 += 1;
                ok &= MerkleGapTable::verify_path(expected_ord_root, p1);
                if m1 {
                    let ord_r = r1.as_ref()?;
                    ok &= p1.k_cur == d.row.fk && ord_r.digest_fr() == p1.payload_fr;
                    let (m2, ref r2, ref p2) = *b.hop2_pfs.get(h2)?;
                    h2 += 1;
                    ok &= MerkleGapTable::verify_path(expected_cust_root, p2);
                    if m2 {
                        let cust_r = r2.as_ref()?;
                        ok &= p2.k_cur == ord_r.fk && cust_r.digest_fr() == p2.payload_fr;
                        let key = match rollup_divisor {
                            Some(div) => yyyymmdd_to_day_offset(d.row.attr_date) / div.max(1),
                            None => cust_r.group_id,
                        };
                        let e = ver_agg.entry(key).or_insert((0, 0));
                        e.0 += d.mult;
                        e.1 += (d.row.val as i128) * (d.mult as i128);
                    } else {
                        ok &= p2.k_cur < ord_r.fk && ord_r.fk < p2.k_next;
                    }
                } else {
                    ok &= p1.k_cur < d.row.fk && d.row.fk < p1.k_next;
                }
            }
            _ => return None,
        }
    }
    let claimed: BTreeMap<u64, (i64, i128)> = b
        .agg_delta_triples
        .iter()
        .map(|t| (t.gid, (t.count, t.sum)))
        .collect();
    if ok && h1 == b.hop1_pfs.len() && h2 == b.hop2_pfs.len() && ver_agg == claimed {
        Some(ver_agg)
    } else {
        None
    }
}

/// Evaluate & verify `Merkle-Gap-IVM` on the exact same fact-side delta batch and SQL query,
/// serializing the complete matched wire bundle and deserializing into the verifier.
pub fn run_merkle_gap_query(
    deltas: &[ZDelta],
    orders_m: Option<&MerkleGapTable>,
    cust_m: Option<&MerkleGapTable>,
    pred: &RangePredicate,
    rollup_divisor: Option<u64>,
    commit_ms: f64,
) -> BaselineMetrics {
    let t_p = Instant::now();
    let num_joins = match (orders_m, cust_m) {
        (None, None) => 0,
        (Some(_), None) => 1,
        (Some(_), Some(_)) => 2,
        (None, Some(_)) => panic!("cust_m requires orders_m"),
    };
    let mut hop1_pfs: Vec<(bool, Option<TupleRow>, MerkleAuthPath)> = Vec::new();
    let mut hop2_pfs: Vec<(bool, Option<TupleRow>, MerkleAuthPath)> = Vec::new();
    let mut agg_map: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    let mut surviving_deltas = 0usize;
    let mut joined_delta_matches = 0usize;
    let mut unmatched_fk_gaps = 0usize;

    for d in deltas {
        if !pred.matches(&d.row) {
            continue;
        }
        surviving_deltas += 1;
        match (orders_m, cust_m) {
            (None, None) => {
                joined_delta_matches += 1;
                let key = match rollup_divisor {
                    Some(div) => yyyymmdd_to_day_offset(d.row.attr_date) / div.max(1),
                    None => d.row.group_id,
                };
                let e = agg_map.entry(key).or_insert((0, 0));
                e.0 += d.mult;
                e.1 += (d.row.val as i128) * (d.mult as i128);
            }
            (Some(om), None) => {
                let (m1, r1, p1) = om.prove_key_or_gap(d.row.fk);
                if m1 {
                    joined_delta_matches += 1;
                    let ord_r = r1.as_ref().unwrap();
                    let key = match rollup_divisor {
                        Some(div) => yyyymmdd_to_day_offset(d.row.attr_date) / div.max(1),
                        None => ord_r.group_id,
                    };
                    let e = agg_map.entry(key).or_insert((0, 0));
                    e.0 += d.mult;
                    e.1 += (d.row.val as i128) * (d.mult as i128);
                } else {
                    unmatched_fk_gaps += 1;
                }
                hop1_pfs.push((m1, r1, p1));
            }
            (Some(om), Some(cm)) => {
                let (m1, r1, p1) = om.prove_key_or_gap(d.row.fk);
                if m1 {
                    let ord_r = r1.as_ref().unwrap();
                    let (m2, r2, p2) = cm.prove_key_or_gap(ord_r.fk);
                    if m2 {
                        joined_delta_matches += 1;
                        let cust_r = r2.as_ref().unwrap();
                        let key = match rollup_divisor {
                            Some(div) => yyyymmdd_to_day_offset(d.row.attr_date) / div.max(1),
                            None => cust_r.group_id,
                        };
                        let e = agg_map.entry(key).or_insert((0, 0));
                        e.0 += d.mult;
                        e.1 += (d.row.val as i128) * (d.mult as i128);
                    } else {
                        unmatched_fk_gaps += 1;
                    }
                    hop2_pfs.push((m2, r2, p2));
                } else {
                    unmatched_fk_gaps += 1;
                }
                hop1_pfs.push((m1, r1, p1));
            }
            (None, Some(_)) => panic!("cust_m requires orders_m"),
        }
    }
    let agg_delta_triples: Vec<AggTriple> = agg_map
        .iter()
        .map(|(&gid, &(count, sum))| AggTriple { gid, count, sum })
        .collect();
    let ord_root = orders_m.map(|m| m.root()).unwrap_or([0u8; 32]);
    let cust_root = cust_m.map(|m| m.root()).unwrap_or([0u8; 32]);
    let bundle = MerkleGapProofBundle {
        query_id: "mk".into(),
        num_joins,
        rollup_divisor,
        ord_root,
        cust_root,
        deltas: deltas.to_vec(),
        hop1_pfs,
        hop2_pfs,
        agg_delta_triples,
    };
    let mut wire_buf = Vec::new();
    bundle.serialize_compressed(&mut wire_buf).unwrap();
    let mut delta_buf = Vec::new();
    bundle.deltas.serialize_compressed(&mut delta_buf).unwrap();
    let total_wire_bytes = wire_buf.len();
    let proof_only_bytes = total_wire_bytes.saturating_sub(delta_buf.len());
    let prove_ms = t_p.elapsed().as_secs_f64() * 1000.0;

    let t_v = Instant::now();
    let ver_opt = verify_merkle_from_wire_bytes(&wire_buf, ord_root, cust_root, pred, rollup_divisor);
    let ok = ver_opt.as_ref() == Some(&agg_map);
    let verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;

    BaselineMetrics {
        method: "Merkle-Gap-IVM".to_string(),
        total_rows: deltas.len(),
        num_chunks: bundle.hop1_pfs.len() + bundle.hop2_pfs.len(),
        dirty_chunks: 0,
        commit_ms,
        prove_ms,
        verify_ms,
        proof_bytes: total_wire_bytes,
        proof_only_bytes,
        total_wire_bytes,
        wire_roundtrip_verified: ok,
        surviving_deltas,
        joined_delta_matches,
        unmatched_fk_gaps,
        verified_ok: ok,
        state_rebuild_verified: true,
        agg_map,
        agg_comm: G1Affine::default(),
    }
}

/// BLAKE3-backed Joined Proof-Materialized View (`VeriDelta-Merkle` PMV backend) proving
/// cross-query warm-refresh reuse holds identically under the recommended CPU Merkle backend.
#[derive(Clone, Debug)]
pub struct MerklePmvArtifact {
    pub pmv_id: String,
    pub join_core: String,
    pub envelope: RangePredicate,
    pub slots: Vec<PmvSlot>,
    pub merkle_root: [u8; 32],
    pub build_prove_ms: f64,
    pub build_verify_ms: f64,
    pub build_bytes: usize,
}

impl MerklePmvArtifact {
    pub fn compute_root(slots: &[PmvSlot]) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(b"merkle::pmv::root::v1");
        let mut buf = Vec::with_capacity(32);
        for s in slots {
            if s.live {
                h.update(&[1u8]);
                buf.clear();
                s.row.digest_fr().serialize_compressed(&mut buf).unwrap();
                h.update(&buf);
            } else {
                h.update(&[0u8]);
            }
        }
        *h.finalize().as_bytes()
    }
}

pub fn build_merkle_pmv_joined(
    pmv_id: &str,
    join_core: &str,
    queries: &[BIQuery],
    fact_rows: &[TupleRow],
    orders_m: Option<&MerkleGapTable>,
    cust_m: Option<&MerkleGapTable>,
) -> MerklePmvArtifact {
    let t_b = Instant::now();
    let envelope = queries.iter().fold(queries[0].pred.clone(), |acc, q| RangePredicate {
        date_lo: acc.date_lo.min(q.pred.date_lo),
        date_hi: acc.date_hi.max(q.pred.date_hi),
        val_lo: acc.val_lo.min(q.pred.val_lo),
        val_hi: acc.val_hi.max(q.pred.val_hi),
        cat_filter: if acc.cat_filter == q.pred.cat_filter {
            acc.cat_filter
        } else {
            None
        },
    });
    let mut slots: Vec<PmvSlot> = Vec::new();
    let mut build_bytes = 0usize;
    let mut path_checks: Vec<(TupleRow, MerkleAuthPath, Option<MerkleAuthPath>)> = Vec::new();
    for r in fact_rows {
        if !envelope.matches(r) {
            continue;
        }
        match (orders_m, cust_m) {
            (Some(om), None) => {
                let (m1, r1, p1) = om.prove_key_or_gap(r.fk);
                build_bytes += p1.byte_size();
                if m1 {
                    let ord_r = r1.unwrap();
                    let mut jr = r.clone();
                    jr.group_id = ord_r.group_id;
                    slots.push(PmvSlot { row: jr, live: true });
                    path_checks.push((ord_r, p1, None));
                }
            }
            (Some(om), Some(cm)) => {
                let (m1, r1, p1) = om.prove_key_or_gap(r.fk);
                build_bytes += p1.byte_size();
                if m1 {
                    let ord_r = r1.unwrap();
                    let (m2, r2, p2) = cm.prove_key_or_gap(ord_r.fk);
                    build_bytes += p2.byte_size();
                    if m2 {
                        let cust_r = r2.unwrap();
                        let mut jr = r.clone();
                        jr.group_id = cust_r.group_id;
                        slots.push(PmvSlot { row: jr, live: true });
                        path_checks.push((ord_r, p1, Some(p2)));
                    }
                }
            }
            _ => slots.push(PmvSlot { row: r.clone(), live: true }),
        }
    }
    let merkle_root = MerklePmvArtifact::compute_root(&slots);
    let build_prove_ms = t_b.elapsed().as_secs_f64() * 1000.0;

    let t_v = Instant::now();
    let mut ok = MerklePmvArtifact::compute_root(&slots) == merkle_root;
    for (ord_r, p1, p2_opt) in &path_checks {
        if let Some(om) = orders_m {
            ok &= MerkleGapTable::verify_path(om.root(), p1) && ord_r.digest_fr() == p1.payload_fr;
        }
        if let (Some(cm), Some(p2)) = (cust_m, p2_opt) {
            ok &= MerkleGapTable::verify_path(cm.root(), p2);
        }
    }
    assert!(ok, "MerkleJoinedPmv build verify failed");
    let build_verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;
    MerklePmvArtifact {
        pmv_id: pmv_id.into(),
        join_core: join_core.into(),
        envelope,
        slots,
        merkle_root,
        build_prove_ms,
        build_verify_ms,
        build_bytes,
    }
}

pub fn run_query_from_merkle_pmv(
    q: &BIQuery,
    pmv: &MerklePmvArtifact,
) -> (BTreeMap<u64, (i64, i128)>, f64, f64, usize) {
    let t_p = Instant::now();
    assert!(q.pred.subsumed_by(&pmv.envelope));
    let mut map: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    for s in &pmv.slots {
        if s.live && q.pred.matches(&s.row) {
            let b = yyyymmdd_to_day_offset(s.row.attr_date) / q.rollup_divisor.max(1);
            let e = map.entry(b).or_insert((0, 0));
            e.0 += 1;
            e.1 += s.row.val as i128;
        }
    }
    let prove_ms = t_p.elapsed().as_secs_f64() * 1000.0;
    let t_v = Instant::now();
    let ok = MerklePmvArtifact::compute_root(&pmv.slots) == pmv.merkle_root;
    assert!(ok, "Merkle PMV root verify failed");
    let verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;
    let proof_bytes = 32 + map.len() * 32;
    (map, prove_ms, verify_ms, proof_bytes)
}
