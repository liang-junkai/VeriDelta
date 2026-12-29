use ark_bn254::{Fr, G1Affine};
use ark_ff::Zero;
use ark_poly::EvaluationDomain;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::time::Instant;

use crate::commit::{DynamicTable, KzgSrs};
use crate::lookup::{
    prove_logup_fixed, push_filter_limbs, verify_logup, FixedRangeTable, LogUpProof,
    ROWS_PER_FILTER_CHUNK,
};
use crate::prover::{absorb_predicate, prove_incremental_query};
use crate::types::{
    yyyymmdd_to_day_offset, AggTriple, FsTranscript, RangePredicate, TupleRow, ZDelta,
};

#[derive(Clone, Debug)]
pub struct BIQuery {
    pub id: String,
    pub join_core: String,
    pub pred: RangePredicate,
    pub rollup_divisor: u64,
}

/// Explicit liveness flag avoids sentinel collisions with legitimate negative SQL values.
#[derive(Clone, Debug, PartialEq, Eq, CanonicalSerialize, CanonicalDeserialize)]
pub struct PmvSlot {
    pub row: TupleRow,
    pub live: bool,
}

#[derive(Clone, Debug)]
pub struct PmvArtifact {
    pub pmv_id: String,
    pub join_core: String,
    pub envelope: RangePredicate,
    pub slots: Vec<PmvSlot>,
    pub view_comms: Vec<G1Affine>,
    pub build_logups: Vec<LogUpProof>,
    pub build_prove_ms: f64,
    pub build_verify_ms: f64,
    pub build_bytes: usize,
}

impl PmvArtifact {
    pub fn live_row_count(&self) -> usize {
        self.slots.iter().filter(|s| s.live).count()
    }
}

#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct PmvReuseProof {
    pub query_id: String,
    pub pmv_id: String,
    pub pmv_comms: Vec<G1Affine>,
    pub num_pmv_slots: usize,
    pub num_matched_rows: usize,
    pub subsumption_logup: LogUpProof,
    pub matched_logups: Vec<LogUpProof>,
    pub rollup_pairs: Vec<AggTriple>,
    pub rollup_comm: G1Affine,
}

impl PmvReuseProof {
    pub fn rollup_map(&self) -> BTreeMap<u64, (i64, i128)> {
        self.rollup_pairs
            .iter()
            .map(|t| (t.gid, (t.count, t.sum)))
            .collect()
    }
}

fn limbs_to_comm(limbs: &[u16], srs: &KzgSrs) -> G1Affine {
    let n = srs.domain.size();
    let mut evals = vec![Fr::zero(); n];
    for (i, &l) in limbs.iter().enumerate() {
        evals[i] = Fr::from(l as u64);
    }
    srs.commit_evals(&evals)
}

fn subsumption_limbs(query_pred: &RangePredicate, pmv_env: &RangePredicate) -> Vec<u16> {
    let mut out = Vec::with_capacity(24);
    let dl = query_pred.date_lo - pmv_env.date_lo;
    let dh = pmv_env.date_hi - query_pred.date_hi;
    let vl = (query_pred.val_lo as i128 - pmv_env.val_lo as i128) as u64;
    let vh = (pmv_env.val_hi as i128 - query_pred.val_hi as i128) as u64;
    for v in [dl, dh, vl, vh] {
        out.extend_from_slice(&crate::lookup::decompose_u64_limbs(v));
    }
    out
}

/// Deterministic chunked KZG commitment over `PmvSlot`s: live slots commit `row.digest_fr()`,
/// tombstones (`!live`) commit `Fr::zero()`, matching homomorphic deletion updates identically.
pub fn compute_pmv_comms(slots: &[PmvSlot], srs: &KzgSrs) -> Vec<G1Affine> {
    let cap = srs.domain.size();
    if slots.is_empty() {
        return vec![srs.commit_evals(&vec![Fr::zero(); cap])];
    }
    slots
        .chunks(cap)
        .collect::<Vec<_>>()
        .par_iter()
        .map(|ch| {
            let mut evals = vec![Fr::zero(); cap];
            for (i, s) in ch.iter().enumerate() {
                if s.live {
                    evals[i] = s.row.digest_fr();
                }
            }
            srs.commit_evals(&evals)
        })
        .collect()
}

fn fold_rollup_comm(rollup_pairs: &[AggTriple], srs: &KzgSrs) -> G1Affine {
    let cap = srs.domain.size();
    let mut slots: BTreeMap<usize, Fr> = BTreeMap::new();
    for t in rollup_pairs {
        *slots.entry(((t.gid as usize) * 2) % cap).or_insert(Fr::zero()) += Fr::from(t.count.max(0) as u64);
        let ds_fr = if t.sum >= 0 {
            Fr::from(t.sum as u128)
        } else {
            -Fr::from((-t.sum) as u128)
        };
        *slots.entry(((t.gid as usize) * 2 + 1) % cap).or_insert(Fr::zero()) += ds_fr;
    }
    let updates: Vec<(usize, Fr)> = slots.into_iter().collect();
    srs.update_lagrange_commitment(G1Affine::default(), &updates)
}

/// Build a committed PMV over a real 0-, 1- (`lineitem ⋈ orders`), or 2-join
/// (`lineitem ⋈ orders ⋈ customer`) relational core with envelope filtering, join verification,
/// and separated wall-clock prove/verify timers.
#[allow(clippy::too_many_arguments)]
pub fn build_pmv_joined(
    pmv_id: &str,
    join_core: &str,
    queries: &[BIQuery],
    lineitem: &[TupleRow],
    orders_tbl: Option<&DynamicTable>,
    orders_rc: Option<&[Fr]>,
    cust_tbl: Option<&DynamicTable>,
    cust_rc: Option<&[Fr]>,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> PmvArtifact {
    let t_build = Instant::now();
    let preds: Vec<RangePredicate> = queries.iter().map(|q| q.pred.clone()).collect();
    let envelope = RangePredicate::union_envelope(&preds);

    // 1. Filter candidate fact rows inside envelope (included in `build_prove_ms`!).
    let env_candidates: Vec<ZDelta> = lineitem
        .iter()
        .filter(|r| envelope.matches(r))
        .map(|r| ZDelta {
            row: r.clone(),
            mult: 1,
        })
        .collect();

    // 2. Execute and verify real FK equi-join(s) against committed dimension directories.
    let mut joined_slots: Vec<PmvSlot> = Vec::with_capacity(env_candidates.len());
    let mut join_ver_ms = 0.0;
    let mut join_bytes = 0usize;

    if orders_tbl.is_none() {
        for d in env_candidates {
            joined_slots.push(PmvSlot {
                row: d.row,
                live: true,
            });
        }
    } else {
        for (ci, ch) in env_candidates.chunks(96).enumerate() {
            let lbl = format!("{}::j{}", pmv_id, ci);
            let (pf, tm, _) = prove_incremental_query(
                &lbl,
                ch,
                orders_tbl,
                orders_rc,
                cust_tbl,
                cust_rc,
                &envelope,
                G1Affine::default(),
                bucket_srs,
                root_srs,
                agg_srs,
                logup_srs,
                delta_srs,
                range_table,
            );
            assert!(tm.verified_ok, "PMV join core proof must verify");
            join_ver_ms += tm.verify_ms;
            join_bytes += tm.proof_bytes;

            let mut h2_idx = 0usize;
            for (i, d) in ch.iter().enumerate() {
                let (m1, ref opt_ord, _) = pf.hop1_entries[i];
                if !m1 {
                    continue;
                }
                let ord_r = opt_ord.as_ref().unwrap();
                if cust_tbl.is_some() {
                    let (m2, ref opt_cust, _) = pf.hop2_entries[h2_idx];
                    h2_idx += 1;
                    if !m2 {
                        continue;
                    }
                    let cust_r = opt_cust.as_ref().unwrap();
                    joined_slots.push(PmvSlot {
                        row: TupleRow {
                            key: d.row.key,
                            fk: ord_r.fk,
                            group_id: cust_r.group_id,
                            val: d.row.val,
                            attr_date: d.row.attr_date,
                            attr_cat: d.row.attr_cat,
                            aux: ord_r.val,
                        },
                        live: true,
                    });
                } else {
                    joined_slots.push(PmvSlot {
                        row: TupleRow {
                            key: d.row.key,
                            fk: ord_r.fk,
                            group_id: ord_r.group_id,
                            val: d.row.val,
                            attr_date: d.row.attr_date,
                            attr_cat: d.row.attr_cat,
                            aux: ord_r.val,
                        },
                        live: true,
                    });
                }
            }
        }
    }

    // 3. Commit materialized joined view rows and prove 24-limb envelope LogUps.
    let view_comms = compute_pmv_comms(&joined_slots, logup_srs);
    let chunks: Vec<&[PmvSlot]> = joined_slots.chunks(ROWS_PER_FILTER_CHUNK).collect();
    let build_logups: Vec<LogUpProof> = if chunks.is_empty() {
        vec![]
    } else {
        chunks
            .par_iter()
            .enumerate()
            .map(|(cid, ch)| {
                let mut limbs = Vec::with_capacity(ch.len() * 24);
                for s in *ch {
                    push_filter_limbs(
                        &mut limbs,
                        s.row.attr_date,
                        s.row.val,
                        envelope.date_lo,
                        envelope.date_hi,
                        envelope.val_lo,
                        envelope.val_hi,
                    );
                }
                if limbs.is_empty() {
                    limbs.push(0);
                }
                let lbl = format!("{}::b{}", pmv_id, cid);
                let mut tr = FsTranscript::new(lbl.as_bytes());
                for c in &view_comms {
                    tr.absorb_g1(b"pmv_c", c);
                }
                absorb_predicate(&mut tr, &envelope);
                prove_logup_fixed(&limbs, range_table, logup_srs, &mut tr)
            })
            .collect()
    };
    let build_prove_ms = (t_build.elapsed().as_secs_f64() * 1000.0 - join_ver_ms).max(0.0);

    // 4. Separate clean wall-clock verification pass.
    let t_ver = Instant::now();
    let mut build_bytes = join_bytes;
    let ok = build_logups.par_iter().enumerate().all(|(cid, lup)| {
        let lbl = format!("{}::b{}", pmv_id, cid);
        let mut vtr = FsTranscript::new(lbl.as_bytes());
        for c in &view_comms {
            vtr.absorb_g1(b"pmv_c", c);
        }
        absorb_predicate(&mut vtr, &envelope);
        verify_logup(lup, Some(range_table.table_comm), logup_srs, &mut vtr)
    });
    assert!(ok, "PMV build LogUp verification must succeed");
    let build_verify_ms = join_ver_ms + t_ver.elapsed().as_secs_f64() * 1000.0;
    for lup in &build_logups {
        build_bytes += lup.compressed_size();
    }

    PmvArtifact {
        pmv_id: pmv_id.to_string(),
        join_core: join_core.to_string(),
        envelope,
        slots: joined_slots,
        view_comms,
        build_logups,
        build_prove_ms,
        build_verify_ms,
        build_bytes,
    }
}

/// Backward-compatible single-table builder used by unit tests.
pub fn build_pmv(
    pmv_id: &str,
    join_core: &str,
    queries: &[BIQuery],
    base_rows: &[TupleRow],
    srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> PmvArtifact {
    let t0 = Instant::now();
    let preds: Vec<RangePredicate> = queries.iter().map(|q| q.pred.clone()).collect();
    let envelope = RangePredicate::union_envelope(&preds);
    let slots: Vec<PmvSlot> = base_rows
        .iter()
        .filter(|r| envelope.matches(r))
        .map(|r| PmvSlot {
            row: r.clone(),
            live: true,
        })
        .collect();
    let view_comms = compute_pmv_comms(&slots, srs);
    let chunks: Vec<&[PmvSlot]> = slots.chunks(ROWS_PER_FILTER_CHUNK).collect();
    let build_logups: Vec<LogUpProof> = chunks
        .par_iter()
        .enumerate()
        .map(|(cid, ch)| {
            let mut limbs = Vec::with_capacity(ch.len() * 24);
            for s in *ch {
                push_filter_limbs(
                    &mut limbs,
                    s.row.attr_date,
                    s.row.val,
                    envelope.date_lo,
                    envelope.date_hi,
                    envelope.val_lo,
                    envelope.val_hi,
                );
            }
            if limbs.is_empty() {
                limbs.push(0);
            }
            let lbl = format!("{}::b{}", pmv_id, cid);
            let mut tr = FsTranscript::new(lbl.as_bytes());
            for c in &view_comms {
                tr.absorb_g1(b"pmv_c", c);
            }
            absorb_predicate(&mut tr, &envelope);
            prove_logup_fixed(&limbs, range_table, srs, &mut tr)
        })
        .collect();
    let build_prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let tv = Instant::now();
    let mut build_bytes = 0usize;
    let ok = build_logups.par_iter().enumerate().all(|(cid, lup)| {
        let lbl = format!("{}::b{}", pmv_id, cid);
        let mut vtr = FsTranscript::new(lbl.as_bytes());
        for c in &view_comms {
            vtr.absorb_g1(b"pmv_c", c);
        }
        absorb_predicate(&mut vtr, &envelope);
        verify_logup(lup, Some(range_table.table_comm), srs, &mut vtr)
    });
    assert!(ok, "PMV build LogUp verification must pass");
    let build_verify_ms = tv.elapsed().as_secs_f64() * 1000.0;
    for lup in &build_logups {
        build_bytes += lup.compressed_size();
    }
    PmvArtifact {
        pmv_id: pmv_id.to_string(),
        join_core: join_core.to_string(),
        envelope,
        slots,
        view_comms,
        build_logups,
        build_prove_ms,
        build_verify_ms,
        build_bytes,
    }
}

/// Incrementally update a committed PMV under a signed Z-Set delta batch using explicit
/// `live: bool` tombstones (zero collision with negative values or repeated key updates).
/// Optionally joins incoming fact deltas against `orders_tbl` / `cust_tbl` when maintaining joined cores.
#[allow(clippy::too_many_arguments)]
pub fn update_pmv_incremental_joined(
    pmv: &mut PmvArtifact,
    raw_deltas: &[ZDelta],
    orders_tbl: Option<&DynamicTable>,
    orders_rc: Option<&[Fr]>,
    cust_tbl: Option<&DynamicTable>,
    cust_rc: Option<&[Fr]>,
    bucket_srs: &KzgSrs,
    root_srs: &KzgSrs,
    agg_srs: &KzgSrs,
    logup_srs: &KzgSrs,
    delta_srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> (f64, f64, usize, usize) {
    let t0 = Instant::now();
    let cap = logup_srs.domain.size();
    let mut dirty_chunks: BTreeMap<usize, Vec<(usize, Fr)>> = BTreeMap::new();
    let mut limbs: Vec<u16> = Vec::new();
    let mut surviving = 0usize;
    let mut join_ver_ms = 0.0;
    let mut join_bytes = 0usize;

    let env_deltas: Vec<ZDelta> = raw_deltas
        .iter()
        .filter(|d| pmv.envelope.matches(&d.row))
        .cloned()
        .collect();

    // Filter deltas through join core if joined PMV.
    let joined_deltas: Vec<ZDelta> = if orders_tbl.is_none() || env_deltas.is_empty() {
        env_deltas
    } else {
        let mut out = Vec::new();
        for (ci, ch) in env_deltas.chunks(96).enumerate() {
            let lbl = format!("{}::updj{}", pmv.pmv_id, ci);
            let (pf, tm, _) = prove_incremental_query(
                &lbl,
                ch,
                orders_tbl,
                orders_rc,
                cust_tbl,
                cust_rc,
                &pmv.envelope,
                G1Affine::default(),
                bucket_srs,
                root_srs,
                agg_srs,
                logup_srs,
                delta_srs,
                range_table,
            );
            assert!(tm.verified_ok, "PMV incremental join proof must verify");
            join_ver_ms += tm.verify_ms;
            join_bytes += tm.proof_bytes;
            let mut h2_idx = 0usize;
            for (i, d) in ch.iter().enumerate() {
                let (m1, ref opt_ord, _) = pf.hop1_entries[i];
                if !m1 {
                    continue;
                }
                let ord_r = opt_ord.as_ref().unwrap();
                if cust_tbl.is_some() {
                    let (m2, ref opt_cust, _) = pf.hop2_entries[h2_idx];
                    h2_idx += 1;
                    if !m2 {
                        continue;
                    }
                    let cust_r = opt_cust.as_ref().unwrap();
                    out.push(ZDelta {
                        row: TupleRow {
                            key: d.row.key,
                            fk: ord_r.fk,
                            group_id: cust_r.group_id,
                            val: d.row.val,
                            attr_date: d.row.attr_date,
                            attr_cat: d.row.attr_cat,
                            aux: ord_r.val,
                        },
                        mult: d.mult,
                    });
                } else {
                    out.push(ZDelta {
                        row: TupleRow {
                            key: d.row.key,
                            fk: ord_r.fk,
                            group_id: ord_r.group_id,
                            val: d.row.val,
                            attr_date: d.row.attr_date,
                            attr_cat: d.row.attr_cat,
                            aux: ord_r.val,
                        },
                        mult: d.mult,
                    });
                }
            }
        }
        out
    };

    for d in &joined_deltas {
        surviving += 1;
        push_filter_limbs(
            &mut limbs,
            d.row.attr_date,
            d.row.val,
            pmv.envelope.date_lo,
            pmv.envelope.date_hi,
            pmv.envelope.val_lo,
            pmv.envelope.val_hi,
        );
        if d.mult > 0 {
            let idx = pmv.slots.len();
            let c_id = idx / cap;
            let slot = idx % cap;
            while pmv.view_comms.len() <= c_id {
                pmv.view_comms.push(G1Affine::default());
            }
            dirty_chunks
                .entry(c_id)
                .or_default()
                .push((slot, d.row.digest_fr()));
            pmv.slots.push(PmvSlot {
                row: d.row.clone(),
                live: true,
            });
        } else if d.mult < 0 {
            // Skip tombstones (`s.live`) so repeated update->delete->reinsert cycles match cleanly!
            if let Some(pos) = pmv.slots.iter().position(|s| s.live && s.row.key == d.row.key) {
                let c_id = pos / cap;
                let slot = pos % cap;
                let old_d = pmv.slots[pos].row.digest_fr();
                dirty_chunks.entry(c_id).or_default().push((slot, -old_d));
                pmv.slots[pos].live = false;
            }
        }
    }

    for (c_id, ups) in dirty_chunks {
        pmv.view_comms[c_id] = logup_srs.update_lagrange_commitment(pmv.view_comms[c_id], &ups);
    }
    if limbs.is_empty() {
        limbs.push(0);
    }

    const RANGE_CHUNK_CAP: usize = 4080;
    let mut proof_bytes = join_bytes;
    let mut verify_ms = join_ver_ms;
    let mut lups = Vec::new();
    for (cid, ch) in limbs.chunks(RANGE_CHUNK_CAP).enumerate() {
        let lbl = format!("{}::upd{}", pmv.pmv_id, cid);
        let mut tr = FsTranscript::new(lbl.as_bytes());
        for c in &pmv.view_comms {
            tr.absorb_g1(b"pmv_c", c);
        }
        absorb_predicate(&mut tr, &pmv.envelope);
        let lup = prove_logup_fixed(ch, range_table, logup_srs, &mut tr);
        proof_bytes += lup.compressed_size();
        lups.push((lbl, lup));
    }
    let prove_ms = (t0.elapsed().as_secs_f64() * 1000.0 - join_ver_ms).max(0.0);

    let tv = Instant::now();
    for (lbl, lup) in &lups {
        let mut vtr = FsTranscript::new(lbl.as_bytes());
        for c in &pmv.view_comms {
            vtr.absorb_g1(b"pmv_c", c);
        }
        absorb_predicate(&mut vtr, &pmv.envelope);
        assert!(
            verify_logup(lup, Some(range_table.table_comm), logup_srs, &mut vtr),
            "PMV incremental update LogUp verification must pass"
        );
    }
    verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
    (prove_ms, verify_ms, proof_bytes, surviving)
}

pub fn update_pmv_incremental(
    pmv: &mut PmvArtifact,
    deltas: &[ZDelta],
    srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> (f64, f64, usize, usize) {
    update_pmv_incremental_joined(
        pmv,
        deltas,
        None,
        None,
        None,
        None,
        srs,
        srs,
        srs,
        srs,
        srs,
        range_table,
    )
}

/// Prove a downstream BI query from an already-committed PMV via predicate subsumption
/// and exact `(COUNT, SUM)` fixed-window day-offset roll-ups.
pub fn prove_query_from_pmv(
    query: &BIQuery,
    pmv: &PmvArtifact,
    srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> Option<(PmvReuseProof, f64, f64, usize)> {
    if !query.pred.subsumed_by(&pmv.envelope) {
        return None;
    }
    let t0 = Instant::now();

    let sub_limbs = subsumption_limbs(&query.pred, &pmv.envelope);
    let mut tr_sub = FsTranscript::new(query.id.as_bytes());
    for c in &pmv.view_comms {
        tr_sub.absorb_g1(b"pmv_c", c);
    }
    absorb_predicate(&mut tr_sub, &query.pred);
    let subsumption_logup = prove_logup_fixed(&sub_limbs, range_table, srs, &mut tr_sub);

    let mut matched_rows: Vec<&TupleRow> = Vec::new();
    let mut rollup_map: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    for s in &pmv.slots {
        if !s.live {
            continue;
        }
        if query.pred.matches(&s.row) {
            matched_rows.push(&s.row);
            let day_idx = yyyymmdd_to_day_offset(s.row.attr_date);
            let bucket = day_idx / query.rollup_divisor.max(1);
            let e = rollup_map.entry(bucket).or_insert((0, 0));
            e.0 += 1;
            e.1 += s.row.val as i128;
        }
    }

    let chunks: Vec<&[&TupleRow]> = matched_rows.chunks(ROWS_PER_FILTER_CHUNK).collect();
    let matched_logups: Vec<LogUpProof> = if chunks.is_empty() {
        vec![]
    } else {
        chunks
            .par_iter()
            .enumerate()
            .map(|(cid, ch)| {
                let mut limbs = Vec::with_capacity(ch.len() * 24);
                for r in *ch {
                    push_filter_limbs(
                        &mut limbs,
                        r.attr_date,
                        r.val,
                        query.pred.date_lo,
                        query.pred.date_hi,
                        query.pred.val_lo,
                        query.pred.val_hi,
                    );
                }
                let lbl = format!("{}::m{}", query.id, cid);
                let mut tr = FsTranscript::new(lbl.as_bytes());
                for c in &pmv.view_comms {
                    tr.absorb_g1(b"pmv_c", c);
                }
                absorb_predicate(&mut tr, &query.pred);
                prove_logup_fixed(&limbs, range_table, srs, &mut tr)
            })
            .collect()
    };

    let rollup_pairs: Vec<AggTriple> = rollup_map
        .into_iter()
        .map(|(gid, (count, sum))| AggTriple { gid, count, sum })
        .collect();
    let rollup_comm = fold_rollup_comm(&rollup_pairs, srs);
    let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let proof = PmvReuseProof {
        query_id: query.id.clone(),
        pmv_id: pmv.pmv_id.clone(),
        pmv_comms: pmv.view_comms.clone(),
        num_pmv_slots: pmv.slots.len(),
        num_matched_rows: matched_rows.len(),
        subsumption_logup,
        matched_logups,
        rollup_pairs,
        rollup_comm,
    };
    let size_bytes = proof.compressed_size();

    let tv = Instant::now();
    let ok = verify_pmv_reuse(
        &proof,
        &pmv.slots,
        &pmv.view_comms,
        &query.pred,
        &pmv.envelope,
        query.rollup_divisor,
        srs,
        range_table,
    );
    let verify_ms = tv.elapsed().as_secs_f64() * 1000.0;
    assert!(ok, "PMV reuse verification must succeed for {}", query.id);

    Some((proof, prove_ms, verify_ms, size_bytes))
}

/// Verifier enforcing full view-row-to-commitment binding (`compute_pmv_comms(slots) == expected`),
/// subsumption LogUp verification, matched-row LogUp checks, and `(COUNT, SUM)` window roll-up recomputation.
#[allow(clippy::too_many_arguments)]
pub fn verify_pmv_reuse(
    proof: &PmvReuseProof,
    pmv_slots: &[PmvSlot],
    expected_pmv_comms: &[G1Affine],
    query_pred: &RangePredicate,
    pmv_envelope: &RangePredicate,
    rollup_divisor: u64,
    srs: &KzgSrs,
    range_table: &FixedRangeTable,
) -> bool {
    if proof.pmv_comms != expected_pmv_comms || proof.num_pmv_slots != pmv_slots.len() {
        return false;
    }
    if !query_pred.subsumed_by(pmv_envelope) {
        return false;
    }
    // Bind supplied materialized view rows/tombstones directly to authenticated view roots!
    if compute_pmv_comms(pmv_slots, srs) != expected_pmv_comms {
        return false;
    }

    let exp_sub = subsumption_limbs(query_pred, pmv_envelope);
    if proof.subsumption_logup.num_queries != exp_sub.len()
        || limbs_to_comm(&exp_sub, srs) != proof.subsumption_logup.comm_queries
    {
        return false;
    }
    let mut tr_sub = FsTranscript::new(proof.query_id.as_bytes());
    for c in &proof.pmv_comms {
        tr_sub.absorb_g1(b"pmv_c", c);
    }
    absorb_predicate(&mut tr_sub, query_pred);
    if !verify_logup(&proof.subsumption_logup, Some(range_table.table_comm), srs, &mut tr_sub) {
        return false;
    }

    let mut matched_rows: Vec<&TupleRow> = Vec::new();
    let mut rollup_map: BTreeMap<u64, (i64, i128)> = BTreeMap::new();
    for s in pmv_slots {
        if !s.live {
            continue;
        }
        if query_pred.matches(&s.row) {
            matched_rows.push(&s.row);
            let day_idx = yyyymmdd_to_day_offset(s.row.attr_date);
            let bucket = day_idx / rollup_divisor.max(1);
            let e = rollup_map.entry(bucket).or_insert((0, 0));
            e.0 += 1;
            e.1 += s.row.val as i128;
        }
    }
    if matched_rows.len() != proof.num_matched_rows {
        return false;
    }
    let exp_pairs: Vec<AggTriple> = rollup_map
        .into_iter()
        .map(|(gid, (count, sum))| AggTriple { gid, count, sum })
        .collect();
    if exp_pairs != proof.rollup_pairs {
        return false;
    }
    if fold_rollup_comm(&exp_pairs, srs) != proof.rollup_comm {
        return false;
    }

    let expected_chunks = (matched_rows.len() + ROWS_PER_FILTER_CHUNK - 1) / ROWS_PER_FILTER_CHUNK;
    if proof.matched_logups.len() != expected_chunks {
        return false;
    }
    for (cid, (ch, lup)) in matched_rows
        .chunks(ROWS_PER_FILTER_CHUNK)
        .zip(proof.matched_logups.iter())
        .enumerate()
    {
        let mut ch_limbs = Vec::with_capacity(ch.len() * 24);
        for r in ch {
            push_filter_limbs(
                &mut ch_limbs,
                r.attr_date,
                r.val,
                query_pred.date_lo,
                query_pred.date_hi,
                query_pred.val_lo,
                query_pred.val_hi,
            );
        }
        if lup.num_queries != ch_limbs.len() || limbs_to_comm(&ch_limbs, srs) != lup.comm_queries {
            return false;
        }
        let lbl = format!("{}::m{}", proof.query_id, cid);
        let mut tr = FsTranscript::new(lbl.as_bytes());
        for c in &proof.pmv_comms {
            tr.absorb_g1(b"pmv_c", c);
        }
        absorb_predicate(&mut tr, query_pred);
        if !verify_logup(lup, Some(range_table.table_comm), srs, &mut tr) {
            return false;
        }
    }
    true
}
