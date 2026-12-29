use std::collections::{BTreeMap, BTreeSet};

use crate::types::{RangePredicate, TupleRow, ZDelta};

/// In-memory Z-Set relational engine providing exact ground-truth outputs and
/// per-group extremum multiset tracking for algebraic (`COUNT`/`SUM`/`AVG`) and
/// non-monotonic (`MIN`/`MAX`) aggregates under arbitrary insertions and deletions.
#[derive(Clone, Debug, Default)]
pub struct GroupAggState {
    pub count: BTreeMap<u64, i64>,
    pub sum: BTreeMap<u64, i128>,
    pub extremum_sets: BTreeMap<u64, BTreeMap<i64, u64>>,
}

#[derive(Clone, Debug)]
pub struct ExtremumStats {
    pub fast_path_ops: usize,
    pub fallback_reopens: usize,
    pub fallback_scanned_entries: usize,
}

impl GroupAggState {
    pub fn from_rows(rows: &[TupleRow], pred: Option<&RangePredicate>) -> Self {
        let mut st = Self::default();
        for r in rows {
            if let Some(p) = pred {
                if !p.matches(r) {
                    continue;
                }
            }
            *st.count.entry(r.group_id).or_insert(0) += 1;
            *st.sum.entry(r.group_id).or_insert(0) += r.val as i128;
            *st.extremum_sets
                .entry(r.group_id)
                .or_default()
                .entry(r.val)
                .or_insert(0) += 1;
        }
        st
    }

    pub fn apply_deltas(&mut self, deltas: &[ZDelta], track_max: bool) -> ExtremumStats {
        let mut fast_path_ops = 0usize;
        let mut fallback_reopens = 0usize;
        let mut fallback_scanned_entries = 0usize;

        for d in deltas {
            let gid = d.row.group_id;
            *self.count.entry(gid).or_insert(0) += d.mult;
            *self.sum.entry(gid).or_insert(0) += (d.row.val as i128) * (d.mult as i128);

            let set = self.extremum_sets.entry(gid).or_default();
            if d.mult > 0 {
                *set.entry(d.row.val).or_insert(0) += d.mult as u64;
                fast_path_ops += 1;
            } else if d.mult < 0 {
                let current_ext = if track_max {
                    set.keys().next_back().copied()
                } else {
                    set.keys().next().copied()
                };
                let hit_ext = match current_ext {
                    Some(ext) => d.row.val == ext,
                    None => false,
                };
                let dec = (-d.mult) as u64;
                if let Some(cnt) = set.get_mut(&d.row.val) {
                    if *cnt <= dec {
                        set.remove(&d.row.val);
                    } else {
                        *cnt -= dec;
                    }
                }
                if hit_ext {
                    let still_has_ext = match current_ext {
                        Some(ext) => set.contains_key(&ext),
                        None => false,
                    };
                    if !still_has_ext {
                        fallback_reopens += 1;
                        fallback_scanned_entries += set.len();
                    } else {
                        fast_path_ops += 1;
                    }
                } else {
                    fast_path_ops += 1;
                }
            }
        }

        ExtremumStats {
            fast_path_ops,
            fallback_reopens,
            fallback_scanned_entries,
        }
    }

    pub fn current_max(&self, group_id: u64) -> Option<i64> {
        self.extremum_sets
            .get(&group_id)
            .and_then(|m| m.keys().next_back().copied())
    }

    pub fn current_min(&self, group_id: u64) -> Option<i64> {
        self.extremum_sets
            .get(&group_id)
            .and_then(|m| m.keys().next().copied())
    }
}

/// Bilinear Z-Set join delta identity:
///   Delta(R \bowtie S) = (Delta R \bowtie S_t) + (R_{t+1} \bowtie Delta S)
pub fn compute_join_delta(
    delta_r: &[ZDelta],
    state_s: &BTreeMap<u64, TupleRow>,
    delta_s: &[ZDelta],
    state_r_after: &BTreeMap<u64, TupleRow>,
    pred: &RangePredicate,
) -> (Vec<(TupleRow, TupleRow, i64)>, Vec<u64>, Vec<ZDelta>) {
    let mut matched = Vec::new();
    let mut unmatched = Vec::new();
    let mut out_deltas = Vec::new();

    for dr in delta_r {
        if !pred.matches(&dr.row) {
            continue;
        }
        if let Some(sr) = state_s.get(&dr.row.fk) {
            matched.push((dr.row.clone(), sr.clone(), dr.mult));
            out_deltas.push(ZDelta {
                row: TupleRow {
                    key: dr.row.key,
                    fk: sr.fk,
                    group_id: sr.group_id,
                    val: dr.row.val,
                    attr_date: dr.row.attr_date,
                    attr_cat: dr.row.attr_cat,
                    aux: sr.val,
                },
                mult: dr.mult,
            });
        } else {
            unmatched.push(dr.row.fk);
        }
    }

    for ds in delta_s {
        if let Some(rr) = state_r_after.get(&ds.row.key) {
            if pred.matches(rr) {
                matched.push((rr.clone(), ds.row.clone(), ds.mult));
                out_deltas.push(ZDelta {
                    row: TupleRow {
                        key: rr.key,
                        fk: ds.row.fk,
                        group_id: ds.row.group_id,
                        val: rr.val,
                        attr_date: rr.attr_date,
                        attr_cat: rr.attr_cat,
                        aux: ds.row.val,
                    },
                    mult: ds.mult,
                });
            }
        } else {
            unmatched.push(ds.row.key);
        }
    }

    (matched, unmatched, out_deltas)
}

pub fn build_distinct_table_mults(keys: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let mut counts: BTreeMap<u64, u64> = BTreeMap::new();
    for &k in keys {
        *counts.entry(k).or_insert(0) += 1;
    }
    let vals: Vec<u64> = counts.keys().copied().collect();
    let mults: Vec<u64> = counts.values().copied().collect();
    (vals, mults)
}

pub fn affected_groups(deltas: &[ZDelta]) -> BTreeSet<u64> {
    deltas.iter().map(|d| d.row.group_id).collect()
}
