use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};
use std::collections::BTreeSet;

use crate::pmv::BIQuery;
use crate::types::{
    day_offset_to_yyyymmdd, RangePredicate, TableStats, TupleRow, ZDelta, TPCH_TOTAL_DAYS,
};

/// Generate deterministic 3-table TPC-H-like schema (`lineitem`, `orders`, `customer`):
/// - Every table has strictly unique primary keys (`2, 4, 6, ...` < `2^24`).
/// - `lineitem.fk` references `orders.key` (~85% member, ~15% odd gap non-member).
/// - `orders.fk` references `customer.key` (~88% member, ~12% odd gap non-member).
/// - All dates are valid civil calendar dates `YYYYMMDD` spanning `1992-01-01..=1998-12-31`.
pub fn generate_tpch_3tables(
    n_lineitem: usize,
    n_orders: usize,
    n_customer: usize,
    seed: u64,
) -> (Vec<TupleRow>, Vec<TupleRow>, Vec<TupleRow>) {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let n_cust = n_customer.max(16);

    let mut customer = Vec::with_capacity(n_cust);
    for i in 0..n_cust {
        let key = ((i + 1) * 2) as u64;
        customer.push(TupleRow {
            key,
            fk: 0,
            group_id: (rng.next_u64() % 25) + 1,
            val: (rng.next_u64() % 100_000) as i64 + 100,
            attr_date: day_offset_to_yyyymmdd(rng.next_u64() % TPCH_TOTAL_DAYS),
            attr_cat: rng.next_u64() % 5,
            aux: (rng.next_u64() % 10) as i64 + 1,
        });
    }

    let mut orders = Vec::with_capacity(n_orders);
    for i in 0..n_orders {
        let key = ((i + 1) * 2) as u64;
        let cust_fk = if (rng.next_u64() % 100) < 88 {
            ((rng.next_u64() % n_cust as u64) + 1) * 2
        } else {
            ((rng.next_u64() % n_cust as u64) + 1) * 2 + 1
        };
        orders.push(TupleRow {
            key,
            fk: cust_fk,
            group_id: (rng.next_u64() % 32) + 1,
            val: (rng.next_u64() % 500_000) as i64 + 100,
            attr_date: day_offset_to_yyyymmdd(rng.next_u64() % TPCH_TOTAL_DAYS),
            attr_cat: rng.next_u64() % 5,
            aux: (rng.next_u64() % 5) as i64 + 1,
        });
    }

    let mut lineitem = Vec::with_capacity(n_lineitem);
    for i in 0..n_lineitem {
        let pk = ((i + 1) * 2) as u64;
        let order_fk = if (rng.next_u64() % 100) < 85 {
            ((rng.next_u64() % n_orders as u64) + 1) * 2
        } else {
            ((rng.next_u64() % n_orders as u64) + 1) * 2 + 1
        };
        lineitem.push(TupleRow {
            key: pk,
            fk: order_fk,
            group_id: (i as u64 % 32) + 1,
            val: (rng.next_u64() % 100_000) as i64 + 10,
            attr_date: day_offset_to_yyyymmdd(rng.next_u64() % TPCH_TOTAL_DAYS),
            attr_cat: rng.next_u64() % 5,
            aux: (rng.next_u64() % 50) as i64 + 1,
        });
    }
    (lineitem, orders, customer)
}

/// Backward-compatible wrapper returning `(lineitem, orders)`.
pub fn generate_tpch_tables(
    n_lineitem: usize,
    n_orders: usize,
    seed: u64,
) -> (Vec<TupleRow>, Vec<TupleRow>) {
    let n_cust = (n_orders / 5).max(16);
    let (li, ord, _cust) = generate_tpch_3tables(n_lineitem, n_orders, n_cust, seed);
    (li, ord)
}

/// Generate a realistic mixed Z-Set daily update batch (70% INSERT, 20% UPDATE = (-old,+new), 10% DELETE)
/// with valid civil dates spanning `1992-01-01..=1998-12-31`, unique INSERT primary keys, and
/// non-overlapping UPDATE/DELETE base indices.
pub fn generate_mixed_deltas(
    base_rows: &[TupleRow],
    n_parent_keys: usize,
    delta_count: usize,
    seed: u64,
) -> Vec<ZDelta> {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(delta_count);
    let n_base = base_rows.len();
    let max_pk = base_rows.iter().map(|r| r.key).max().unwrap_or(2);
    let mut next_pk = max_pk + 2;
    let mut used_indices: BTreeSet<usize> = BTreeSet::new();

    let pick_unused = |rng: &mut ChaCha20Rng, used: &mut BTreeSet<usize>| -> Option<usize> {
        if n_base == 0 || used.len() >= n_base {
            return None;
        }
        for _ in 0..32 {
            let idx = (rng.next_u64() as usize) % n_base;
            if used.insert(idx) {
                return Some(idx);
            }
        }
        for idx in 0..n_base {
            if used.insert(idx) {
                return Some(idx);
            }
        }
        None
    };

    while out.len() < delta_count {
        let p = rng.next_u64() % 100;
        if p < 70 || n_base == 0 {
            // INSERT with unique PK > max_base_pk and realistic FK match/gap ratio.
            let is_match = (rng.next_u64() % 100) < 80;
            let fk = if n_parent_keys == 0 {
                0
            } else if is_match {
                ((rng.next_u64() % n_parent_keys as u64) + 1) * 2
            } else {
                ((rng.next_u64() % n_parent_keys as u64) + 1) * 2 + 1
            };
            let pk = next_pk;
            next_pk += 2;
            out.push(ZDelta {
                row: TupleRow {
                    key: pk,
                    fk,
                    group_id: (rng.next_u64() % 32) + 1,
                    val: (rng.next_u64() % 100_000) as i64 + 10,
                    attr_date: day_offset_to_yyyymmdd(rng.next_u64() % TPCH_TOTAL_DAYS),
                    attr_cat: rng.next_u64() % 5,
                    aux: (rng.next_u64() % 50) as i64 + 1,
                },
                mult: 1,
            });
        } else if p < 90 && out.len() + 2 <= delta_count {
            if let Some(idx) = pick_unused(&mut rng, &mut used_indices) {
                let old = base_rows[idx].clone();
                let mut new_r = old.clone();
                new_r.val = (rng.next_u64() % 100_000) as i64 + 10;
                out.push(ZDelta { row: old, mult: -1 });
                out.push(ZDelta { row: new_r, mult: 1 });
            } else {
                let pk = next_pk;
                next_pk += 2;
                out.push(ZDelta {
                    row: TupleRow {
                        key: pk,
                        fk: if n_parent_keys == 0 { 0 } else { ((rng.next_u64() % n_parent_keys as u64) + 1) * 2 },
                        group_id: (rng.next_u64() % 32) + 1,
                        val: (rng.next_u64() % 100_000) as i64 + 10,
                        attr_date: day_offset_to_yyyymmdd(rng.next_u64() % TPCH_TOTAL_DAYS),
                        attr_cat: rng.next_u64() % 5,
                        aux: (rng.next_u64() % 50) as i64 + 1,
                    },
                    mult: 1,
                });
            }
        } else if let Some(idx) = pick_unused(&mut rng, &mut used_indices) {
            out.push(ZDelta { row: base_rows[idx].clone(), mult: -1 });
        } else {
            let pk = next_pk;
            next_pk += 2;
            out.push(ZDelta {
                row: TupleRow {
                    key: pk,
                    fk: if n_parent_keys == 0 { 0 } else { ((rng.next_u64() % n_parent_keys as u64) + 1) * 2 },
                    group_id: (rng.next_u64() % 32) + 1,
                    val: (rng.next_u64() % 100_000) as i64 + 10,
                    attr_date: day_offset_to_yyyymmdd(rng.next_u64() % TPCH_TOTAL_DAYS),
                    attr_cat: rng.next_u64() % 5,
                    aux: (rng.next_u64() % 50) as i64 + 1,
                },
                mult: 1,
            });
        }
    }
    out.truncate(delta_count);
    out
}

/// 10 representative TPC-H queries over the 3-table schema (`lineitem`, `orders`, `customer`),
/// spanning 0, 1, and 2 joins with realistic, non-zero selectivities (~1.2% to 100%).
pub struct TpchQuerySpec {
    pub id: &'static str,
    pub desc: &'static str,
    pub pred: RangePredicate,
    pub num_joins: usize,
    pub is_agg_only: bool,
}

pub fn tpch_10_queries() -> Vec<TpchQuerySpec> {
    vec![
        TpchQuerySpec {
            id: "Q1",
            desc: "Pricing Summary Report",
            pred: RangePredicate { date_lo: 19920101, date_hi: 19980902, val_lo: 0, val_hi: 1_000_000, cat_filter: None },
            num_joins: 0,
            is_agg_only: true,
        },
        TpchQuerySpec {
            id: "Q3",
            desc: "Shipping Priority",
            pred: RangePredicate { date_lo: 19950315, date_hi: 19981231, val_lo: 0, val_hi: 1_000_000, cat_filter: Some(1) },
            num_joins: 2,
            is_agg_only: false,
        },
        TpchQuerySpec {
            id: "Q4",
            desc: "Order Priority Checking",
            pred: RangePredicate { date_lo: 19930701, date_hi: 19930930, val_lo: 0, val_hi: 1_000_000, cat_filter: None },
            num_joins: 1,
            is_agg_only: false,
        },
        TpchQuerySpec {
            id: "Q5",
            desc: "Local Supplier Volume",
            pred: RangePredicate { date_lo: 19940101, date_hi: 19941231, val_lo: 0, val_hi: 1_000_000, cat_filter: None },
            num_joins: 2,
            is_agg_only: false,
        },
        TpchQuerySpec {
            id: "Q6",
            desc: "Forecasting Revenue Change",
            pred: RangePredicate { date_lo: 19940101, date_hi: 19941231, val_lo: 1_000, val_hi: 80_000, cat_filter: Some(2) },
            num_joins: 0,
            is_agg_only: true,
        },
        TpchQuerySpec {
            id: "Q7",
            desc: "Volume Shipping",
            pred: RangePredicate { date_lo: 19950101, date_hi: 19961231, val_lo: 0, val_hi: 1_000_000, cat_filter: Some(3) },
            num_joins: 2,
            is_agg_only: false,
        },
        TpchQuerySpec {
            id: "Q9",
            desc: "Product Type Profit Measure",
            pred: RangePredicate { date_lo: 19920101, date_hi: 19981231, val_lo: 0, val_hi: 1_000_000, cat_filter: None },
            num_joins: 2,
            is_agg_only: false,
        },
        TpchQuerySpec {
            id: "Q10",
            desc: "Returned Item Reporting",
            pred: RangePredicate { date_lo: 19931001, date_hi: 19931231, val_lo: 0, val_hi: 1_000_000, cat_filter: Some(1) },
            num_joins: 2,
            is_agg_only: false,
        },
        TpchQuerySpec {
            id: "Q12",
            desc: "Shipping Modes & Order Priority",
            pred: RangePredicate { date_lo: 19940101, date_hi: 19941231, val_lo: 0, val_hi: 80_000, cat_filter: None },
            num_joins: 1,
            is_agg_only: false,
        },
        TpchQuerySpec {
            id: "Q14",
            desc: "Promotion Effect",
            pred: RangePredicate { date_lo: 19950901, date_hi: 19950930, val_lo: 0, val_hi: 1_000_000, cat_filter: None },
            num_joins: 1,
            is_agg_only: false,
        },
    ]
}

/// 22 multi-way join workload specifications spanning TPC-H joins, SSB star joins,
/// and skewed fact-to-dimension churn ratios (`1:1` to `1:10^4`) for Exp 2 (Plan Flip study).
pub fn plan_flip_22_workloads() -> Vec<(String, Vec<TableStats>)> {
    let mut w = Vec::with_capacity(22);

    // 10 TPC-H-style multi-join workloads with varying fact churn.
    let tpch_churns = [10u64, 50, 100, 500, 1000, 2000, 5000, 10000, 50000, 100000];
    for (idx, &d_fact) in tpch_churns.iter().enumerate() {
        let mut tables = vec![
            TableStats { name: "lineitem".into(), cardinality: 1_000_000, delta_size: d_fact, avg_row_bytes: 120, distinct_keys: 250_000, filter_sel: if idx % 2 == 0 { 0.35 } else { 0.8 }, is_fact: true },
            TableStats { name: "orders".into(), cardinality: 250_000, delta_size: (d_fact / 4).max(1), avg_row_bytes: 96, distinct_keys: 250_000, filter_sel: 0.6, is_fact: true },
            TableStats { name: "customer".into(), cardinality: 25_000, delta_size: (idx as u64 % 3), avg_row_bytes: 112, distinct_keys: 25_000, filter_sel: 0.25, is_fact: false },
            TableStats { name: "supplier".into(), cardinality: 2_000, delta_size: 0, avg_row_bytes: 80, distinct_keys: 2_000, filter_sel: 0.5, is_fact: false },
        ];
        if idx >= 5 {
            tables.push(TableStats { name: "part".into(), cardinality: 40_000, delta_size: 2, avg_row_bytes: 90, distinct_keys: 40_000, filter_sel: 0.15, is_fact: false });
        }
        w.push((format!("TPCH-MJ{}", idx + 1), tables));
    }

    // 6 SSB star-schema workloads with skewed dimension selectivity vs. volatile fact table.
    let ssb_cases = [
        (100u64, 0u64, 0.05),
        (500, 0, 0.1),
        (1_000, 10, 0.2),
        (5_000, 0, 0.5),
        (25_000, 50, 0.3),
        (80_000, 800, 0.6),
    ];
    for (idx, &(d_lo, d_dim, d_sel)) in ssb_cases.iter().enumerate() {
        w.push((
            format!("SSB-Q{}", idx + 1),
            vec![
                TableStats { name: "lineorder".into(), cardinality: 1_000_000, delta_size: d_lo, avg_row_bytes: 100, distinct_keys: 500_000, filter_sel: 0.5, is_fact: true },
                TableStats { name: "date_dim".into(), cardinality: 2_556, delta_size: 0, avg_row_bytes: 48, distinct_keys: 2_556, filter_sel: d_sel, is_fact: false },
                TableStats { name: "part_dim".into(), cardinality: 50_000, delta_size: d_dim, avg_row_bytes: 64, distinct_keys: 50_000, filter_sel: 0.12, is_fact: false },
                TableStats { name: "cust_dim".into(), cardinality: 30_000, delta_size: d_dim / 2, avg_row_bytes: 72, distinct_keys: 30_000, filter_sel: 0.4, is_fact: false },
            ],
        ));
    }

    // 6 asymmetric churn chain workloads (1:1 to 1:10^4 ratio between volatile and static tables).
    // ASYM-1..2 use symmetric selectivity (chain boundary where PlainOpt also isolates events_a);
    // ASYM-3..6 use selective volatile fact streams (events_a sel=0.02..0.05) so PlainOpt joins
    // (events_a x events_b) first while VeriDeltaOpt isolates volatile events_a at the root.
    let asym_ratios = [
        (1_000u64, 1_000u64, 0.40f64, 0.20f64), // 1:1
        (1_000, 100, 0.40, 0.20),               // 10:1
        (1_000, 10, 0.05, 0.40),                // 100:1 (selective volatile fact)
        (10_000, 10, 0.04, 0.45),               // 1000:1 (selective volatile fact)
        (10_000, 1, 0.03, 0.50),                // 10000:1 (selective volatile fact)
        (2_000, 0, 0.02, 0.50),                 // pure fact churn (selective)
    ];
    for (idx, &(d_a, d_b, sel_a, sel_u)) in asym_ratios.iter().enumerate() {
        w.push((
            format!("ASYM-{}", idx + 1),
            vec![
                TableStats { name: "events_a".into(), cardinality: 500_000, delta_size: d_a, avg_row_bytes: 96, distinct_keys: 200_000, filter_sel: sel_a, is_fact: true },
                TableStats { name: "events_b".into(), cardinality: 500_000, delta_size: d_b, avg_row_bytes: 96, distinct_keys: 200_000, filter_sel: 0.4, is_fact: idx < 2 },
                TableStats { name: "users".into(), cardinality: 100_000, delta_size: 0, avg_row_bytes: 80, distinct_keys: 100_000, filter_sel: sel_u, is_fact: false },
            ],
        ));
    }
    w
}

/// 16 concurrent BI dashboard reporting queries sharing 2 join cores with nested ranges & roll-ups.
pub fn bi_dashboard_16_queries() -> Vec<BIQuery> {
    let mut qs = Vec::with_capacity(16);
    // Core A: 10 revenue queries inside [19940101, 19961231]
    let specs_a = [
        ("BI-01", 19940101u64, 19940331u64, 1u64),
        ("BI-02", 19940401, 19940630, 1),
        ("BI-03", 19940101, 19941231, 30),
        ("BI-04", 19940701, 19941231, 30),
        ("BI-05", 19950101, 19950630, 30),
        ("BI-06", 19950701, 19951231, 90),
        ("BI-07", 19950101, 19951231, 90),
        ("BI-08", 19940101, 19951231, 90),
        ("BI-09", 19960101, 19961231, 30),
        ("BI-10", 19940101, 19961231, 365),
    ];
    for (id, lo, hi, div) in specs_a {
        qs.push(BIQuery {
            id: id.into(),
            join_core: "lineitem_orders".into(),
            pred: RangePredicate { date_lo: lo, date_hi: hi, val_lo: 10, val_hi: 95_000, cat_filter: None },
            rollup_divisor: div,
        });
    }
    // Core B: 6 high-value queries inside [19950101, 19961231]
    let specs_b = [
        ("BI-11", 19950101u64, 19950331u64, 1u64),
        ("BI-12", 19950401, 19950930, 30),
        ("BI-13", 19950101, 19951231, 90),
        ("BI-14", 19960101, 19960630, 30),
        ("BI-15", 19960701, 19961231, 30),
        ("BI-16", 19950101, 19961231, 365),
    ];
    for (id, lo, hi, div) in specs_b {
        qs.push(BIQuery {
            id: id.into(),
            join_core: "lineitem_orders_customer".into(),
            pred: RangePredicate { date_lo: lo, date_hi: hi, val_lo: 500, val_hi: 90_000, cat_filter: None },
            rollup_divisor: div,
        });
    }
    qs
}
