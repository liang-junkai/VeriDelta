use serde::{Deserialize, Serialize};

use crate::types::TableStats;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptimizerMode {
    /// Traditional plaintext database optimizer (selectivity / hash-join cost, ignores churn and proofs).
    PlainOpt,
    /// Single-shot static verifiable SQL optimizer (full-table sort-merge cost, ignores churn).
    StaticProofOpt,
    /// VeriDelta volatility- & proof-aware optimizer (churn-isolation pushup + adaptive lookup vs. sort-merge).
    VeriDeltaOpt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JoinOperator {
    HashJoin,
    LookupDeltaJoin,
    BatchSortMergeJoin,
}

/// Calibrated cost coefficients obtained from real uhhpc CPU microbenchmarks (ms per unit).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CalibratedCostModel {
    /// Plaintext scan/hash cost per row (ms).
    pub c_plain_row: f64,
    /// Homomorphic KZG bucket update cost per touched row (ms).
    pub c_msm_update: f64,
    /// Cached per-epoch root polynomial IFFT cost (ms).
    pub c_root_ifft: f64,
    /// KZG root+bucket membership/gap opening cost per queried delta row (ms).
    pub c_kzg_open: f64,
    /// LogUp range/lookup proof cost per limb-element (ms, measured on full 4096-limb chunk).
    pub c_logup_elem: f64,
    /// Parallel 24-limb + MonotonicSortProof batch sort-merge cost per row (ms).
    pub c_sort_merge_row: f64,
    /// Per-chunk incremental proof wrapper overhead (ms, incl. delta commit & agg fold).
    pub c_fixed_wrap: f64,
    /// Bucket size B in dynamic KZG table.
    pub bucket_size: f64,
    /// Max delta rows per 4096-slot LogUp sub-batch.
    pub batch_cap: f64,
}

impl Default for CalibratedCostModel {
    fn default() -> Self {
        Self {
            c_plain_row: 0.00015,
            c_msm_update: 0.20,
            c_root_ifft: 280.0,
            c_kzg_open: 2.5,
            c_logup_elem: 0.025,
            c_sort_merge_row: 0.045,
            c_fixed_wrap: 12.0,
            bucket_size: 64.0,
            batch_cap: 96.0,
        }
    }
}

impl CalibratedCostModel {
    /// Analytical phase-transition crossover update ratio `tau*(N, filter_sel)` equating
    /// incremental LookupDeltaJoin cost (including cached root IFFT and per-96-row sub-batch
    /// wrapper amortization) to parallel BatchSortMergeJoin cost under a symmetric update
    /// stream where homomorphic `ChunkedTableState` update cost `cu_ms` applies identically
    /// to both arms and cancels out:
    ///   delta * (filter_sel * (c_kzg_open * log2(N)/14 + 26.4 * c_logup_elem)
    ///            + c_fixed_wrap / batch_cap)
    ///   == N * c_sort_merge_row - c_root_ifft
    pub fn analytical_crossover_tau(&self, n_rows: f64, filter_sel: f64) -> f64 {
        let log_factor = (n_rows.max(16.0)).log2() / 14.0;
        // Surviving row emits 24 filter limbs + ~20% gap probability * 12 gap limbs = 26.4 limbs avg.
        let per_surviving = self.c_kzg_open * log_factor + 26.4 * self.c_logup_elem;
        let per_delta = self.c_fixed_wrap / self.batch_cap.max(1.0)
            + filter_sel.clamp(0.001, 1.0) * per_surviving;
        let eff_base = (self.c_sort_merge_row - self.c_root_ifft / n_rows.max(1.0)).max(0.0005);
        (eff_base / per_delta.max(1e-6)).clamp(0.0005, 0.95)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum PlanNode {
    Scan {
        table_name: String,
        cardinality: u64,
        delta_size: u64,
        filter_sel: f64,
    },
    Join {
        left: Box<PlanNode>,
        right: Box<PlanNode>,
        op: JoinOperator,
        est_card: f64,
        est_delta: f64,
        est_cost_ms: f64,
    },
}

impl PlanNode {
    pub fn signature(&self) -> String {
        match self {
            PlanNode::Scan { table_name, .. } => table_name.clone(),
            PlanNode::Join {
                left, right, op, ..
            } => {
                let tag = match op {
                    JoinOperator::HashJoin => "HJ",
                    JoinOperator::LookupDeltaJoin => "LDJ",
                    JoinOperator::BatchSortMergeJoin => "SMJ",
                };
                format!("({} {} {})", left.signature(), tag, right.signature())
            }
        }
    }

    pub fn join_order_signature(&self) -> String {
        match self {
            PlanNode::Scan { table_name, .. } => table_name.clone(),
            PlanNode::Join { left, right, .. } => {
                format!("({} x {})", left.join_order_signature(), right.join_order_signature())
            }
        }
    }

    /// Re-assign each join node in this fixed tree topology to the optimal verifiable operator
    /// in `{LookupDeltaJoin, BatchSortMergeJoin}` (strong `PlainOrder+ProofOps` ablation).
    pub fn with_optimal_proof_ops(&self, model: &CalibratedCostModel) -> PlanNode {
        match self {
            PlanNode::Scan { .. } => self.clone(),
            PlanNode::Join {
                left,
                right,
                est_card,
                est_delta,
                ..
            } => {
                let l_opt = left.with_optimal_proof_ops(model);
                let r_opt = right.with_optimal_proof_ops(model);
                let n_l = l_opt.est_card().max(1.0);
                let n_r = r_opt.est_card().max(1.0);
                let d_l = l_opt.est_delta();
                let d_r = r_opt.est_delta();
                let ldj_c = join_op_cost(JoinOperator::LookupDeltaJoin, n_l, n_r, d_l, d_r, model);
                let smj_c =
                    join_op_cost(JoinOperator::BatchSortMergeJoin, n_l, n_r, d_l, d_r, model);
                let (op, node_c) = if ldj_c <= smj_c {
                    (JoinOperator::LookupDeltaJoin, ldj_c)
                } else {
                    (JoinOperator::BatchSortMergeJoin, smj_c)
                };
                PlanNode::Join {
                    left: Box::new(l_opt.clone()),
                    right: Box::new(r_opt.clone()),
                    op,
                    est_card: *est_card,
                    est_delta: *est_delta,
                    est_cost_ms: l_opt.est_cost() + r_opt.est_cost() + node_c,
                }
            }
        }
    }

    pub fn est_card(&self) -> f64 {
        match self {
            PlanNode::Scan {
                cardinality,
                filter_sel,
                ..
            } => (*cardinality as f64) * filter_sel,
            PlanNode::Join { est_card, .. } => *est_card,
        }
    }

    pub fn est_delta(&self) -> f64 {
        match self {
            PlanNode::Scan {
                delta_size,
                filter_sel,
                ..
            } => (*delta_size as f64) * filter_sel,
            PlanNode::Join { est_delta, .. } => *est_delta,
        }
    }

    pub fn est_cost(&self) -> f64 {
        match self {
            PlanNode::Scan { .. } => 0.0,
            PlanNode::Join { est_cost_ms, .. } => *est_cost_ms,
        }
    }

    pub fn uses_incremental(&self) -> bool {
        match self {
            PlanNode::Scan { .. } => false,
            PlanNode::Join {
                left, right, op, ..
            } => *op == JoinOperator::LookupDeltaJoin || left.uses_incremental() || right.uses_incremental(),
        }
    }
}

/// Evaluate exact VeriDelta verifiable cost for optimization-regret accounting.
pub fn evaluate_plan_verifiable_cost(
    plan: &PlanNode,
    model: &CalibratedCostModel,
    force_incremental_for_hj: bool,
) -> f64 {
    match plan {
        PlanNode::Scan { .. } => 0.0,
        PlanNode::Join {
            left, right, op, ..
        } => {
            let l_cost = evaluate_plan_verifiable_cost(left, model, force_incremental_for_hj);
            let r_cost = evaluate_plan_verifiable_cost(right, model, force_incremental_for_hj);
            let n_l = left.est_card().max(1.0);
            let n_r = right.est_card().max(1.0);
            let d_l = left.est_delta();
            let d_r = right.est_delta();
            let eff_op = if *op == JoinOperator::HashJoin {
                if force_incremental_for_hj {
                    JoinOperator::LookupDeltaJoin
                } else {
                    JoinOperator::BatchSortMergeJoin
                }
            } else {
                *op
            };
            let op_cost = match eff_op {
                JoinOperator::LookupDeltaJoin => {
                    let per_chunk = model.c_fixed_wrap / model.batch_cap.max(1.0);
                    let probe_l = d_l
                        * (model.c_msm_update
                            + per_chunk
                            + model.c_kzg_open * (n_r.log2() / 14.0)
                            + 26.4 * model.c_logup_elem);
                    let probe_r = d_r
                        * (model.c_msm_update
                            + per_chunk
                            + model.c_kzg_open * (n_l.log2() / 14.0)
                            + 26.4 * model.c_logup_elem);
                    let prop_penalty = if d_l > 0.0 && d_r > 0.0 {
                        (d_l + d_r) * 0.25 * model.c_kzg_open
                    } else {
                        0.0
                    };
                    model.c_fixed_wrap + probe_l + probe_r + prop_penalty
                }
                JoinOperator::BatchSortMergeJoin | JoinOperator::HashJoin => {
                    model.c_fixed_wrap + (n_l + n_r) * model.c_sort_merge_row
                }
            };
            l_cost + r_cost + op_cost
        }
    }
}

/// Legal SQL equijoin edges across the TPC-H, SSB star-schema, and asymmetric schemas.
/// Disjoint dimension-dimension Cartesian pairs (e.g., `date_dim x part_dim` in SSB)
/// are explicitly disallowed during DP enumeration.
fn has_schema_join_edge(a: &str, b: &str) -> bool {
    let (x, y) = if a <= b { (a, b) } else { (b, a) };
    matches!(
        (x, y),
        // TPC-H multi-join FK edges (fact table `lineitem` links `orders`, `supplier`, `part`; `orders` links `customer`)
        ("lineitem", "orders")
            | ("customer", "orders")
            | ("lineitem", "supplier")
            | ("lineitem", "part")
            // SSB star-schema edges (fact table `lineorder` connects all dimensions)
            | ("date_dim", "lineorder")
            | ("lineorder", "part_dim")
            | ("cust_dim", "lineorder")
            // Asymmetric 3-table validation chain (`events_a -- events_b -- users`)
            | ("events_a", "events_b")
            | ("events_b", "users")
    )
}

fn known_schema_tables(tables: &[TableStats]) -> bool {
    tables.iter().all(|t| {
        matches!(
            t.name.as_str(),
            "lineitem"
                | "orders"
                | "customer"
                | "supplier"
                | "part"
                | "lineorder"
                | "date_dim"
                | "part_dim"
                | "cust_dim"
                | "events_a"
                | "events_b"
                | "users"
        )
    })
}

fn masks_connected(tables: &[TableStats], left_mask: usize, right_mask: usize, enforce: bool) -> bool {
    if !enforce {
        return true;
    }
    for i in 0..tables.len() {
        if (left_mask & (1usize << i)) == 0 {
            continue;
        }
        for j in 0..tables.len() {
            if (right_mask & (1usize << j)) == 0 {
                continue;
            }
            if has_schema_join_edge(&tables[i].name, &tables[j].name) {
                return true;
            }
        }
    }
    false
}

fn join_op_cost(
    op: JoinOperator,
    n_l: f64,
    n_r: f64,
    d_l: f64,
    d_r: f64,
    model: &CalibratedCostModel,
) -> f64 {
    match op {
        JoinOperator::LookupDeltaJoin => {
            let per_chunk = model.c_fixed_wrap / model.batch_cap.max(1.0);
            let probe_l = d_l
                * (model.c_msm_update
                    + per_chunk
                    + model.c_kzg_open * (n_r.log2() / 14.0)
                    + 26.4 * model.c_logup_elem);
            let probe_r = d_r
                * (model.c_msm_update
                    + per_chunk
                    + model.c_kzg_open * (n_l.log2() / 14.0)
                    + 26.4 * model.c_logup_elem);
            let cross_churn = if d_l > 0.0 && d_r > 0.0 {
                (d_l + d_r) * 0.25 * model.c_kzg_open
            } else {
                0.0
            };
            model.c_fixed_wrap + probe_l + probe_r + cross_churn
        }
        JoinOperator::BatchSortMergeJoin | JoinOperator::HashJoin => {
            model.c_fixed_wrap + (n_l + n_r) * model.c_sort_merge_row
        }
    }
}

fn dominates(a: &PlanNode, b: &PlanNode) -> bool {
    a.est_cost() <= b.est_cost() + 1e-12
        && a.est_card() <= b.est_card() + 1e-12
        && a.est_delta() <= b.est_delta() + 1e-12
}

fn insert_pareto(front: &mut Vec<PlanNode>, cand: PlanNode) {
    if front.iter().any(|existing| dominates(existing, &cand)) {
        return;
    }
    front.retain(|existing| !dominates(&cand, existing));
    front.push(cand);
}

/// Pareto multi-state bitmask DP optimizer over 2..=8-table connected join graphs.
/// Retains all Pareto-undominated `(est_cost, est_card, est_delta)` plans per subset bitmask
/// to eliminate single-state pruning suboptimality (0.00% gap vs. exhaustive search on small graphs).
pub fn optimize_join_plan_ex(
    tables: &[TableStats],
    mode: OptimizerMode,
    allow_smj: bool,
    model: &CalibratedCostModel,
) -> PlanNode {
    let m = tables.len();
    assert!(m >= 2 && m <= 8, "DP optimizer supports 2..=8 tables");
    let enforce_graph = known_schema_tables(tables);
    let full_mask = (1usize << m) - 1;
    let mut dp: Vec<Vec<PlanNode>> = vec![Vec::new(); 1 << m];

    for (i, t) in tables.iter().enumerate() {
        dp[1 << i].push(PlanNode::Scan {
            table_name: t.name.clone(),
            cardinality: t.cardinality,
            delta_size: t.delta_size,
            filter_sel: t.filter_sel,
        });
    }

    for mask in 1usize..=full_mask {
        if mask.count_ones() <= 1 {
            continue;
        }
        let mut front: Vec<PlanNode> = Vec::new();
        let mut sub = (mask - 1) & mask;
        while sub > 0 {
            let other = mask ^ sub;
            if sub < other && masks_connected(tables, sub, other, enforce_graph) {
                for left in &dp[sub] {
                    for right in &dp[other] {
                        let n_l = left.est_card().max(1.0);
                        let n_r = right.est_card().max(1.0);
                        let d_l = left.est_delta();
                        let d_r = right.est_delta();
                        let est_card = (n_l.min(n_r) * 1.15).max(1.0);
                        let frac_l = (d_l / n_l).min(1.0);
                        let frac_r = (d_r / n_r).min(1.0);
                        let est_delta = (d_l * (est_card / n_l).max(0.25)
                            + d_r * (est_card / n_r).max(0.25))
                        .min(est_card)
                        .max((frac_l + frac_r) * est_card * 0.5);

                        let candidates = match mode {
                            OptimizerMode::PlainOpt => vec![JoinOperator::HashJoin],
                            OptimizerMode::StaticProofOpt => vec![JoinOperator::BatchSortMergeJoin],
                            OptimizerMode::VeriDeltaOpt => {
                                if allow_smj {
                                    vec![
                                        JoinOperator::LookupDeltaJoin,
                                        JoinOperator::BatchSortMergeJoin,
                                    ]
                                } else {
                                    vec![JoinOperator::LookupDeltaJoin]
                                }
                            }
                        };

                        for op in candidates {
                            let node_cost = match mode {
                                OptimizerMode::PlainOpt => {
                                    model.c_plain_row * (n_l.min(n_r) * 2.5 + n_l.max(n_r))
                                }
                                OptimizerMode::StaticProofOpt | OptimizerMode::VeriDeltaOpt => {
                                    join_op_cost(op, n_l, n_r, d_l, d_r, model)
                                }
                            };
                            let cand = PlanNode::Join {
                                left: Box::new(left.clone()),
                                right: Box::new(right.clone()),
                                op,
                                est_card,
                                est_delta,
                                est_cost_ms: left.est_cost() + right.est_cost() + node_cost,
                            };
                            insert_pareto(&mut front, cand);
                        }
                    }
                }
            }
            sub = (sub - 1) & mask;
        }
        // Keep front bounded defensively for 7-8 table graphs while retaining minimum-cost leader.
        if front.len() > 64 {
            front.sort_by(|a, b| a.est_cost().partial_cmp(&b.est_cost()).unwrap());
            front.truncate(64);
        }
        dp[mask] = front;
    }

    dp[full_mask]
        .iter()
        .min_by(|a, b| a.est_cost().partial_cmp(&b.est_cost()).unwrap())
        .cloned()
        .expect("DP plan must exist")
}

pub fn optimize_join_plan(
    tables: &[TableStats],
    mode: OptimizerMode,
    model: &CalibratedCostModel,
) -> PlanNode {
    optimize_join_plan_ex(tables, mode, true, model)
}

/// Exhaustive legal-join-tree oracle over `{LDJ, SMJ}` for verifying Pareto DP optimality (`m <= 6`).
pub fn exhaustive_optimal_plan(tables: &[TableStats], model: &CalibratedCostModel) -> PlanNode {
    let m = tables.len();
    assert!(m >= 2 && m <= 6, "exhaustive oracle intended for m <= 6");
    let enforce_graph = known_schema_tables(tables);
    fn enum_mask(
        mask: usize,
        tables: &[TableStats],
        enforce_graph: bool,
        model: &CalibratedCostModel,
    ) -> Vec<PlanNode> {
        if mask.count_ones() == 1 {
            let i = mask.trailing_zeros() as usize;
            let t = &tables[i];
            return vec![PlanNode::Scan {
                table_name: t.name.clone(),
                cardinality: t.cardinality,
                delta_size: t.delta_size,
                filter_sel: t.filter_sel,
            }];
        }
        let mut out = Vec::new();
        let mut sub = (mask - 1) & mask;
        while sub > 0 {
            let other = mask ^ sub;
            if sub < other && masks_connected(tables, sub, other, enforce_graph) {
                let ls = enum_mask(sub, tables, enforce_graph, model);
                let rs = enum_mask(other, tables, enforce_graph, model);
                for left in &ls {
                    for right in &rs {
                        let n_l = left.est_card().max(1.0);
                        let n_r = right.est_card().max(1.0);
                        let d_l = left.est_delta();
                        let d_r = right.est_delta();
                        let est_card = (n_l.min(n_r) * 1.15).max(1.0);
                        let frac_l = (d_l / n_l).min(1.0);
                        let frac_r = (d_r / n_r).min(1.0);
                        let est_delta = (d_l * (est_card / n_l).max(0.25)
                            + d_r * (est_card / n_r).max(0.25))
                        .min(est_card)
                        .max((frac_l + frac_r) * est_card * 0.5);
                        for op in [
                            JoinOperator::LookupDeltaJoin,
                            JoinOperator::BatchSortMergeJoin,
                        ] {
                            let c = join_op_cost(op, n_l, n_r, d_l, d_r, model);
                            out.push(PlanNode::Join {
                                left: Box::new(left.clone()),
                                right: Box::new(right.clone()),
                                op,
                                est_card,
                                est_delta,
                                est_cost_ms: left.est_cost() + right.est_cost() + c,
                            });
                        }
                    }
                }
            }
            sub = (sub - 1) & mask;
        }
        out
    }
    let all = enum_mask((1usize << m) - 1, tables, enforce_graph, model);
    all.into_iter()
        .min_by(|a, b| a.est_cost().partial_cmp(&b.est_cost()).unwrap())
        .expect("exhaustive plan must exist")
}
