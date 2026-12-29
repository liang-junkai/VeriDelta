use ark_bn254::{Fr, G1Affine};
use ark_ff::{batch_inversion, One, Zero};
use ark_poly::{univariate::DensePolynomial, DenseUVPolynomial, EvaluationDomain};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use std::collections::BTreeMap;

use crate::commit::KzgSrs;
use crate::types::FsTranscript;

/// 12-bit limb range table size (`T = [0, 2^12 - 1] = [0, 4095]`).
/// Six 12-bit limbs cover 72 bits >= 64 bits for full unsigned 64-bit SQL integers.
pub const RANGE_TABLE_BITS: u32 = 12;
pub const RANGE_TABLE_SIZE: usize = 1 << 12; // 4096
pub const LIMBS_PER_U64: usize = 6;
pub const FILTER_LIMBS: usize = 24; // 4 range bounds * 6 limbs
pub const GAP_LIMBS: usize = 12;    // 2 gap diffs * 6 limbs
pub const ROWS_PER_FILTER_CHUNK: usize = RANGE_TABLE_SIZE / FILTER_LIMBS; // 170 (170*24 = 4080 <= 4096)

/// Precomputed verifier-known fixed LogUp range table over `[0, 2^12)`.
#[derive(Clone)]
pub struct FixedRangeTable {
    pub values: Vec<Fr>,
    pub table_poly: DensePolynomial<Fr>,
    pub table_comm: G1Affine,
}

impl FixedRangeTable {
    pub fn new(srs: &KzgSrs) -> Self {
        let n = srs.domain.size();
        assert!(
            n >= RANGE_TABLE_SIZE,
            "SRS domain ({}) must be >= RANGE_TABLE_SIZE ({})",
            n,
            RANGE_TABLE_SIZE
        );
        let mut values = Vec::with_capacity(n);
        for i in 0..n {
            values.push(Fr::from((i.min(RANGE_TABLE_SIZE - 1)) as u64));
        }
        let table_comm = srs.commit_evals(&values);
        let table_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&values));
        Self {
            values,
            table_poly,
            table_comm,
        }
    }

    pub fn count_mults(&self, limb_vals: &[u16]) -> Vec<u64> {
        let mut mults = vec![0u64; self.values.len()];
        for &v in limb_vals {
            assert!((v as usize) < RANGE_TABLE_SIZE, "limb {} exceeds 12-bit range", v);
            mults[v as usize] += 1;
        }
        mults
    }
}

/// Hardened LogUp lookup proof with:
///  - pairing-checked `X^{max_deg - (|H| - 1)}` degree-bound shift (`comm_iq_shift`, `comm_it_shift`),
///  - Fiat-Shamir-absorbed constant-term sumcheck openings (`inv_q(0)`, `inv_t(0)`),
///  - 2-pairing batched `z`-point verification.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct LogUpProof {
    pub num_queries: usize,
    pub num_distinct: usize,
    pub comm_queries: G1Affine,
    pub comm_table_vals: G1Affine,
    pub comm_mults: G1Affine,
    pub comm_inv_q: G1Affine,
    pub comm_inv_t: G1Affine,
    pub sum_q: Fr,
    pub sum_t: Fr,
    pub comm_iq_shift: G1Affine,
    pub comm_it_shift: G1Affine,
    pub eval_inv_q_zero: Fr,
    pub eval_inv_t_zero: Fr,
    pub open_inv_q_zero: G1Affine,
    pub open_inv_t_zero: G1Affine,
    pub eval_point: Fr,
    pub eval_q: Fr,
    pub eval_tv: Fr,
    pub eval_m: Fr,
    pub eval_inv_q: Fr,
    pub eval_inv_t: Fr,
    pub open_q: G1Affine,
    pub open_tv: G1Affine,
    pub open_m: G1Affine,
    pub open_inv_q: G1Affine,
    pub open_inv_t: G1Affine,
    pub comm_hq: G1Affine,
    pub eval_hq: Fr,
    pub open_hq: G1Affine,
    pub comm_ht: G1Affine,
    pub eval_ht: Fr,
    pub open_ht: G1Affine,
}

fn shift_poly(poly: &DensePolynomial<Fr>, shift: usize) -> DensePolynomial<Fr> {
    if poly.coeffs.is_empty() || poly.is_zero() {
        return DensePolynomial::from_coefficients_vec(vec![]);
    }
    let mut c = vec![Fr::zero(); shift + poly.coeffs.len()];
    c[shift..].copy_from_slice(&poly.coeffs);
    DensePolynomial::from_coefficients_vec(c)
}

#[allow(clippy::too_many_arguments)]
fn finalize_logup_proof(
    num_queries: usize,
    num_distinct: usize,
    q_evals: &[Fr],
    tv_evals: &[Fr],
    m_evals: &[Fr],
    comm_queries: G1Affine,
    comm_table_vals: G1Affine,
    comm_mults: G1Affine,
    tv_poly_opt: Option<&DensePolynomial<Fr>>,
    srs: &KzgSrs,
    transcript: &mut FsTranscript,
) -> LogUpProof {
    let n = srs.domain.size();
    transcript.absorb_u64(b"logup_nq", num_queries as u64);
    transcript.absorb_u64(b"logup_nd", num_distinct as u64);
    transcript.absorb_g1(b"logup_cq", &comm_queries);
    transcript.absorb_g1(b"logup_ct", &comm_table_vals);
    transcript.absorb_g1(b"logup_cm", &comm_mults);

    let gamma = transcript.challenge_fr(b"logup_gamma");

    let mut den_q: Vec<Fr> = q_evals.iter().map(|&q| gamma + q).collect();
    batch_inversion(&mut den_q);
    let mut inv_q_evals = vec![Fr::zero(); n];
    let mut sum_q = Fr::zero();
    for i in 0..num_queries {
        inv_q_evals[i] = den_q[i];
        sum_q += den_q[i];
    }

    let mut den_t: Vec<Fr> = tv_evals.iter().map(|&t| gamma + t).collect();
    batch_inversion(&mut den_t);
    let mut inv_t_evals = vec![Fr::zero(); n];
    let mut sum_t = Fr::zero();
    for i in 0..num_distinct {
        let term = m_evals[i] * den_t[i];
        inv_t_evals[i] = term;
        sum_t += term;
    }
    debug_assert_eq!(sum_q, sum_t, "LogUp multiset sum mismatch");

    let comm_inv_q = srs.commit_evals(&inv_q_evals);
    let comm_inv_t = srs.commit_evals(&inv_t_evals);
    transcript.absorb_g1(b"logup_ciq", &comm_inv_q);
    transcript.absorb_g1(b"logup_cit", &comm_inv_t);
    transcript.absorb_fr(b"logup_sq", &sum_q);
    transcript.absorb_fr(b"logup_st", &sum_t);

    let q_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(q_evals));
    let owned_tv;
    let tv_poly = match tv_poly_opt {
        Some(p) => p,
        None => {
            owned_tv = DensePolynomial::from_coefficients_vec(srs.domain.ifft(tv_evals));
            &owned_tv
        }
    };
    let m_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(m_evals));
    let iq_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&inv_q_evals));
    let it_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&inv_t_evals));

    let one_poly = DensePolynomial::from_coefficients_vec(vec![Fr::one()]);
    let gamma_poly = DensePolynomial::from_coefficients_vec(vec![gamma]);

    let nq_poly = if num_queries == n {
        &(&iq_poly * &(&gamma_poly + &q_poly)) - &one_poly
    } else {
        let mut sq_evals = vec![Fr::zero(); n];
        for x in sq_evals.iter_mut().take(num_queries) {
            *x = Fr::one();
        }
        let sq_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&sq_evals));
        &(&iq_poly * &(&gamma_poly + &q_poly)) - &sq_poly
    };

    let nt_poly = if num_distinct == n {
        &(&it_poly * &(&gamma_poly + tv_poly)) - &m_poly
    } else {
        let mut st_evals = vec![Fr::zero(); n];
        for x in st_evals.iter_mut().take(num_distinct) {
            *x = Fr::one();
        }
        let st_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&st_evals));
        &(&it_poly * &(&gamma_poly + tv_poly)) - &(&m_poly * &st_poly)
    };

    let (hq_poly, rem_q) = nq_poly
        .divide_by_vanishing_poly(srs.domain)
        .expect("vanishing division must succeed");
    let (ht_poly, rem_t) = nt_poly
        .divide_by_vanishing_poly(srs.domain)
        .expect("vanishing division must succeed");
    debug_assert!(rem_q.is_zero() && rem_t.is_zero());

    let comm_hq = srs.commit_poly(&hq_poly);
    let comm_ht = srs.commit_poly(&ht_poly);
    transcript.absorb_g1(b"logup_hq", &comm_hq);
    transcript.absorb_g1(b"logup_ht", &comm_ht);

    let shift = srs.max_degree - (n - 1);
    let iq_shift_poly = shift_poly(&iq_poly, shift);
    let it_shift_poly = shift_poly(&it_poly, shift);
    let comm_iq_shift = srs.commit_poly(&iq_shift_poly);
    let comm_it_shift = srs.commit_poly(&it_shift_poly);
    transcript.absorb_g1(b"logup_iqs", &comm_iq_shift);
    transcript.absorb_g1(b"logup_its", &comm_it_shift);

    // Compute and absorb univariate sumcheck constant-term openings BEFORE squeezing `z`.
    let (eval_inv_q_zero, open_inv_q_zero) = srs.open_poly(&iq_poly, Fr::zero());
    let (eval_inv_t_zero, open_inv_t_zero) = srs.open_poly(&it_poly, Fr::zero());
    transcript.absorb_fr(b"logup_eq0", &eval_inv_q_zero);
    transcript.absorb_fr(b"logup_et0", &eval_inv_t_zero);
    transcript.absorb_g1(b"logup_oq0", &open_inv_q_zero);
    transcript.absorb_g1(b"logup_ot0", &open_inv_t_zero);

    let mut z = transcript.challenge_fr(b"logup_eval_z");
    if srs.domain.evaluate_vanishing_polynomial(z).is_zero() {
        z += Fr::from(7u64);
    }

    let (eval_q, open_q) = srs.open_poly(&q_poly, z);
    let (eval_tv, open_tv) = srs.open_poly(tv_poly, z);
    let (eval_m, open_m) = srs.open_poly(&m_poly, z);
    let (eval_inv_q, open_inv_q) = srs.open_poly(&iq_poly, z);
    let (eval_inv_t, open_inv_t) = srs.open_poly(&it_poly, z);
    let (eval_hq, open_hq) = srs.open_poly(&hq_poly, z);
    let (eval_ht, open_ht) = srs.open_poly(&ht_poly, z);

    // Keep transcript synchronized with verifier's pairing-batch challenges.
    let _zeta = transcript.challenge_fr(b"logup_shift_zeta");
    let _eta_zero = transcript.challenge_fr(b"logup_zero_eta");
    let _eta = transcript.challenge_fr(b"logup_batch_eta");

    LogUpProof {
        num_queries,
        num_distinct,
        comm_queries,
        comm_table_vals,
        comm_mults,
        comm_inv_q,
        comm_inv_t,
        sum_q,
        sum_t,
        comm_iq_shift,
        comm_it_shift,
        eval_inv_q_zero,
        eval_inv_t_zero,
        open_inv_q_zero,
        open_inv_t_zero,
        eval_point: z,
        eval_q,
        eval_tv,
        eval_m,
        eval_inv_q,
        eval_inv_t,
        open_q,
        open_tv,
        open_m,
        open_inv_q,
        open_inv_t,
        comm_hq,
        eval_hq,
        open_hq,
        comm_ht,
        eval_ht,
        open_ht,
    }
}

/// Prove LogUp range membership of 12-bit limbs against the verifier-known `FixedRangeTable`.
pub fn prove_logup_fixed(
    limb_vals: &[u16],
    range_table: &FixedRangeTable,
    srs: &KzgSrs,
    transcript: &mut FsTranscript,
) -> LogUpProof {
    let n = srs.domain.size();
    let num_queries = limb_vals.len();
    assert!(
        num_queries <= n,
        "LogUp queries ({}) exceed SRS domain ({})",
        num_queries,
        n
    );
    let mut q_evals = vec![Fr::zero(); n];
    for (i, &v) in limb_vals.iter().enumerate() {
        assert!((v as usize) < RANGE_TABLE_SIZE);
        q_evals[i] = Fr::from(v as u64);
    }
    let mults = range_table.count_mults(limb_vals);
    let mut m_evals = vec![Fr::zero(); n];
    for (i, &m) in mults.iter().enumerate() {
        m_evals[i] = Fr::from(m);
    }
    let comm_queries = srs.commit_evals(&q_evals);
    let comm_mults = srs.commit_evals(&m_evals);

    finalize_logup_proof(
        num_queries,
        n,
        &q_evals,
        &range_table.values,
        &m_evals,
        comm_queries,
        range_table.table_comm,
        comm_mults,
        Some(&range_table.table_poly),
        srs,
        transcript,
    )
}

/// Generic LogUp proof for caller-supplied active table.
pub fn prove_logup(
    queries: &[Fr],
    active_table: &[Fr],
    mults: &[u64],
    srs: &KzgSrs,
    transcript: &mut FsTranscript,
) -> LogUpProof {
    assert_eq!(active_table.len(), mults.len());
    let num_queries = queries.len();
    let num_distinct = active_table.len();
    let n = srs.domain.size();
    assert!(num_queries <= n && num_distinct <= n);

    let mut q_evals = vec![Fr::zero(); n];
    q_evals[..num_queries].copy_from_slice(queries);
    let mut tv_evals = vec![Fr::zero(); n];
    tv_evals[..num_distinct].copy_from_slice(active_table);
    let mut m_evals = vec![Fr::zero(); n];
    for (i, &m) in mults.iter().enumerate() {
        m_evals[i] = Fr::from(m);
    }
    let comm_queries = srs.commit_evals(&q_evals);
    let comm_table_vals = srs.commit_evals(&tv_evals);
    let comm_mults = srs.commit_evals(&m_evals);

    finalize_logup_proof(
        num_queries,
        num_distinct,
        &q_evals,
        &tv_evals,
        &m_evals,
        comm_queries,
        comm_table_vals,
        comm_mults,
        None,
        srs,
        transcript,
    )
}

/// Verify a LogUpProof with pairing-checked degree bounds and Fiat-Shamir-bound sumcheck openings.
pub fn verify_logup(
    proof: &LogUpProof,
    expected_table_comm: Option<G1Affine>,
    srs: &KzgSrs,
    transcript: &mut FsTranscript,
) -> bool {
    let n = srs.domain.size();
    if proof.num_queries > n || proof.num_distinct > n {
        return false;
    }
    if let Some(exp_ct) = expected_table_comm {
        if proof.comm_table_vals != exp_ct {
            return false;
        }
    }
    let n_fr = Fr::from(n as u64);
    if proof.sum_q != proof.sum_t
        || proof.sum_q != n_fr * proof.eval_inv_q_zero
        || proof.sum_t != n_fr * proof.eval_inv_t_zero
    {
        return false;
    }

    transcript.absorb_u64(b"logup_nq", proof.num_queries as u64);
    transcript.absorb_u64(b"logup_nd", proof.num_distinct as u64);
    transcript.absorb_g1(b"logup_cq", &proof.comm_queries);
    transcript.absorb_g1(b"logup_ct", &proof.comm_table_vals);
    transcript.absorb_g1(b"logup_cm", &proof.comm_mults);
    let gamma = transcript.challenge_fr(b"logup_gamma");

    transcript.absorb_g1(b"logup_ciq", &proof.comm_inv_q);
    transcript.absorb_g1(b"logup_cit", &proof.comm_inv_t);
    transcript.absorb_fr(b"logup_sq", &proof.sum_q);
    transcript.absorb_fr(b"logup_st", &proof.sum_t);
    transcript.absorb_g1(b"logup_hq", &proof.comm_hq);
    transcript.absorb_g1(b"logup_ht", &proof.comm_ht);
    transcript.absorb_g1(b"logup_iqs", &proof.comm_iq_shift);
    transcript.absorb_g1(b"logup_its", &proof.comm_it_shift);
    transcript.absorb_fr(b"logup_eq0", &proof.eval_inv_q_zero);
    transcript.absorb_fr(b"logup_et0", &proof.eval_inv_t_zero);
    transcript.absorb_g1(b"logup_oq0", &proof.open_inv_q_zero);
    transcript.absorb_g1(b"logup_ot0", &proof.open_inv_t_zero);

    let mut z = transcript.challenge_fr(b"logup_eval_z");
    if srs.domain.evaluate_vanishing_polynomial(z).is_zero() {
        z += Fr::from(7u64);
    }
    if z != proof.eval_point {
        return false;
    }

    let zeta = transcript.challenge_fr(b"logup_shift_zeta");
    let eta_zero = transcript.challenge_fr(b"logup_zero_eta");
    let eta = transcript.challenge_fr(b"logup_batch_eta");

    // 1. Pairing-checked degree bound: deg(inv_q), deg(inv_t) <= |H| - 1 (2 pairings).
    if !srs.verify_batched_degree_shift(
        &[proof.comm_inv_q, proof.comm_inv_t],
        &[proof.comm_iq_shift, proof.comm_it_shift],
        zeta,
    ) {
        return false;
    }

    // 2. Batched constant-term openings at X = 0 (2 pairings).
    if !srs.verify_batched_same_point(
        &[proof.comm_inv_q, proof.comm_inv_t],
        Fr::zero(),
        &[proof.eval_inv_q_zero, proof.eval_inv_t_zero],
        &[proof.open_inv_q_zero, proof.open_inv_t_zero],
        eta_zero,
    ) {
        return false;
    }

    // 3. Vanishing quotient identities at Fiat-Shamir point z.
    let zh_z = srs.domain.evaluate_vanishing_polynomial(z);
    let (sq_z, st_z) = if proof.num_queries == n && proof.num_distinct == n {
        (Fr::one(), Fr::one())
    } else {
        let lag_at_z = srs.domain.evaluate_all_lagrange_coefficients(z);
        let sq = if proof.num_queries == n {
            Fr::one()
        } else {
            lag_at_z[..proof.num_queries].iter().copied().sum()
        };
        let st = if proof.num_distinct == n {
            Fr::one()
        } else {
            lag_at_z[..proof.num_distinct].iter().copied().sum()
        };
        (sq, st)
    };

    let lhs_q = proof.eval_inv_q * (gamma + proof.eval_q) - sq_z;
    if lhs_q != proof.eval_hq * zh_z {
        return false;
    }
    let lhs_t = proof.eval_inv_t * (gamma + proof.eval_tv) - proof.eval_m * st_z;
    if lhs_t != proof.eval_ht * zh_z {
        return false;
    }

    // 4. Batched KZG opening verification at z (2 pairings).
    srs.verify_batched_same_point(
        &[
            proof.comm_queries,
            proof.comm_table_vals,
            proof.comm_mults,
            proof.comm_inv_q,
            proof.comm_inv_t,
            proof.comm_hq,
            proof.comm_ht,
        ],
        z,
        &[
            proof.eval_q,
            proof.eval_tv,
            proof.eval_m,
            proof.eval_inv_q,
            proof.eval_inv_t,
            proof.eval_hq,
            proof.eval_ht,
        ],
        &[
            proof.open_q,
            proof.open_tv,
            proof.open_m,
            proof.open_inv_q,
            proof.open_inv_t,
            proof.open_hq,
            proof.open_ht,
        ],
        eta,
    )
}

/// Decompose a non-negative u64 into six 12-bit limbs (little-endian; 6 * 12 = 72 >= 64 bits).
#[inline]
pub fn decompose_u64_limbs(v: u64) -> [u16; LIMBS_PER_U64] {
    [
        (v & 0x0FFF) as u16,
        ((v >> 12) & 0x0FFF) as u16,
        ((v >> 24) & 0x0FFF) as u16,
        ((v >> 36) & 0x0FFF) as u16,
        ((v >> 48) & 0x0FFF) as u16,
        ((v >> 60) & 0x0FFF) as u16,
    ]
}

/// Append all 24 range-filter limbs (`date_lo, date_hi, val_lo, val_hi`) for a matching row.
#[inline]
pub fn push_filter_limbs(out: &mut Vec<u16>, attr_date: u64, val: i64, date_lo: u64, date_hi: u64, val_lo: i64, val_hi: i64) {
    let dl = attr_date.saturating_sub(date_lo);
    let dh = date_hi.saturating_sub(attr_date);
    let vl = (val as i128 - val_lo as i128).max(0) as u64;
    let vh = (val_hi as i128 - val as i128).max(0) as u64;
    for v in [dl, dh, vl, vh] {
        out.extend_from_slice(&decompose_u64_limbs(v));
    }
}

/// Reconstruct u64 from six 12-bit limbs inside BN254 Fr.
#[inline]
pub fn reconstruct_limbs_fr(limbs: &[u16; LIMBS_PER_U64]) -> Fr {
    let mut acc = Fr::zero();
    let mut shift = Fr::one();
    let base = Fr::from(1u64 << RANGE_TABLE_BITS);
    for &l in limbs {
        acc += Fr::from(l as u64) * shift;
        shift *= base;
    }
    acc
}

/// Helper: verify strict gap `k_cur < q < k_next` and return 12-bit limb witnesses.
pub fn encode_strict_gap_limbs(k_cur: u64, q: u64, k_next: u64) -> Option<[u16; GAP_LIMBS]> {
    if !(q > k_cur && q < k_next) {
        return None;
    }
    let l1 = decompose_u64_limbs(q - k_cur - 1);
    let l2 = decompose_u64_limbs(k_next - q - 1);
    let mut out = [0u16; GAP_LIMBS];
    out[..6].copy_from_slice(&l1);
    out[6..].copy_from_slice(&l2);
    Some(out)
}

/// Grand-Product permutation check certifying `output` is a permutation of `input`.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct PermutationProof {
    pub num_items: usize,
    pub comm_in: G1Affine,
    pub comm_out: G1Affine,
    pub comm_acc: G1Affine,
    pub comm_h: G1Affine,
    pub eval_point: Fr,
    pub eval_in: Fr,
    pub eval_out: Fr,
    pub eval_acc: Fr,
    pub eval_acc_next: Fr,
    pub eval_h: Fr,
    pub open_in: G1Affine,
    pub open_out: G1Affine,
    pub open_acc: G1Affine,
    pub open_acc_next: G1Affine,
    pub open_h: G1Affine,
}

pub fn prove_permutation(
    input: &[Fr],
    output: &[Fr],
    srs: &KzgSrs,
    transcript: &mut FsTranscript,
) -> PermutationProof {
    assert_eq!(input.len(), output.len());
    let num_items = input.len();
    let n = srs.domain.size();
    assert!(num_items <= n);

    let mut in_evals = vec![Fr::zero(); n];
    in_evals[..num_items].copy_from_slice(input);
    let mut out_evals = vec![Fr::zero(); n];
    out_evals[..num_items].copy_from_slice(output);

    let comm_in = srs.commit_evals(&in_evals);
    let comm_out = srs.commit_evals(&out_evals);
    transcript.absorb_u64(b"perm_len", num_items as u64);
    transcript.absorb_g1(b"perm_in", &comm_in);
    transcript.absorb_g1(b"perm_out", &comm_out);

    let beta = transcript.challenge_fr(b"perm_beta");

    let mut dens: Vec<Fr> = (0..n)
        .map(|i| {
            if i < num_items {
                beta + out_evals[i]
            } else {
                Fr::one()
            }
        })
        .collect();
    batch_inversion(&mut dens);

    let mut acc = vec![Fr::one(); n];
    for i in 0..(n - 1) {
        if i < num_items {
            acc[i + 1] = acc[i] * (beta + in_evals[i]) * dens[i];
        } else {
            acc[i + 1] = acc[i];
        }
    }
    let comm_acc = srs.commit_evals(&acc);
    transcript.absorb_g1(b"perm_acc", &comm_acc);

    let in_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&in_evals));
    let out_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&out_evals));
    let acc_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&acc));

    let omega = srs.domain.element(1);
    let mut acc_next_coeffs = acc_poly.coeffs.clone();
    let mut w_pow = Fr::one();
    for c in acc_next_coeffs.iter_mut() {
        *c *= w_pow;
        w_pow *= omega;
    }
    let acc_next_poly = DensePolynomial::from_coefficients_vec(acc_next_coeffs);

    let mut mask_evals = vec![Fr::zero(); n];
    for x in mask_evals.iter_mut().take(num_items) {
        *x = Fr::one();
    }
    let mask_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&mask_evals));
    let one_poly = DensePolynomial::from_coefficients_vec(vec![Fr::one()]);
    let beta_poly = DensePolynomial::from_coefficients_vec(vec![beta]);

    let active_term = &mask_poly
        * &(&(&acc_next_poly * &(&beta_poly + &out_poly))
            - &(&acc_poly * &(&beta_poly + &in_poly)));
    let pad_term = &(&one_poly - &mask_poly) * &(&acc_next_poly - &acc_poly);
    let mut l0_evals = vec![Fr::zero(); n];
    l0_evals[0] = Fr::one();
    let l0_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&l0_evals));
    let boundary_term = &l0_poly * &(&acc_poly - &one_poly);
    let constraint = &(&active_term + &pad_term) + &boundary_term;
    let (h_poly, rem) = constraint
        .divide_by_vanishing_poly(srs.domain)
        .expect("vanishing division must succeed");
    debug_assert!(rem.is_zero());

    let comm_h = srs.commit_poly(&h_poly);
    transcript.absorb_g1(b"perm_h", &comm_h);

    let mut z = transcript.challenge_fr(b"perm_z");
    if srs.domain.evaluate_vanishing_polynomial(z).is_zero() {
        z += Fr::from(11u64);
    }

    let (eval_in, open_in) = srs.open_poly(&in_poly, z);
    let (eval_out, open_out) = srs.open_poly(&out_poly, z);
    let (eval_acc, open_acc) = srs.open_poly(&acc_poly, z);
    let (eval_acc_next, open_acc_next) = srs.open_poly(&acc_poly, z * omega);
    let (eval_h, open_h) = srs.open_poly(&h_poly, z);
    let _eta = transcript.challenge_fr(b"perm_eta");

    PermutationProof {
        num_items,
        comm_in,
        comm_out,
        comm_acc,
        comm_h,
        eval_point: z,
        eval_in,
        eval_out,
        eval_acc,
        eval_acc_next,
        eval_h,
        open_in,
        open_out,
        open_acc,
        open_acc_next,
        open_h,
    }
}

pub fn verify_permutation(
    proof: &PermutationProof,
    srs: &KzgSrs,
    transcript: &mut FsTranscript,
) -> bool {
    let n = srs.domain.size();
    if proof.num_items > n {
        return false;
    }
    transcript.absorb_u64(b"perm_len", proof.num_items as u64);
    transcript.absorb_g1(b"perm_in", &proof.comm_in);
    transcript.absorb_g1(b"perm_out", &proof.comm_out);
    let beta = transcript.challenge_fr(b"perm_beta");
    transcript.absorb_g1(b"perm_acc", &proof.comm_acc);
    transcript.absorb_g1(b"perm_h", &proof.comm_h);

    let mut z = transcript.challenge_fr(b"perm_z");
    if srs.domain.evaluate_vanishing_polynomial(z).is_zero() {
        z += Fr::from(11u64);
    }
    if z != proof.eval_point {
        return false;
    }

    let omega = srs.domain.element(1);
    let zh_z = srs.domain.evaluate_vanishing_polynomial(z);
    let lag = srs.domain.evaluate_all_lagrange_coefficients(z);
    let mask_z: Fr = lag[..proof.num_items].iter().copied().sum();
    let l0_z = lag[0];

    let lhs = mask_z
        * (proof.eval_acc_next * (beta + proof.eval_out)
            - proof.eval_acc * (beta + proof.eval_in))
        + (Fr::one() - mask_z) * (proof.eval_acc_next - proof.eval_acc)
        + l0_z * (proof.eval_acc - Fr::one());
    if lhs != proof.eval_h * zh_z {
        return false;
    }

    let eta = transcript.challenge_fr(b"perm_eta");
    let same_ok = srs.verify_batched_same_point(
        &[proof.comm_in, proof.comm_out, proof.comm_acc, proof.comm_h],
        z,
        &[proof.eval_in, proof.eval_out, proof.eval_acc, proof.eval_h],
        &[proof.open_in, proof.open_out, proof.open_acc, proof.open_h],
        eta,
    );
    if !same_ok {
        return false;
    }
    srs.verify_opening(proof.comm_acc, z * omega, proof.eval_acc_next, proof.open_acc_next)
}

/// Verified permutation + non-decreasing monotonicity proof over `m <= |H|/2` keys in `[0, 2^24)`.
/// Uses `omega^{|H|/2} = -1` so a single LogUp proof `diff_logup` certifies both 12-bit halves of
/// every adjacent difference `sorted[i+1] - sorted[i] = Q(omega^i) + 4096 * Q(-omega^i)`.
/// Boundary KZG openings at `omega^0` and `omega^{m-1}` certify `0 <= first_val <= last_val < 2^24`,
/// closing modular wraparound attacks (`[r-5, 2]`) and binding cross-chunk ordering.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct MonotonicSortProof {
    pub perm_proof: PermutationProof,
    pub diff_logup: LogUpProof,
    pub comm_mono_h: G1Affine,
    pub eval_point: Fr,
    pub eval_s: Fr,
    pub eval_s_next: Fr,
    pub eval_q: Fr,
    pub eval_q_neg: Fr,
    pub eval_h_mono: Fr,
    pub open_s: G1Affine,
    pub open_s_next: G1Affine,
    pub open_q: G1Affine,
    pub open_q_neg: G1Affine,
    pub open_h_mono: G1Affine,
    pub first_val: u64,
    pub last_val: u64,
    pub open_first: G1Affine,
    pub open_last: G1Affine,
}

pub fn prove_sorted_permutation(
    unsorted_u64: &[u64],
    sorted_u64: &[u64],
    srs: &KzgSrs,
    range_table: &FixedRangeTable,
    transcript: &mut FsTranscript,
) -> MonotonicSortProof {
    let n = srs.domain.size();
    let half = n / 2;
    assert_eq!(unsorted_u64.len(), sorted_u64.len());
    assert!(unsorted_u64.len() <= half, "sorted chunk ({}) exceeds |H|/2 ({})", unsorted_u64.len(), half);
    for &k in unsorted_u64.iter().chain(sorted_u64.iter()) {
        assert!(k < (1u64 << 24), "key {} exceeds 24-bit monotonic sort bound", k);
    }

    let (u_vec, s_vec): (Vec<u64>, Vec<u64>) = if unsorted_u64.is_empty() {
        (vec![0u64], vec![0u64])
    } else {
        (unsorted_u64.to_vec(), sorted_u64.to_vec())
    };
    let m = u_vec.len();
    let u_fr: Vec<Fr> = u_vec.iter().map(|&k| Fr::from(k)).collect();
    let s_fr: Vec<Fr> = s_vec.iter().map(|&k| Fr::from(k)).collect();

    let perm_proof = prove_permutation(&u_fr, &s_fr, srs, transcript);

    let mut diff_limbs = vec![0u16; n];
    for i in 0..m.saturating_sub(1) {
        assert!(s_vec[i + 1] >= s_vec[i], "sorted_u64 is not non-decreasing at index {}", i);
        let d = s_vec[i + 1] - s_vec[i];
        diff_limbs[i] = (d & 0x0FFF) as u16;
        diff_limbs[i + half] = ((d >> 12) & 0x0FFF) as u16;
    }
    let diff_logup = prove_logup_fixed(&diff_limbs, range_table, srs, transcript);

    let mut s_evals = vec![Fr::zero(); n];
    s_evals[..m].copy_from_slice(&s_fr);
    let q_evals: Vec<Fr> = diff_limbs.iter().map(|&v| Fr::from(v as u64)).collect();

    let s_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&s_evals));
    let q_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&q_evals));

    let omega = srs.domain.element(1);
    let mut s_next_coeffs = s_poly.coeffs.clone();
    let mut w_pow = Fr::one();
    for c in s_next_coeffs.iter_mut() {
        *c *= w_pow;
        w_pow *= omega;
    }
    let s_next_poly = DensePolynomial::from_coefficients_vec(s_next_coeffs);

    let mut q_neg_coeffs = q_poly.coeffs.clone();
    for (k, c) in q_neg_coeffs.iter_mut().enumerate() {
        if k % 2 == 1 {
            *c = -*c;
        }
    }
    let q_neg_poly = DensePolynomial::from_coefficients_vec(q_neg_coeffs);

    let mut mask_evals = vec![Fr::zero(); n];
    for x in mask_evals.iter_mut().take(m.saturating_sub(1)) {
        *x = Fr::one();
    }
    let mask_poly = DensePolynomial::from_coefficients_vec(srs.domain.ifft(&mask_evals));
    let base_poly = DensePolynomial::from_coefficients_vec(vec![Fr::from(RANGE_TABLE_SIZE as u64)]);

    let diff_expr = &(&(&s_next_poly - &s_poly) - &q_poly) - &(&base_poly * &q_neg_poly);
    let constraint = &mask_poly * &diff_expr;
    let (h_mono_poly, rem) = constraint
        .divide_by_vanishing_poly(srs.domain)
        .expect("monotonicity vanishing division must succeed");
    debug_assert!(rem.is_zero());

    let comm_mono_h = srs.commit_poly(&h_mono_poly);
    transcript.absorb_g1(b"mono_h", &comm_mono_h);

    let mut z_mono = transcript.challenge_fr(b"mono_z");
    if srs.domain.evaluate_vanishing_polynomial(z_mono).is_zero() {
        z_mono += Fr::from(13u64);
    }

    let (eval_s, open_s) = srs.open_poly(&s_poly, z_mono);
    let (eval_s_next, open_s_next) = srs.open_poly(&s_poly, z_mono * omega);
    let (eval_q, open_q) = srs.open_poly(&q_poly, z_mono);
    let (eval_q_neg, open_q_neg) = srs.open_poly(&q_poly, -z_mono);
    let (eval_h_mono, open_h_mono) = srs.open_poly(&h_mono_poly, z_mono);

    let first_val = s_vec[0];
    let last_val = s_vec[m - 1];
    let (_, open_first) = srs.open_poly(&s_poly, Fr::one());
    let (_, open_last) = srs.open_poly(&s_poly, srs.domain.element(m - 1));

    for (lbl, f) in [
        (&b"mono_es"[..], &eval_s),
        (&b"mono_esn"[..], &eval_s_next),
        (&b"mono_eq"[..], &eval_q),
        (&b"mono_eqn"[..], &eval_q_neg),
        (&b"mono_eh"[..], &eval_h_mono),
    ] {
        transcript.absorb_fr(lbl, f);
    }
    transcript.absorb_u64(b"mono_first", first_val);
    transcript.absorb_u64(b"mono_last", last_val);
    for (lbl, p) in [
        (&b"mono_os"[..], &open_s),
        (&b"mono_osn"[..], &open_s_next),
        (&b"mono_oq"[..], &open_q),
        (&b"mono_oqn"[..], &open_q_neg),
        (&b"mono_oh"[..], &open_h_mono),
        (&b"mono_of"[..], &open_first),
        (&b"mono_ol"[..], &open_last),
    ] {
        transcript.absorb_g1(lbl, p);
    }
    let _eta_mono = transcript.challenge_fr(b"mono_eta");

    MonotonicSortProof {
        perm_proof,
        diff_logup,
        comm_mono_h,
        eval_point: z_mono,
        eval_s,
        eval_s_next,
        eval_q,
        eval_q_neg,
        eval_h_mono,
        open_s,
        open_s_next,
        open_q,
        open_q_neg,
        open_h_mono,
        first_val,
        last_val,
        open_first,
        open_last,
    }
}

pub fn verify_sorted_permutation(
    proof: &MonotonicSortProof,
    srs: &KzgSrs,
    range_table: &FixedRangeTable,
    transcript: &mut FsTranscript,
) -> bool {
    let n = srs.domain.size();
    let half = n / 2;
    let m = proof.perm_proof.num_items;
    if m == 0 || m > half || proof.diff_logup.num_queries != n {
        return false;
    }
    // Enforce exact 24-bit integer bounds on chunk endpoints (blocks mod-r wraparound `[r-5, 2]`).
    if proof.first_val >= (1u64 << 24)
        || proof.last_val >= (1u64 << 24)
        || proof.first_val > proof.last_val
    {
        return false;
    }
    if !verify_permutation(&proof.perm_proof, srs, transcript) {
        return false;
    }
    if !verify_logup(&proof.diff_logup, Some(range_table.table_comm), srs, transcript) {
        return false;
    }

    transcript.absorb_g1(b"mono_h", &proof.comm_mono_h);
    let mut z_mono = transcript.challenge_fr(b"mono_z");
    if srs.domain.evaluate_vanishing_polynomial(z_mono).is_zero() {
        z_mono += Fr::from(13u64);
    }
    if z_mono != proof.eval_point {
        return false;
    }

    let omega = srs.domain.element(1);
    let zh_z = srs.domain.evaluate_vanishing_polynomial(z_mono);
    let mask_z = if m <= 1 {
        Fr::zero()
    } else {
        let lag = srs.domain.evaluate_all_lagrange_coefficients(z_mono);
        lag[..(m - 1)].iter().copied().sum()
    };
    let lhs = mask_z
        * (proof.eval_s_next
            - proof.eval_s
            - proof.eval_q
            - Fr::from(RANGE_TABLE_SIZE as u64) * proof.eval_q_neg);
    if lhs != proof.eval_h_mono * zh_z {
        return false;
    }

    for (lbl, f) in [
        (&b"mono_es"[..], &proof.eval_s),
        (&b"mono_esn"[..], &proof.eval_s_next),
        (&b"mono_eq"[..], &proof.eval_q),
        (&b"mono_eqn"[..], &proof.eval_q_neg),
        (&b"mono_eh"[..], &proof.eval_h_mono),
    ] {
        transcript.absorb_fr(lbl, f);
    }
    transcript.absorb_u64(b"mono_first", proof.first_val);
    transcript.absorb_u64(b"mono_last", proof.last_val);
    for (lbl, p) in [
        (&b"mono_os"[..], &proof.open_s),
        (&b"mono_osn"[..], &proof.open_s_next),
        (&b"mono_oq"[..], &proof.open_q),
        (&b"mono_oqn"[..], &proof.open_q_neg),
        (&b"mono_oh"[..], &proof.open_h_mono),
        (&b"mono_of"[..], &proof.open_first),
        (&b"mono_ol"[..], &proof.open_last),
    ] {
        transcript.absorb_g1(lbl, p);
    }
    let eta_mono = transcript.challenge_fr(b"mono_eta");

    // 7 batched arbitrary-point openings verified in 2 pairings total (0 extra pairings for bounds).
    srs.verify_batched_arbitrary_points(
        &[
            (proof.perm_proof.comm_out, z_mono, proof.eval_s, proof.open_s),
            (proof.perm_proof.comm_out, z_mono * omega, proof.eval_s_next, proof.open_s_next),
            (proof.diff_logup.comm_queries, z_mono, proof.eval_q, proof.open_q),
            (proof.diff_logup.comm_queries, -z_mono, proof.eval_q_neg, proof.open_q_neg),
            (proof.comm_mono_h, z_mono, proof.eval_h_mono, proof.open_h_mono),
            (proof.perm_proof.comm_out, Fr::one(), Fr::from(proof.first_val), proof.open_first),
            (proof.perm_proof.comm_out, srs.domain.element(m - 1), Fr::from(proof.last_val), proof.open_last),
        ],
        eta_mono,
    )
}

pub fn count_field_mults(vals: &[Fr]) -> BTreeMap<u64, u64> {
    use ark_ff::PrimeField;
    let mut m = BTreeMap::new();
    for f in vals {
        *m.entry(f.into_bigint().0[0]).or_insert(0) += 1;
    }
    m
}
