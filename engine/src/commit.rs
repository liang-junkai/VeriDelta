use ark_bn254::{Bn254, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{pairing::Pairing, CurveGroup, VariableBaseMSM};
use ark_ff::{One, UniformRand, Zero};
use ark_poly::{
    univariate::DensePolynomial, DenseUVPolynomial, EvaluationDomain, GeneralEvaluationDomain,
    Polynomial,
};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use blake3::Hasher;
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use rayon::prelude::*;
use std::collections::BTreeMap;

use crate::types::{hash_to_fr, FsTranscript, TupleRow, ZDelta, KEY_NEG_INF, KEY_POS_INF};

/// KZG Structured Reference String over BN254 supporting monomial, Lagrange-basis
/// incremental homomorphic updates, pairing-checked degree-bound shifts, and
/// 2-pairing batched arbitrary-point opening verification.
#[derive(Clone)]
pub struct KzgSrs {
    pub max_degree: usize,
    pub g1_powers: Vec<G1Affine>,
    pub g1_lagrange: Vec<G1Affine>,
    pub g2_gen: G2Affine,
    pub g2_tau: G2Affine,
    /// `[tau^{max_degree - (n - 1)}]_2` = `[tau^{n + 1}]_2` used for pairing-checked
    /// degree-bound enforcement `deg(f) <= n - 1`.
    pub g2_tau_shift: G2Affine,
    pub domain: GeneralEvaluationDomain<Fr>,
}

impl KzgSrs {
    /// Deterministic SRS generation (for reproducible benchmarking with a fixed seed).
    pub fn setup(domain_size: usize, seed: u64) -> Self {
        let domain = GeneralEvaluationDomain::<Fr>::new(domain_size)
            .expect("domain_size must be a valid power of two");
        let n = domain.size();
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let tau = Fr::rand(&mut rng);
        let g1 = G1Projective::rand(&mut rng);
        let g2 = G2Projective::rand(&mut rng);

        // Allocate 2*n monomial powers so degree-(2n-3) Grand-Product and monotonicity quotients
        // commit without exceeding SRS bounds.
        let max_mono = 2 * n;
        let shift = max_mono - (n - 1);
        let mut tau_pows = Vec::with_capacity(max_mono + 1);
        let mut cur = Fr::one();
        for _ in 0..=max_mono {
            tau_pows.push(cur);
            cur *= tau;
        }

        let g1_proj: Vec<G1Projective> = tau_pows.par_iter().map(|p| g1 * p).collect();
        let g1_powers = G1Projective::normalize_batch(&g1_proj);

        let lag_scalars = domain.evaluate_all_lagrange_coefficients(tau);
        let g1_lag_proj: Vec<G1Projective> = lag_scalars.par_iter().map(|l| g1 * l).collect();
        let g1_lagrange = G1Projective::normalize_batch(&g1_lag_proj);

        let g2_gen = g2.into_affine();
        let g2_tau = (g2 * tau).into_affine();
        let g2_tau_shift = (g2 * tau_pows[shift]).into_affine();

        Self {
            max_degree: max_mono,
            g1_powers,
            g1_lagrange,
            g2_gen,
            g2_tau,
            g2_tau_shift,
            domain,
        }
    }

    /// Monomial commitment Com(f) = sum_i f_i * [tau^i]_1 via BN254 VariableBaseMSM.
    pub fn commit_poly(&self, poly: &DensePolynomial<Fr>) -> G1Affine {
        if poly.coeffs.is_empty() {
            return G1Affine::identity();
        }
        assert!(
            poly.coeffs.len() <= self.g1_powers.len(),
            "polynomial degree exceeds SRS bound ({} > {})",
            poly.coeffs.len(),
            self.g1_powers.len()
        );
        G1Projective::msm_unchecked(&self.g1_powers[..poly.coeffs.len()], &poly.coeffs).into_affine()
    }

    /// Lagrange-basis commitment Com(evals) = sum_i evals[i] * [L_i(tau)]_1.
    pub fn commit_evals(&self, evals: &[Fr]) -> G1Affine {
        assert!(evals.len() <= self.g1_lagrange.len());
        G1Projective::msm_unchecked(&self.g1_lagrange[..evals.len()], evals).into_affine()
    }

    /// O(|delta|) homomorphic delta update over a Lagrange-basis KZG commitment.
    pub fn update_lagrange_commitment(
        &self,
        current: G1Affine,
        updates: &[(usize, Fr)],
    ) -> G1Affine {
        if updates.is_empty() {
            return current;
        }
        let mut bases = Vec::with_capacity(updates.len());
        let mut scalars = Vec::with_capacity(updates.len());
        for &(idx, delta) in updates {
            if !delta.is_zero() {
                bases.push(self.g1_lagrange[idx]);
                scalars.push(delta);
            }
        }
        if bases.is_empty() {
            return current;
        }
        let diff = G1Projective::msm_unchecked(&bases, &scalars);
        (G1Projective::from(current) + diff).into_affine()
    }

    /// KZG opening proof pi = [(f(tau) - f(z)) / (tau - z)]_1.
    pub fn open_poly(&self, poly: &DensePolynomial<Fr>, z: Fr) -> (Fr, G1Affine) {
        let y = poly.evaluate(&z);
        let q = divide_by_x_minus_z(&poly.coeffs, z);
        let q_poly = DensePolynomial::from_coefficients_vec(q);
        let proof = self.commit_poly(&q_poly);
        (y, proof)
    }

    /// Single BN254 pairing verification:
    /// e(C - [y]_1, [1]_2) == e(pi, [tau]_2 - [z]_2)
    pub fn verify_opening(&self, comm: G1Affine, z: Fr, y: Fr, proof: G1Affine) -> bool {
        let g1_gen = self.g1_powers[0];
        let lhs_g1 = (G1Projective::from(comm) - G1Projective::from(g1_gen) * y).into_affine();
        let rhs_g2 = (G2Projective::from(self.g2_tau) - G2Projective::from(self.g2_gen) * z)
            .into_affine();
        Bn254::pairing(lhs_g1, self.g2_gen) == Bn254::pairing(proof, rhs_g2)
    }

    /// Pairing-checked degree-bound enforcement in 2 pairings:
    /// e(sum zeta^i * C_shift[i], [1]_2) == e(sum zeta^i * C[i], [tau^{max_deg-(n-1)}]_2)
    pub fn verify_batched_degree_shift(
        &self,
        comms_unshifted: &[G1Affine],
        comms_shifted: &[G1Affine],
        zeta: Fr,
    ) -> bool {
        if comms_unshifted.is_empty() || comms_unshifted.len() != comms_shifted.len() {
            return false;
        }
        let mut weights = Vec::with_capacity(comms_unshifted.len());
        let mut cur = Fr::one();
        for _ in 0..comms_unshifted.len() {
            weights.push(cur);
            cur *= zeta;
        }
        let lhs = G1Projective::msm_unchecked(comms_shifted, &weights).into_affine();
        let rhs = G1Projective::msm_unchecked(comms_unshifted, &weights).into_affine();
        Bn254::pairing(lhs, self.g2_gen) == Bn254::pairing(rhs, self.g2_tau_shift)
    }

    /// Batched KZG opening verification at a single random evaluation point `z`
    /// combining `(C_i, y_i, pi_i)` with challenge powers `1, eta, eta^2, ...` (2 pairings).
    pub fn verify_batched_same_point(
        &self,
        comms: &[G1Affine],
        z: Fr,
        ys: &[Fr],
        proofs: &[G1Affine],
        eta: Fr,
    ) -> bool {
        if comms.is_empty() || comms.len() != ys.len() || comms.len() != proofs.len() {
            return false;
        }
        let mut weights = Vec::with_capacity(comms.len());
        let mut cur = Fr::one();
        for _ in 0..comms.len() {
            weights.push(cur);
            cur *= eta;
        }
        let c_agg = G1Projective::msm_unchecked(comms, &weights).into_affine();
        let p_agg = G1Projective::msm_unchecked(proofs, &weights).into_affine();
        let mut y_agg = Fr::zero();
        for (y, w) in ys.iter().zip(weights.iter()) {
            y_agg += *y * *w;
        }
        self.verify_opening(c_agg, z, y_agg, p_agg)
    }

    /// Batched KZG opening verification across arbitrary points `(C_j, z_j, y_j, pi_j)`
    /// in **2 pairings total** via random linear combination:
    ///   e(sum_j eta^j (C_j - [y_j]_1 + z_j * pi_j), [1]_2) == e(sum_j eta^j * pi_j, [tau]_2).
    /// Callers must absorb all `(C_j, z_j, y_j, pi_j)` into the Fiat-Shamir transcript
    /// before deriving `eta`.
    pub fn verify_batched_arbitrary_points(
        &self,
        items: &[(G1Affine, Fr, Fr, G1Affine)],
        eta: Fr,
    ) -> bool {
        if items.is_empty() {
            return true;
        }
        let g1_gen = self.g1_powers[0];
        let mut lhs_bases = Vec::with_capacity(items.len() * 2 + 1);
        let mut lhs_scalars = Vec::with_capacity(items.len() * 2 + 1);
        let mut pi_bases = Vec::with_capacity(items.len());
        let mut pi_scalars = Vec::with_capacity(items.len());
        let mut g1_neg_y = Fr::zero();
        let mut w = Fr::one();
        for &(c, z, y, pi) in items {
            lhs_bases.push(c);
            lhs_scalars.push(w);
            lhs_bases.push(pi);
            lhs_scalars.push(w * z);
            g1_neg_y -= w * y;
            pi_bases.push(pi);
            pi_scalars.push(w);
            w *= eta;
        }
        lhs_bases.push(g1_gen);
        lhs_scalars.push(g1_neg_y);
        let lhs = G1Projective::msm_unchecked(&lhs_bases, &lhs_scalars).into_affine();
        let rhs = G1Projective::msm_unchecked(&pi_bases, &pi_scalars).into_affine();
        Bn254::pairing(lhs, self.g2_gen) == Bn254::pairing(rhs, self.g2_tau)
    }

    /// Open an evaluation vector at `z`.
    pub fn open_evals(&self, evals: &[Fr], z: Fr) -> (Fr, G1Affine) {
        let mut padded = evals.to_vec();
        padded.resize(self.domain.size(), Fr::zero());
        let coeffs = self.domain.ifft(&padded);
        let poly = DensePolynomial::from_coefficients_vec(coeffs);
        self.open_poly(&poly, z)
    }
}

/// Commit a batch of Z-Set deltas into one Lagrange KZG commitment using `delta_srs`.
pub fn commit_delta_batch(deltas: &[ZDelta], srs: &KzgSrs) -> G1Affine {
    let cap = srs.domain.size();
    assert!(
        deltas.len() <= cap,
        "delta batch ({}) exceeds delta_srs domain ({})",
        deltas.len(),
        cap
    );
    let mut evals = vec![Fr::zero(); cap];
    for (i, d) in deltas.iter().enumerate() {
        evals[i] = d.digest_fr();
    }
    srs.commit_evals(&evals)
}

/// Fast O(n) synthetic division computing (f(X) - f(z)) / (X - z).
pub fn divide_by_x_minus_z(coeffs: &[Fr], z: Fr) -> Vec<Fr> {
    if coeffs.len() <= 1 {
        return vec![];
    }
    let n = coeffs.len();
    let mut q = vec![Fr::zero(); n - 1];
    let mut rem = coeffs[n - 1];
    q[n - 2] = rem;
    for i in (1..n - 1).rev() {
        rem = coeffs[i] + rem * z;
        q[i - 1] = rem;
    }
    q
}

#[inline]
pub fn g1_compressed_size() -> usize {
    G1Affine::identity().compressed_size()
}

#[inline]
pub fn fr_compressed_size() -> usize {
    Fr::zero().compressed_size()
}

/// Encode a Sorted Next-Key Gap entry triple (k_cur, k_next, payload_fr) into one BN254 Fr.
#[inline]
pub fn encode_gap_entry(k_cur: u64, k_next: u64, payload_fr: Fr) -> Fr {
    let mut h = Hasher::new();
    h.update(b"veridelta::gap::v2");
    h.update(&k_cur.to_le_bytes());
    h.update(&k_next.to_le_bytes());
    let mut buf = Vec::with_capacity(32);
    payload_fr.serialize_compressed(&mut buf).unwrap();
    h.update(&buf);
    hash_to_fr(h.finalize().as_bytes())
}

/// Encode a bucket slot evaluation: strictly empty slots `(0, 0, 0)` map to `0`,
/// while live entries (including sentinel `KEY_NEG_INF` whose `k_next > 0`) use `encode_gap_entry`.
#[inline]
pub fn slot_eval_fr(k_cur: u64, k_next: u64, payload_fr: Fr) -> Fr {
    if k_cur == 0 && k_next == 0 {
        Fr::zero()
    } else {
        encode_gap_entry(k_cur, k_next, payload_fr)
    }
}

/// Operation record inside a stateless verifiable table state-transition proof.
#[derive(Clone, Debug)]
pub enum TransitionOp {
    Noop,
    Update {
        b: usize,
        s: usize,
    },
    Insert {
        prev_b: usize,
        prev_s: usize,
        target_b: usize,
        target_s: usize,
    },
    Delete {
        prev_b: usize,
        prev_s: usize,
        del_b: usize,
        del_s: usize,
    },
}

impl CanonicalSerialize for TransitionOp {
    fn serialize_with_mode<W: ark_serialize::Write>(
        &self,
        mut w: W,
        c: ark_serialize::Compress,
    ) -> Result<(), ark_serialize::SerializationError> {
        match *self {
            TransitionOp::Noop => 0u8.serialize_with_mode(&mut w, c),
            TransitionOp::Update { b, s } => {
                1u8.serialize_with_mode(&mut w, c)?;
                (b as u64).serialize_with_mode(&mut w, c)?;
                (s as u64).serialize_with_mode(&mut w, c)
            }
            TransitionOp::Insert { prev_b, prev_s, target_b, target_s } => {
                2u8.serialize_with_mode(&mut w, c)?;
                (prev_b as u64).serialize_with_mode(&mut w, c)?;
                (prev_s as u64).serialize_with_mode(&mut w, c)?;
                (target_b as u64).serialize_with_mode(&mut w, c)?;
                (target_s as u64).serialize_with_mode(&mut w, c)
            }
            TransitionOp::Delete { prev_b, prev_s, del_b, del_s } => {
                3u8.serialize_with_mode(&mut w, c)?;
                (prev_b as u64).serialize_with_mode(&mut w, c)?;
                (prev_s as u64).serialize_with_mode(&mut w, c)?;
                (del_b as u64).serialize_with_mode(&mut w, c)?;
                (del_s as u64).serialize_with_mode(&mut w, c)
            }
        }
    }

    fn serialized_size(&self, _c: ark_serialize::Compress) -> usize {
        match *self {
            TransitionOp::Noop => 1,
            TransitionOp::Update { .. } => 1 + 16,
            TransitionOp::Insert { .. } | TransitionOp::Delete { .. } => 1 + 32,
        }
    }
}

impl ark_serialize::Valid for TransitionOp {
    fn check(&self) -> Result<(), ark_serialize::SerializationError> {
        Ok(())
    }
}

impl CanonicalDeserialize for TransitionOp {
    fn deserialize_with_mode<R: ark_serialize::Read>(
        mut r: R,
        c: ark_serialize::Compress,
        v: ark_serialize::Validate,
    ) -> Result<Self, ark_serialize::SerializationError> {
        let tag = u8::deserialize_with_mode(&mut r, c, v)?;
        match tag {
            0 => Ok(TransitionOp::Noop),
            1 => Ok(TransitionOp::Update {
                b: u64::deserialize_with_mode(&mut r, c, v)? as usize,
                s: u64::deserialize_with_mode(&mut r, c, v)? as usize,
            }),
            2 => Ok(TransitionOp::Insert {
                prev_b: u64::deserialize_with_mode(&mut r, c, v)? as usize,
                prev_s: u64::deserialize_with_mode(&mut r, c, v)? as usize,
                target_b: u64::deserialize_with_mode(&mut r, c, v)? as usize,
                target_s: u64::deserialize_with_mode(&mut r, c, v)? as usize,
            }),
            3 => Ok(TransitionOp::Delete {
                prev_b: u64::deserialize_with_mode(&mut r, c, v)? as usize,
                prev_s: u64::deserialize_with_mode(&mut r, c, v)? as usize,
                del_b: u64::deserialize_with_mode(&mut r, c, v)? as usize,
                del_s: u64::deserialize_with_mode(&mut r, c, v)? as usize,
            }),
            _ => Err(ark_serialize::SerializationError::InvalidData),
        }
    }
}

/// Pre-state opening for a bucket slot touched during `apply_deltas_verifiable`.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct PreSlotOpening {
    pub bucket_id: usize,
    pub slot_in_bucket: usize,
    pub k_cur: u64,
    pub k_next: u64,
    pub payload_fr: Fr,
    pub bucket_comm: G1Affine,
    pub root_opening: G1Affine,
    pub slot_opening: G1Affine,
}

/// Stateless O(|Delta|) proof certifying `C_S^{(t)} -> C_S^{(t+1)}` under a Z-Set delta batch
/// without requiring the verifier/owner to store base rows.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct TableTransitionProof {
    pub old_root: G1Affine,
    pub new_root: G1Affine,
    pub pre_openings: Vec<PreSlotOpening>,
    pub ops: Vec<TransitionOp>,
}

/// Reverse-FK fan-out proof certifying ALL referencing child rows `r` with `r.fk == parent_key`
/// via an unbroken next-key chain across composite keys `(parent_key << 24) | r.key`.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct ReverseFkFanoutProof {
    pub rev_root: G1Affine,
    pub parent_key: u64,
    pub chain: Vec<BucketEntryProof>,
    /// Matched child rows encoded with `rev_row.key = comp_key(parent_key, orig.key)` and
    /// `rev_row.fk = orig.key` (one per interior chain entry `chain[1..]`).
    pub matched_rev_rows: Vec<TupleRow>,
}

#[inline]
pub fn reverse_fk_comp_key(parent_fk: u64, child_pk: u64) -> u64 {
    debug_assert!(parent_fk < (1u64 << 24), "parent_fk {} exceeds 24-bit rev-FK bound", parent_fk);
    debug_assert!(child_pk > 0 && child_pk < (1u64 << 24), "child_pk {} exceeds 24-bit rev-FK bound", child_pk);
    (parent_fk << 24) | child_pk
}

/// Proof binding a single sorted-gap entry inside a committed bucket and linking the bucket
/// to the table's top-level KZG root commitment.
#[derive(Clone, Debug, CanonicalSerialize, CanonicalDeserialize)]
pub struct BucketEntryProof {
    pub bucket_id: usize,
    pub slot_in_bucket: usize,
    pub k_cur: u64,
    pub k_next: u64,
    pub payload_fr: Fr,
    pub bucket_comm: G1Affine,
    pub root_opening: G1Affine,
    pub slot_opening: G1Affine,
}

#[inline]
pub fn hash_g1_to_fr(p: &G1Affine) -> Fr {
    let mut buf = Vec::with_capacity(32);
    p.serialize_compressed(&mut buf).unwrap();
    let mut h = Hasher::new();
    h.update(b"veridelta::bucket_digest::v1");
    h.update(&buf);
    hash_to_fr(h.finalize().as_bytes())
}

/// Two-level dynamic authenticated table maintaining sorted next-key gap buckets
/// and a homomorphically updatable top-level Lagrange KZG root commitment.
#[derive(Clone)]
pub struct DynamicTable {
    pub name: String,
    pub bucket_size: usize,
    pub num_buckets: usize,
    pub rows: BTreeMap<u64, TupleRow>,
    pub buckets: Vec<Vec<(u64, u64, Fr)>>,
    pub bucket_comms: Vec<G1Affine>,
    pub bucket_digests: Vec<Fr>,
    pub key_loc: BTreeMap<u64, (usize, usize)>,
    pub root_comm: G1Affine,
    pub version: u64,
}

impl DynamicTable {
    /// Build a committed dynamic table from initial rows with strictly unique primary keys.
    pub fn build(
        name: String,
        initial_rows: Vec<TupleRow>,
        bucket_size: usize,
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> Self {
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
            assert!(
                r.key != KEY_NEG_INF && r.key != KEY_POS_INF,
                "reserved sentinel key {} in DynamicTable::build({})",
                r.key,
                name
            );
            assert!(
                !rows.contains_key(&r.key),
                "duplicate primary key {} in DynamicTable::build({})",
                r.key,
                name
            );
            rows.insert(r.key, r);
        }

        let keys: Vec<u64> = rows.keys().copied().collect();
        let total = keys.len();
        let eff_fill = (bucket_size / 2).max(4);
        let raw_buckets = (total + eff_fill - 1) / eff_fill;
        let num_buckets = raw_buckets.next_power_of_two().max(1);
        assert!(
            num_buckets <= root_srs.domain.size(),
            "num_buckets ({}) exceeds root_srs domain ({})",
            num_buckets,
            root_srs.domain.size()
        );

        let mut buckets: Vec<Vec<(u64, u64, Fr)>> = vec![Vec::new(); num_buckets];
        let mut key_loc = BTreeMap::new();

        for (i, &k_cur) in keys.iter().enumerate() {
            let k_next = if i + 1 < total {
                keys[i + 1]
            } else {
                KEY_POS_INF
            };
            let payload_fr = rows[&k_cur].digest_fr();
            let b_id = i / eff_fill;
            let slot = buckets[b_id].len();
            buckets[b_id].push((k_cur, k_next, payload_fr));
            key_loc.insert(k_cur, (b_id, slot));
        }

        let bucket_comms: Vec<G1Affine> = buckets
            .par_iter()
            .map(|b| {
                let mut evals = vec![Fr::zero(); bucket_size];
                for (s, &(kc, kn, pf)) in b.iter().enumerate() {
                    evals[s] = encode_gap_entry(kc, kn, pf);
                }
                bucket_srs.commit_evals(&evals)
            })
            .collect();

        let bucket_digests: Vec<Fr> = bucket_comms.par_iter().map(hash_g1_to_fr).collect();
        let mut root_evals = vec![Fr::zero(); root_srs.domain.size()];
        for (i, &d) in bucket_digests.iter().enumerate() {
            root_evals[i] = d;
        }
        let root_comm = root_srs.commit_evals(&root_evals);

        Self {
            name,
            bucket_size,
            num_buckets,
            rows,
            buckets,
            bucket_comms,
            bucket_digests,
            key_loc,
            root_comm,
            version: 0,
        }
    }

    pub fn live_row_count(&self) -> usize {
        self.rows.len().saturating_sub(1)
    }

    /// Apply a batch of Z-Set delta operations incrementally, updating only dirty buckets
    /// and homomorphically updating `root_comm` in O(|touched_buckets|).
    pub fn apply_deltas(
        &mut self,
        deltas: &[ZDelta],
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> (usize, usize) {
        let mut dirty_buckets: BTreeMap<usize, Vec<(usize, Fr)>> = BTreeMap::new();
        let mut slot_updates = 0usize;

        for d in deltas {
            let k = d.row.key;
            if k == KEY_NEG_INF || k == KEY_POS_INF {
                continue;
            }
            if d.mult > 0 {
                if let Some(&(b_id, slot)) = self.key_loc.get(&k) {
                    let (kc, kn, old_pf) = self.buckets[b_id][slot];
                    let old_enc = encode_gap_entry(kc, kn, old_pf);
                    let new_pf = d.row.digest_fr();
                    let new_enc = encode_gap_entry(kc, kn, new_pf);
                    self.buckets[b_id][slot] = (kc, kn, new_pf);
                    self.rows.insert(k, d.row.clone());
                    dirty_buckets
                        .entry(b_id)
                        .or_default()
                        .push((slot, new_enc - old_enc));
                    slot_updates += 1;
                } else {
                    let (&prev_k, _) = self
                        .rows
                        .range(..k)
                        .next_back()
                        .expect("KEY_NEG_INF sentinel ensures predecessor exists");
                    let (prev_b, prev_s) = self.key_loc[&prev_k];
                    let (_, old_next, prev_pf) = self.buckets[prev_b][prev_s];

                    let target_b = if self.buckets[prev_b].len() < self.bucket_size {
                        prev_b
                    } else {
                        let mut found = prev_b;
                        for step in 1..self.num_buckets {
                            let cand = (prev_b + step) % self.num_buckets;
                            if self.buckets[cand].len() < self.bucket_size {
                                found = cand;
                                break;
                            }
                        }
                        found
                    };

                    let old_prev_enc = encode_gap_entry(prev_k, old_next, prev_pf);
                    let new_prev_enc = encode_gap_entry(prev_k, k, prev_pf);
                    self.buckets[prev_b][prev_s] = (prev_k, k, prev_pf);
                    dirty_buckets
                        .entry(prev_b)
                        .or_default()
                        .push((prev_s, new_prev_enc - old_prev_enc));
                    slot_updates += 1;

                    let new_pf = d.row.digest_fr();
                    let new_enc = encode_gap_entry(k, old_next, new_pf);
                    let new_slot = self.buckets[target_b].len();
                    assert!(
                        new_slot < self.bucket_size,
                        "DynamicTable bucket overflow (target_b={})",
                        target_b
                    );
                    self.buckets[target_b].push((k, old_next, new_pf));
                    self.key_loc.insert(k, (target_b, new_slot));
                    self.rows.insert(k, d.row.clone());
                    dirty_buckets
                        .entry(target_b)
                        .or_default()
                        .push((new_slot, new_enc));
                    slot_updates += 1;
                }
            } else if d.mult < 0 {
                if let Some(&(del_b, del_s)) = self.key_loc.get(&k) {
                    let (_, del_next, del_pf) = self.buckets[del_b][del_s];
                    let (&prev_k, _) = self
                        .rows
                        .range(..k)
                        .next_back()
                        .expect("KEY_NEG_INF sentinel ensures predecessor exists");
                    let (prev_b, prev_s) = self.key_loc[&prev_k];
                    let (_, _, prev_pf) = self.buckets[prev_b][prev_s];
                    let old_prev_enc = encode_gap_entry(prev_k, k, prev_pf);
                    let new_prev_enc = encode_gap_entry(prev_k, del_next, prev_pf);
                    self.buckets[prev_b][prev_s] = (prev_k, del_next, prev_pf);
                    dirty_buckets
                        .entry(prev_b)
                        .or_default()
                        .push((prev_s, new_prev_enc - old_prev_enc));
                    slot_updates += 1;

                    let old_del_enc = encode_gap_entry(k, del_next, del_pf);
                    self.buckets[del_b][del_s] = (0, 0, Fr::zero());
                    dirty_buckets
                        .entry(del_b)
                        .or_default()
                        .push((del_s, -old_del_enc));
                    self.key_loc.remove(&k);
                    self.rows.remove(&k);
                    slot_updates += 1;
                }
            }
        }

        let mut root_updates = Vec::with_capacity(dirty_buckets.len());
        let touched = dirty_buckets.len();
        for (b_id, updates) in dirty_buckets {
            let old_digest = self.bucket_digests[b_id];
            let new_comm = bucket_srs.update_lagrange_commitment(self.bucket_comms[b_id], &updates);
            let new_digest = hash_g1_to_fr(&new_comm);
            self.bucket_comms[b_id] = new_comm;
            self.bucket_digests[b_id] = new_digest;
            root_updates.push((b_id, new_digest - old_digest));
        }

        self.root_comm = root_srs.update_lagrange_commitment(self.root_comm, &root_updates);
        self.version += 1;
        (touched, slot_updates)
    }

    /// Apply deltas AND emit a stateless `TableTransitionProof` certifying `old_root -> new_root`
    /// in `O(|Delta|)` group operations (owner keeps only the 32-byte root commitment).
    pub fn apply_deltas_verifiable(
        &mut self,
        deltas: &[ZDelta],
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> (usize, usize, TableTransitionProof) {
        let old_root = self.root_comm;
        let pre_root_coeffs = self.root_poly_coeffs(root_srs);
        let pre_bucket_comms = self.bucket_comms.clone();

        // Snapshot pre-mutation state of any `(b, s)` slot read or written in this batch.
        let mut pre_slots: BTreeMap<(usize, usize), (u64, u64, Fr)> = BTreeMap::new();
        let mut pre_bucket_polys: BTreeMap<usize, Vec<Fr>> = BTreeMap::new();
        let mut record_pre = |tbl: &DynamicTable, b_id: usize, s_id: usize| {
            pre_slots.entry((b_id, s_id)).or_insert_with(|| {
                let entry = tbl
                    .buckets[b_id]
                    .get(s_id)
                    .copied()
                    .unwrap_or((0, 0, Fr::zero()));
                pre_bucket_polys.entry(b_id).or_insert_with(|| {
                    let mut evals = vec![Fr::zero(); tbl.bucket_size];
                    for (s, &(kc, kn, pf)) in tbl.buckets[b_id].iter().enumerate() {
                        evals[s] = slot_eval_fr(kc, kn, pf);
                    }
                    bucket_srs.domain.ifft(&evals)
                });
                entry
            });
        };

        let mut dirty_buckets: BTreeMap<usize, Vec<(usize, Fr)>> = BTreeMap::new();
        let mut slot_updates = 0usize;
        let mut ops = Vec::with_capacity(deltas.len());

        for d in deltas {
            let k = d.row.key;
            if k == KEY_NEG_INF || k == KEY_POS_INF {
                ops.push(TransitionOp::Noop);
                continue;
            }
            if d.mult > 0 {
                if let Some(&(b_id, slot)) = self.key_loc.get(&k) {
                    record_pre(self, b_id, slot);
                    let (kc, kn, old_pf) = self.buckets[b_id][slot];
                    let old_enc = slot_eval_fr(kc, kn, old_pf);
                    let new_pf = d.row.digest_fr();
                    let new_enc = slot_eval_fr(kc, kn, new_pf);
                    self.buckets[b_id][slot] = (kc, kn, new_pf);
                    self.rows.insert(k, d.row.clone());
                    dirty_buckets
                        .entry(b_id)
                        .or_default()
                        .push((slot, new_enc - old_enc));
                    slot_updates += 1;
                    ops.push(TransitionOp::Update { b: b_id, s: slot });
                } else {
                    let (&prev_k, _) = self
                        .rows
                        .range(..k)
                        .next_back()
                        .expect("KEY_NEG_INF sentinel ensures predecessor exists");
                    let (prev_b, prev_s) = self.key_loc[&prev_k];
                    record_pre(self, prev_b, prev_s);
                    let (_, old_next, prev_pf) = self.buckets[prev_b][prev_s];

                    let target_b = if self.buckets[prev_b].len() < self.bucket_size {
                        prev_b
                    } else {
                        let mut found = prev_b;
                        for step in 1..self.num_buckets {
                            let cand = (prev_b + step) % self.num_buckets;
                            if self.buckets[cand].len() < self.bucket_size {
                                found = cand;
                                break;
                            }
                        }
                        found
                    };
                    let new_slot = self.buckets[target_b].len();
                    assert!(
                        new_slot < self.bucket_size,
                        "DynamicTable bucket overflow (target_b={})",
                        target_b
                    );
                    record_pre(self, target_b, new_slot);

                    let old_prev_enc = slot_eval_fr(prev_k, old_next, prev_pf);
                    let new_prev_enc = slot_eval_fr(prev_k, k, prev_pf);
                    self.buckets[prev_b][prev_s] = (prev_k, k, prev_pf);
                    dirty_buckets
                        .entry(prev_b)
                        .or_default()
                        .push((prev_s, new_prev_enc - old_prev_enc));
                    slot_updates += 1;

                    let new_pf = d.row.digest_fr();
                    let new_enc = slot_eval_fr(k, old_next, new_pf);
                    self.buckets[target_b].push((k, old_next, new_pf));
                    self.key_loc.insert(k, (target_b, new_slot));
                    self.rows.insert(k, d.row.clone());
                    dirty_buckets
                        .entry(target_b)
                        .or_default()
                        .push((new_slot, new_enc));
                    slot_updates += 1;
                    ops.push(TransitionOp::Insert {
                        prev_b,
                        prev_s,
                        target_b,
                        target_s: new_slot,
                    });
                }
            } else if d.mult < 0 {
                if let Some(&(del_b, del_s)) = self.key_loc.get(&k) {
                    let (&prev_k, _) = self
                        .rows
                        .range(..k)
                        .next_back()
                        .expect("KEY_NEG_INF sentinel ensures predecessor exists");
                    let (prev_b, prev_s) = self.key_loc[&prev_k];
                    record_pre(self, prev_b, prev_s);
                    record_pre(self, del_b, del_s);

                    let (_, del_next, del_pf) = self.buckets[del_b][del_s];
                    let (_, _, prev_pf) = self.buckets[prev_b][prev_s];
                    let old_prev_enc = slot_eval_fr(prev_k, k, prev_pf);
                    let new_prev_enc = slot_eval_fr(prev_k, del_next, prev_pf);
                    self.buckets[prev_b][prev_s] = (prev_k, del_next, prev_pf);
                    dirty_buckets
                        .entry(prev_b)
                        .or_default()
                        .push((prev_s, new_prev_enc - old_prev_enc));
                    slot_updates += 1;

                    let old_del_enc = slot_eval_fr(k, del_next, del_pf);
                    self.buckets[del_b][del_s] = (0, 0, Fr::zero());
                    dirty_buckets
                        .entry(del_b)
                        .or_default()
                        .push((del_s, -old_del_enc));
                    self.key_loc.remove(&k);
                    self.rows.remove(&k);
                    slot_updates += 1;
                    ops.push(TransitionOp::Delete {
                        prev_b,
                        prev_s,
                        del_b,
                        del_s,
                    });
                } else {
                    ops.push(TransitionOp::Noop);
                }
            } else {
                ops.push(TransitionOp::Noop);
            }
        }

        // Open pre-state root proofs once per distinct dirty bucket.
        let unique_b_ids: Vec<usize> = pre_bucket_polys.keys().copied().collect();
        let root_open_map: BTreeMap<usize, G1Affine> = unique_b_ids
            .par_iter()
            .map(|&b_id| {
                let z_root = root_srs.domain.element(b_id);
                let q_root = divide_by_x_minus_z(&pre_root_coeffs, z_root);
                let root_opening =
                    root_srs.commit_poly(&DensePolynomial::from_coefficients_vec(q_root));
                (b_id, root_opening)
            })
            .collect();

        let pre_entries: Vec<((usize, usize), (u64, u64, Fr))> =
            pre_slots.into_iter().collect();
        let pre_openings: Vec<PreSlotOpening> = pre_entries
            .par_iter()
            .map(|&((b_id, s_id), (k_cur, k_next, payload_fr))| {
                let b_coeffs = &pre_bucket_polys[&b_id];
                let z_slot = bucket_srs.domain.element(s_id);
                let q_slot = divide_by_x_minus_z(b_coeffs, z_slot);
                let slot_opening =
                    bucket_srs.commit_poly(&DensePolynomial::from_coefficients_vec(q_slot));
                PreSlotOpening {
                    bucket_id: b_id,
                    slot_in_bucket: s_id,
                    k_cur,
                    k_next,
                    payload_fr,
                    bucket_comm: pre_bucket_comms[b_id],
                    root_opening: root_open_map[&b_id],
                    slot_opening,
                }
            })
            .collect();

        let mut root_updates = Vec::with_capacity(dirty_buckets.len());
        let touched = dirty_buckets.len();
        for (b_id, updates) in dirty_buckets {
            let old_digest = self.bucket_digests[b_id];
            let new_comm = bucket_srs.update_lagrange_commitment(self.bucket_comms[b_id], &updates);
            let new_digest = hash_g1_to_fr(&new_comm);
            self.bucket_comms[b_id] = new_comm;
            self.bucket_digests[b_id] = new_digest;
            root_updates.push((b_id, new_digest - old_digest));
        }

        self.root_comm = root_srs.update_lagrange_commitment(self.root_comm, &root_updates);
        self.version += 1;

        let proof = TableTransitionProof {
            old_root,
            new_root: self.root_comm,
            pre_openings,
            ops,
        };
        (touched, slot_updates, proof)
    }

    /// Stateless verifier for `old_root -> new_root` under `deltas`.
    /// Checks all pre-state openings against `old_root` in 4 batched BN254 pairings,
    /// replays every `INSERT`/`UPDATE`/`DELETE` checking strict ordering and payload digests,
    /// and homomorphically recomputes `new_root`.
    pub fn verify_transition(
        old_root: G1Affine,
        new_root: G1Affine,
        deltas: &[ZDelta],
        proof: &TableTransitionProof,
        bucket_size: usize,
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> bool {
        if proof.old_root != old_root
            || proof.new_root != new_root
            || proof.ops.len() != deltas.len()
        {
            return false;
        }
        if proof.pre_openings.is_empty() {
            return old_root == new_root
                && proof.ops.iter().all(|op| matches!(op, TransitionOp::Noop));
        }

        // 1. Verify all pre-state root + slot openings against `old_root` in 4 pairings.
        let mut seen_buckets: BTreeMap<usize, G1Affine> = BTreeMap::new();
        let mut root_items: Vec<(G1Affine, Fr, Fr, G1Affine)> = Vec::new();
        let mut slot_items: Vec<(G1Affine, Fr, Fr, G1Affine)> = Vec::new();
        let mut slot_state: BTreeMap<(usize, usize), (u64, u64, Fr)> = BTreeMap::new();
        let mut slot_orig_eval: BTreeMap<(usize, usize), Fr> = BTreeMap::new();

        for po in &proof.pre_openings {
            if po.bucket_id >= root_srs.domain.size()
                || po.slot_in_bucket >= bucket_size
                || po.slot_in_bucket >= bucket_srs.domain.size()
            {
                return false;
            }
            if let Some(&prev_c) = seen_buckets.get(&po.bucket_id) {
                if prev_c != po.bucket_comm {
                    return false;
                }
            } else {
                seen_buckets.insert(po.bucket_id, po.bucket_comm);
                let z_r = root_srs.domain.element(po.bucket_id);
                let d_r = hash_g1_to_fr(&po.bucket_comm);
                root_items.push((old_root, z_r, d_r, po.root_opening));
            }
            let z_s = bucket_srs.domain.element(po.slot_in_bucket);
            let ev = slot_eval_fr(po.k_cur, po.k_next, po.payload_fr);
            slot_items.push((po.bucket_comm, z_s, ev, po.slot_opening));
            if slot_state
                .insert((po.bucket_id, po.slot_in_bucket), (po.k_cur, po.k_next, po.payload_fr))
                .is_some()
            {
                return false; // duplicate slot opening forbidden
            }
            slot_orig_eval.insert((po.bucket_id, po.slot_in_bucket), ev);
        }

        let mut tr_r = FsTranscript::new(b"table_trans_root");
        tr_r.absorb_g1(b"old", &old_root);
        for &(c, z, y, pi) in &root_items {
            tr_r.absorb_g1(b"c", &c);
            tr_r.absorb_fr(b"z", &z);
            tr_r.absorb_fr(b"y", &y);
            tr_r.absorb_g1(b"p", &pi);
        }
        let eta_r = tr_r.challenge_fr(b"eta_r");
        if !root_srs.verify_batched_arbitrary_points(&root_items, eta_r) {
            return false;
        }

        let mut tr_s = FsTranscript::new(b"table_trans_slot");
        tr_s.absorb_g1(b"old", &old_root);
        for &(c, z, y, pi) in &slot_items {
            tr_s.absorb_g1(b"c", &c);
            tr_s.absorb_fr(b"z", &z);
            tr_s.absorb_fr(b"y", &y);
            tr_s.absorb_g1(b"p", &pi);
        }
        let eta_s = tr_s.challenge_fr(b"eta_s");
        if !bucket_srs.verify_batched_arbitrary_points(&slot_items, eta_s) {
            return false;
        }

        // 2. Replay deltas in batch order enforcing strict ordering and payload bindings.
        for (d, op) in deltas.iter().zip(proof.ops.iter()) {
            let k = d.row.key;
            match op {
                TransitionOp::Noop => {
                    // Valid only for reserved sentinels or zero-multiplicity deltas.
                    if k != KEY_NEG_INF && k != KEY_POS_INF && d.mult != 0 {
                        return false;
                    }
                }
                TransitionOp::Update { b, s } => {
                    if d.mult <= 0 || k == KEY_NEG_INF || k == KEY_POS_INF {
                        return false;
                    }
                    let entry = match slot_state.get_mut(&(*b, *s)) {
                        Some(e) => e,
                        None => return false,
                    };
                    if entry.0 != k || entry.1 == 0 {
                        return false;
                    }
                    entry.2 = d.row.digest_fr();
                }
                TransitionOp::Insert {
                    prev_b,
                    prev_s,
                    target_b,
                    target_s,
                } => {
                    if d.mult <= 0 || k == KEY_NEG_INF || k == KEY_POS_INF {
                        return false;
                    }
                    if (*prev_b, *prev_s) == (*target_b, *target_s) {
                        return false;
                    }
                    let (prev_k, old_next, prev_pf) = match slot_state.get(&(*prev_b, *prev_s)) {
                        Some(&e) => e,
                        None => return false,
                    };
                    // Strictly ordered gap insertion rejects duplicates and out-of-order links.
                    if !(prev_k < k && k < old_next) || old_next == 0 {
                        return false;
                    }
                    let tgt = match slot_state.get(&(*target_b, *target_s)) {
                        Some(&e) => e,
                        None => return false,
                    };
                    if tgt.0 != 0 || tgt.1 != 0 {
                        return false; // target slot must be empty
                    }
                    slot_state.insert((*prev_b, *prev_s), (prev_k, k, prev_pf));
                    slot_state.insert((*target_b, *target_s), (k, old_next, d.row.digest_fr()));
                }
                TransitionOp::Delete {
                    prev_b,
                    prev_s,
                    del_b,
                    del_s,
                } => {
                    if d.mult >= 0 || k == KEY_NEG_INF || k == KEY_POS_INF {
                        return false;
                    }
                    if (*prev_b, *prev_s) == (*del_b, *del_s) {
                        return false;
                    }
                    let (prev_k, prev_next, prev_pf) = match slot_state.get(&(*prev_b, *prev_s)) {
                        Some(&e) => e,
                        None => return false,
                    };
                    let (del_k, del_next, del_pf) = match slot_state.get(&(*del_b, *del_s)) {
                        Some(&e) => e,
                        None => return false,
                    };
                    if prev_next != k || del_k != k || del_pf != d.row.digest_fr() {
                        return false;
                    }
                    slot_state.insert((*prev_b, *prev_s), (prev_k, del_next, prev_pf));
                    slot_state.insert((*del_b, *del_s), (0, 0, Fr::zero()));
                }
            }
        }

        // 3. Recompute touched bucket commitments and root commitment homomorphically.
        let mut bucket_diffs: BTreeMap<usize, Vec<(usize, Fr)>> = BTreeMap::new();
        for (&(b, s), &(kc, kn, pf)) in &slot_state {
            let new_ev = slot_eval_fr(kc, kn, pf);
            let old_ev = slot_orig_eval[&(b, s)];
            if new_ev != old_ev {
                bucket_diffs.entry(b).or_default().push((s, new_ev - old_ev));
            }
        }
        let mut root_diffs: Vec<(usize, Fr)> = Vec::with_capacity(bucket_diffs.len());
        for (b, ups) in bucket_diffs {
            let old_c = seen_buckets[&b];
            let old_d = hash_g1_to_fr(&old_c);
            let new_c = bucket_srs.update_lagrange_commitment(old_c, &ups);
            let new_d = hash_g1_to_fr(&new_c);
            root_diffs.push((b, new_d - old_d));
        }
        let recomputed_new_root = root_srs.update_lagrange_commitment(old_root, &root_diffs);
        recomputed_new_root == new_root
    }

    /// Compute the monomial coefficients of the root polynomial once per snapshot epoch.
    pub fn root_poly_coeffs(&self, root_srs: &KzgSrs) -> Vec<Fr> {
        let mut evals = vec![Fr::zero(); root_srs.domain.size()];
        for (i, &d) in self.bucket_digests.iter().enumerate() {
            evals[i] = d;
        }
        root_srs.domain.ifft(&evals)
    }

    /// Generate a cryptographic proof of either membership (`k_cur == q`) or
    /// next-key gap non-membership (`k_cur < q < k_next`).
    pub fn prove_key_or_gap(
        &self,
        q: u64,
        root_poly_coeffs: &[Fr],
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> (bool, BucketEntryProof) {
        assert!(
            q != KEY_NEG_INF && q != KEY_POS_INF,
            "sentinel keys 0 and u64::MAX are reserved and cannot be queried"
        );
        let (is_member, anchor_k) = if self.rows.contains_key(&q) {
            (true, q)
        } else {
            let (&pred_k, _) = self
                .rows
                .range(..q)
                .next_back()
                .expect("sentinel ensures predecessor exists");
            (false, pred_k)
        };

        let &(bucket_id, slot_in_bucket) = &self.key_loc[&anchor_k];
        let (k_cur, k_next, payload_fr) = self.buckets[bucket_id][slot_in_bucket];

        let z_root = root_srs.domain.element(bucket_id);
        let q_root = divide_by_x_minus_z(root_poly_coeffs, z_root);
        let root_opening = root_srs.commit_poly(&DensePolynomial::from_coefficients_vec(q_root));

        let mut b_evals = vec![Fr::zero(); self.bucket_size];
        for (s, &(kc, kn, pf)) in self.buckets[bucket_id].iter().enumerate() {
            if kc != 0 || kn != 0 {
                b_evals[s] = encode_gap_entry(kc, kn, pf);
            }
        }
        let z_slot = bucket_srs.domain.element(slot_in_bucket);
        let (_, slot_opening) = bucket_srs.open_evals(&b_evals, z_slot);

        (
            is_member,
            BucketEntryProof {
                bucket_id,
                slot_in_bucket,
                k_cur,
                k_next,
                payload_fr,
                bucket_comm: self.bucket_comms[bucket_id],
                root_opening,
                slot_opening,
            },
        )
    }

    /// Verify a single BucketEntryProof via BN254 KZG pairings.
    pub fn verify_bucket_entry(
        root_comm: G1Affine,
        p: &BucketEntryProof,
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> bool {
        if p.bucket_id >= root_srs.domain.size() || p.slot_in_bucket >= bucket_srs.domain.size() {
            return false;
        }
        let z_root = root_srs.domain.element(p.bucket_id);
        let b_digest = hash_g1_to_fr(&p.bucket_comm);
        if !root_srs.verify_opening(root_comm, z_root, b_digest, p.root_opening) {
            return false;
        }
        let z_slot = bucket_srs.domain.element(p.slot_in_bucket);
        let entry_val = encode_gap_entry(p.k_cur, p.k_next, p.payload_fr);
        bucket_srs.verify_opening(p.bucket_comm, z_slot, entry_val, p.slot_opening)
    }

    /// Batch-prove key membership/gap openings reusing a precomputed `root_coeffs` slice
    /// (so multi-chunk queries on one snapshot pay the root IFFT only once per epoch).
    pub fn batch_prove_keys_or_gaps_with_coeffs(
        &self,
        queries: &[u64],
        root_coeffs: &[Fr],
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> Vec<(bool, BucketEntryProof)> {
        if queries.is_empty() {
            return Vec::new();
        }
        let mut resolved = Vec::with_capacity(queries.len());
        let mut unique_buckets: BTreeMap<usize, Vec<Fr>> = BTreeMap::new();

        for &q in queries {
            assert!(
                q != KEY_NEG_INF && q != KEY_POS_INF,
                "sentinel keys 0 and u64::MAX are reserved and cannot be queried"
            );
            let (is_member, anchor_k) = if self.rows.contains_key(&q) {
                (true, q)
            } else {
                let (&pred_k, _) = self.rows.range(..q).next_back().unwrap();
                (false, pred_k)
            };
            let &(b_id, s_id) = &self.key_loc[&anchor_k];
            resolved.push((is_member, b_id, s_id));
            unique_buckets.entry(b_id).or_insert_with(|| {
                let mut evals = vec![Fr::zero(); self.bucket_size];
                for (s, &(kc, kn, pf)) in self.buckets[b_id].iter().enumerate() {
                    if kc != 0 || kn != 0 {
                        evals[s] = encode_gap_entry(kc, kn, pf);
                    }
                }
                bucket_srs.domain.ifft(&evals)
            });
        }

        let unique_b_ids: Vec<usize> = unique_buckets.keys().copied().collect();
        let root_open_map: BTreeMap<usize, G1Affine> = unique_b_ids
            .par_iter()
            .map(|&b_id| {
                let z_root = root_srs.domain.element(b_id);
                let q_root = divide_by_x_minus_z(root_coeffs, z_root);
                let root_opening =
                    root_srs.commit_poly(&DensePolynomial::from_coefficients_vec(q_root));
                (b_id, root_opening)
            })
            .collect();

        resolved
            .par_iter()
            .map(|&(is_member, b_id, s_id)| {
                let (k_cur, k_next, payload_fr) = self.buckets[b_id][s_id];
                let root_opening = root_open_map[&b_id];
                let b_coeffs = &unique_buckets[&b_id];
                let z_slot = bucket_srs.domain.element(s_id);
                let q_slot = divide_by_x_minus_z(b_coeffs, z_slot);
                let slot_opening =
                    bucket_srs.commit_poly(&DensePolynomial::from_coefficients_vec(q_slot));

                (
                    is_member,
                    BucketEntryProof {
                        bucket_id: b_id,
                        slot_in_bucket: s_id,
                        k_cur,
                        k_next,
                        payload_fr,
                        bucket_comm: self.bucket_comms[b_id],
                        root_opening,
                        slot_opening,
                    },
                )
            })
            .collect()
    }

    /// Timing-instrumented batch opening returning `(openings, unique_buckets_u, root_open_ms, slot_open_ms)`.
    pub fn batch_prove_keys_or_gaps_timed(
        &self,
        queries: &[u64],
        root_coeffs: &[Fr],
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> (Vec<(bool, BucketEntryProof)>, usize, f64, f64) {
        if queries.is_empty() {
            return (Vec::new(), 0, 0.0, 0.0);
        }
        let t_prep = std::time::Instant::now();
        let mut resolved = Vec::with_capacity(queries.len());
        let mut unique_buckets: BTreeMap<usize, Vec<Fr>> = BTreeMap::new();
        for &q in queries {
            assert!(
                q != KEY_NEG_INF && q != KEY_POS_INF,
                "sentinel keys 0 and u64::MAX are reserved and cannot be queried"
            );
            let (is_member, anchor_k) = if self.rows.contains_key(&q) {
                (true, q)
            } else {
                let (&pred_k, _) = self.rows.range(..q).next_back().unwrap();
                (false, pred_k)
            };
            let &(b_id, s_id) = &self.key_loc[&anchor_k];
            resolved.push((is_member, b_id, s_id));
            unique_buckets.entry(b_id).or_insert_with(|| {
                let mut evals = vec![Fr::zero(); self.bucket_size];
                for (s, &(kc, kn, pf)) in self.buckets[b_id].iter().enumerate() {
                    evals[s] = slot_eval_fr(kc, kn, pf);
                }
                bucket_srs.domain.ifft(&evals)
            });
        }
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

        let t_root = std::time::Instant::now();
        let unique_b_ids: Vec<usize> = unique_buckets.keys().copied().collect();
        let u = unique_b_ids.len();
        let root_open_map: BTreeMap<usize, G1Affine> = unique_b_ids
            .par_iter()
            .map(|&b_id| {
                let z_root = root_srs.domain.element(b_id);
                let q_root = divide_by_x_minus_z(root_coeffs, z_root);
                let root_opening =
                    root_srs.commit_poly(&DensePolynomial::from_coefficients_vec(q_root));
                (b_id, root_opening)
            })
            .collect();
        let root_open_ms = t_root.elapsed().as_secs_f64() * 1000.0;

        let t_slot = std::time::Instant::now();
        let openings = resolved
            .par_iter()
            .map(|&(is_member, b_id, s_id)| {
                let (k_cur, k_next, payload_fr) = self.buckets[b_id][s_id];
                let root_opening = root_open_map[&b_id];
                let b_coeffs = &unique_buckets[&b_id];
                let z_slot = bucket_srs.domain.element(s_id);
                let q_slot = divide_by_x_minus_z(b_coeffs, z_slot);
                let slot_opening =
                    bucket_srs.commit_poly(&DensePolynomial::from_coefficients_vec(q_slot));
                (
                    is_member,
                    BucketEntryProof {
                        bucket_id: b_id,
                        slot_in_bucket: s_id,
                        k_cur,
                        k_next,
                        payload_fr,
                        bucket_comm: self.bucket_comms[b_id],
                        root_opening,
                        slot_opening,
                    },
                )
            })
            .collect();
        let slot_open_ms = prep_ms + t_slot.elapsed().as_secs_f64() * 1000.0;
        (openings, u, root_open_ms, slot_open_ms)
    }

    pub fn batch_prove_keys_or_gaps(
        &self,
        queries: &[u64],
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> Vec<(bool, BucketEntryProof)> {
        let root_coeffs = self.root_poly_coeffs(root_srs);
        self.batch_prove_keys_or_gaps_with_coeffs(queries, &root_coeffs, bucket_srs, root_srs)
    }
}

/// Committed 1:N reverse-FK directory indexing every child row `r` by composite key
/// `rev_key = (r.fk << 24) | r.key` (storing original `r.key` in `rev_row.fk`).
#[derive(Clone)]
pub struct ReverseFkTable {
    pub inner: DynamicTable,
}

impl ReverseFkTable {
    pub fn to_rev_row(orig: &TupleRow) -> TupleRow {
        TupleRow {
            key: reverse_fk_comp_key(orig.fk, orig.key),
            fk: orig.key,
            group_id: orig.group_id,
            val: orig.val,
            attr_date: orig.attr_date,
            attr_cat: orig.attr_cat,
            aux: orig.aux,
        }
    }

    pub fn from_rev_row(rev: &TupleRow, parent_fk: u64) -> TupleRow {
        TupleRow {
            key: rev.fk,
            fk: parent_fk,
            group_id: rev.group_id,
            val: rev.val,
            attr_date: rev.attr_date,
            attr_cat: rev.attr_cat,
            aux: rev.aux,
        }
    }

    #[inline]
    fn assert_in_domain(r: &TupleRow) {
        assert!(
            r.fk > 0 && r.fk < (1u64 << 24) && r.key > 0 && r.key < (1u64 << 24),
            "ReverseFkTable requires 1 <= key, fk < 2^24 (got key={}, fk={})",
            r.key,
            r.fk
        );
    }

    pub fn build(
        name: String,
        child_rows: &[TupleRow],
        bucket_size: usize,
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> Self {
        let mut rev_rows = Vec::with_capacity(child_rows.len());
        for r in child_rows {
            Self::assert_in_domain(r);
            rev_rows.push(Self::to_rev_row(r));
        }
        Self {
            inner: DynamicTable::build(name, rev_rows, bucket_size, bucket_srs, root_srs),
        }
    }

    pub fn apply_child_deltas(
        &mut self,
        child_deltas: &[ZDelta],
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> (usize, usize) {
        let rev_d: Vec<ZDelta> = child_deltas
            .iter()
            .map(|d| {
                Self::assert_in_domain(&d.row);
                ZDelta {
                    row: Self::to_rev_row(&d.row),
                    mult: d.mult,
                }
            })
            .collect();
        self.inner.apply_deltas(&rev_d, bucket_srs, root_srs)
    }

    /// Apply child deltas to the reverse-FK directory with a stateless `TableTransitionProof`
    /// advancing `old_rev_root -> new_rev_root`. Returns `None` if no deltas exist.
    pub fn apply_child_deltas_verifiable(
        &mut self,
        child_deltas: &[ZDelta],
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> Option<(G1Affine, Vec<ZDelta>, TableTransitionProof)> {
        if child_deltas.is_empty() {
            return None;
        }
        let rev_d: Vec<ZDelta> = child_deltas
            .iter()
            .map(|d| {
                Self::assert_in_domain(&d.row);
                ZDelta {
                    row: Self::to_rev_row(&d.row),
                    mult: d.mult,
                }
            })
            .collect();
        let old_root = self.inner.root_comm;
        let (_, _, tr_pf) = self.inner.apply_deltas_verifiable(&rev_d, bucket_srs, root_srs);
        Some((old_root, rev_d, tr_pf))
    }

    /// Prove ALL child rows referencing `parent_key` via an unbroken sorted gap chain
    /// bracketing `(parent_key << 24, (parent_key + 1) << 24)`.
    pub fn prove_fanout(
        &self,
        parent_key: u64,
        root_coeffs: &[Fr],
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> ReverseFkFanoutProof {
        let low = parent_key << 24;
        let high = (parent_key + 1) << 24;
        let (&anchor_k, _) = self
            .inner
            .rows
            .range(..=low)
            .next_back()
            .expect("KEY_NEG_INF sentinel ensures predecessor exists");

        let mut query_keys = vec![anchor_k];
        let mut matched_rev_rows = Vec::new();
        for (&ck, row) in self.inner.rows.range((low + 1)..high) {
            query_keys.push(ck);
            matched_rev_rows.push(row.clone());
        }

        // Open all keys in chain (handle sentinel anchor_k == 0 directly).
        let mut chain = Vec::with_capacity(query_keys.len());
        let mut unique_buckets: BTreeMap<usize, Vec<Fr>> = BTreeMap::new();
        let mut locs = Vec::with_capacity(query_keys.len());
        for &qk in &query_keys {
            let &(b_id, s_id) = &self.inner.key_loc[&qk];
            locs.push((b_id, s_id));
            unique_buckets.entry(b_id).or_insert_with(|| {
                let mut evals = vec![Fr::zero(); self.inner.bucket_size];
                for (s, &(kc, kn, pf)) in self.inner.buckets[b_id].iter().enumerate() {
                    evals[s] = slot_eval_fr(kc, kn, pf);
                }
                bucket_srs.domain.ifft(&evals)
            });
        }
        let unique_b_ids: Vec<usize> = unique_buckets.keys().copied().collect();
        let root_open_map: BTreeMap<usize, G1Affine> = unique_b_ids
            .par_iter()
            .map(|&b_id| {
                let z_r = root_srs.domain.element(b_id);
                let q_r = divide_by_x_minus_z(root_coeffs, z_r);
                let pi = root_srs.commit_poly(&DensePolynomial::from_coefficients_vec(q_r));
                (b_id, pi)
            })
            .collect();
        for &(b_id, s_id) in &locs {
            let (k_cur, k_next, payload_fr) = self.inner.buckets[b_id][s_id];
            let b_coeffs = &unique_buckets[&b_id];
            let z_s = bucket_srs.domain.element(s_id);
            let q_s = divide_by_x_minus_z(b_coeffs, z_s);
            let slot_opening =
                bucket_srs.commit_poly(&DensePolynomial::from_coefficients_vec(q_s));
            chain.push(BucketEntryProof {
                bucket_id: b_id,
                slot_in_bucket: s_id,
                k_cur,
                k_next,
                payload_fr,
                bucket_comm: self.inner.bucket_comms[b_id],
                root_opening: root_open_map[&b_id],
                slot_opening,
            });
        }

        ReverseFkFanoutProof {
            rev_root: self.inner.root_comm,
            parent_key,
            chain,
            matched_rev_rows,
        }
    }

    /// Verify a `ReverseFkFanoutProof` in 4 batched BN254 pairings and return all certified
    /// original child rows referencing `parent_key` (rejecting any omitted or forged child).
    pub fn verify_fanout(
        expected_rev_root: G1Affine,
        parent_key: u64,
        proof: &ReverseFkFanoutProof,
        bucket_srs: &KzgSrs,
        root_srs: &KzgSrs,
    ) -> Option<Vec<TupleRow>> {
        if proof.rev_root != expected_rev_root
            || proof.parent_key != parent_key
            || proof.chain.is_empty()
            || proof.chain.len() != proof.matched_rev_rows.len() + 1
            || parent_key == 0
            || parent_key >= (1u64 << 24)
        {
            return None;
        }
        let low = parent_key << 24;
        let high = (parent_key + 1) << 24;

        // Check contiguous next-key bracket covering the full interval `(low, high)`.
        if proof.chain[0].k_cur > low {
            return None;
        }
        for i in 0..proof.chain.len() - 1 {
            if proof.chain[i].k_next != proof.chain[i + 1].k_cur {
                return None;
            }
        }
        if proof.chain.last().unwrap().k_next < high {
            return None;
        }

        let mut out_rows = Vec::with_capacity(proof.matched_rev_rows.len());
        for (entry, rev_r) in proof.chain[1..].iter().zip(proof.matched_rev_rows.iter()) {
            if rev_r.fk == 0 || rev_r.fk >= (1u64 << 24) {
                return None;
            }
            let exp_ck = reverse_fk_comp_key(parent_key, rev_r.fk);
            if entry.k_cur != exp_ck || entry.k_cur <= low || entry.k_cur >= high {
                return None;
            }
            if rev_r.digest_fr() != entry.payload_fr {
                return None;
            }
            out_rows.push(Self::from_rev_row(rev_r, parent_key));
        }

        // Batch-verify all KZG root + bucket openings in 4 pairings total.
        let mut seen_b: BTreeMap<usize, G1Affine> = BTreeMap::new();
        let mut root_items = Vec::new();
        let mut slot_items = Vec::new();
        for bp in &proof.chain {
            if bp.bucket_id >= root_srs.domain.size() || bp.slot_in_bucket >= bucket_srs.domain.size() {
                return None;
            }
            if let Some(&c) = seen_b.get(&bp.bucket_id) {
                if c != bp.bucket_comm {
                    return None;
                }
            } else {
                seen_b.insert(bp.bucket_id, bp.bucket_comm);
                let z_r = root_srs.domain.element(bp.bucket_id);
                let d_r = hash_g1_to_fr(&bp.bucket_comm);
                root_items.push((expected_rev_root, z_r, d_r, bp.root_opening));
            }
            let z_s = bucket_srs.domain.element(bp.slot_in_bucket);
            let ev = slot_eval_fr(bp.k_cur, bp.k_next, bp.payload_fr);
            slot_items.push((bp.bucket_comm, z_s, ev, bp.slot_opening));
        }
        let mut tr_r = FsTranscript::new(b"rev_fk_root");
        tr_r.absorb_g1(b"rr", &expected_rev_root);
        for &(c, z, y, pi) in &root_items {
            tr_r.absorb_g1(b"c", &c);
            tr_r.absorb_fr(b"z", &z);
            tr_r.absorb_fr(b"y", &y);
            tr_r.absorb_g1(b"p", &pi);
        }
        if !root_srs.verify_batched_arbitrary_points(&root_items, tr_r.challenge_fr(b"er")) {
            return None;
        }
        let mut tr_s = FsTranscript::new(b"rev_fk_slot");
        tr_s.absorb_g1(b"rr", &expected_rev_root);
        for &(c, z, y, pi) in &slot_items {
            tr_s.absorb_g1(b"c", &c);
            tr_s.absorb_fr(b"z", &z);
            tr_s.absorb_fr(b"y", &y);
            tr_s.absorb_g1(b"p", &pi);
        }
        if !bucket_srs.verify_batched_arbitrary_points(&slot_items, tr_s.challenge_fr(b"es")) {
            return None;
        }
        Some(out_rows)
    }
}
