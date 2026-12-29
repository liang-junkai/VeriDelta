use ark_bn254::Fr;
use ark_ff::{One, PrimeField, Zero};
use ark_serialize::{
    CanonicalDeserialize, CanonicalSerialize, Compress, Read, SerializationError, Valid, Validate,
    Write,
};
use blake3::Hasher;
use serde::{Deserialize, Serialize};

/// Sentinel values for Sorted Next-Key Gap Directory.
pub const KEY_NEG_INF: u64 = 0;
pub const KEY_POS_INF: u64 = u64::MAX;

/// Relational tuple row with strictly unique primary key `key` in `[1, 2^24 - 1]`
/// and explicit foreign key `fk` (`0` when absent).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TupleRow {
    pub key: u64,
    pub fk: u64,
    pub group_id: u64,
    pub val: i64,
    /// Valid civil calendar date encoded as YYYYMMDD in `[19920101, 19981231]`.
    pub attr_date: u64,
    pub attr_cat: u64,
    /// Auxiliary numeric payload (e.g., discount, quantity, tax).
    pub aux: i64,
}

impl TupleRow {
    /// Deterministic field encoding of a tuple row using BLAKE3 masked to 253 bits.
    pub fn digest_fr(&self) -> Fr {
        let mut h = Hasher::new();
        h.update(b"veridelta::tuple::v2");
        h.update(&self.key.to_le_bytes());
        h.update(&self.fk.to_le_bytes());
        h.update(&self.group_id.to_le_bytes());
        h.update(&self.val.to_le_bytes());
        h.update(&self.attr_date.to_le_bytes());
        h.update(&self.attr_cat.to_le_bytes());
        h.update(&self.aux.to_le_bytes());
        hash_to_fr(h.finalize().as_bytes())
    }
}

/// Signed Z-Set multiplicity delta (`+1` INSERT, `-1` DELETE, UPDATE = `(-1 old, +1 new)`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZDelta {
    pub row: TupleRow,
    /// `+1` for insert, `-1` for delete.
    pub mult: i64,
}

impl ZDelta {
    pub fn mult_fr(&self) -> Fr {
        if self.mult >= 0 {
            Fr::from(self.mult as u64)
        } else {
            -Fr::from((-self.mult) as u64)
        }
    }

    /// Deterministic digest binding both the row payload and its signed Z-Set multiplicity.
    pub fn digest_fr(&self) -> Fr {
        let mut h = Hasher::new();
        h.update(b"veridelta::zdelta::v1");
        let mut buf = Vec::with_capacity(32);
        ark_serialize::CanonicalSerialize::serialize_compressed(&self.row.digest_fr(), &mut buf)
            .expect("Fr serialization cannot fail");
        h.update(&buf);
        h.update(&self.mult.to_le_bytes());
        hash_to_fr(h.finalize().as_bytes())
    }
}

impl CanonicalSerialize for TupleRow {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        self.key.serialize_with_mode(&mut writer, compress)?;
        self.fk.serialize_with_mode(&mut writer, compress)?;
        self.group_id.serialize_with_mode(&mut writer, compress)?;
        (self.val as u64).serialize_with_mode(&mut writer, compress)?;
        self.attr_date.serialize_with_mode(&mut writer, compress)?;
        self.attr_cat.serialize_with_mode(&mut writer, compress)?;
        (self.aux as u64).serialize_with_mode(&mut writer, compress)?;
        Ok(())
    }

    fn serialized_size(&self, _compress: Compress) -> usize {
        7 * 8
    }
}

impl Valid for TupleRow {
    fn check(&self) -> Result<(), SerializationError> {
        Ok(())
    }
}

impl CanonicalDeserialize for TupleRow {
    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
    ) -> Result<Self, SerializationError> {
        let key = u64::deserialize_with_mode(&mut reader, compress, validate)?;
        let fk = u64::deserialize_with_mode(&mut reader, compress, validate)?;
        let group_id = u64::deserialize_with_mode(&mut reader, compress, validate)?;
        let val = u64::deserialize_with_mode(&mut reader, compress, validate)? as i64;
        let attr_date = u64::deserialize_with_mode(&mut reader, compress, validate)?;
        let attr_cat = u64::deserialize_with_mode(&mut reader, compress, validate)?;
        let aux = u64::deserialize_with_mode(&mut reader, compress, validate)? as i64;
        Ok(Self {
            key,
            fk,
            group_id,
            val,
            attr_date,
            attr_cat,
            aux,
        })
    }
}

impl CanonicalSerialize for ZDelta {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        self.row.serialize_with_mode(&mut writer, compress)?;
        (self.mult as u64).serialize_with_mode(&mut writer, compress)?;
        Ok(())
    }

    fn serialized_size(&self, compress: Compress) -> usize {
        self.row.serialized_size(compress) + 8
    }
}

impl Valid for ZDelta {
    fn check(&self) -> Result<(), SerializationError> {
        self.row.check()
    }
}

impl CanonicalDeserialize for ZDelta {
    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
    ) -> Result<Self, SerializationError> {
        let row = TupleRow::deserialize_with_mode(&mut reader, compress, validate)?;
        let mult = u64::deserialize_with_mode(&mut reader, compress, validate)? as i64;
        Ok(Self { row, mult })
    }
}

/// Hash arbitrary bytes into BN254 Fr (top byte masked to guarantee canonical reduction).
#[inline]
pub fn hash_to_fr(bytes: &[u8; 32]) -> Fr {
    let mut b = *bytes;
    b[31] &= 0x1F; // BN254 Fr modulus is ~254 bits; clearing top 3 bits keeps uniform < r
    Fr::from_le_bytes_mod_order(&b)
}

#[inline]
pub fn i64_to_fr(v: i64) -> Fr {
    if v >= 0 {
        Fr::from(v as u64)
    } else {
        -Fr::from((-v) as u64)
    }
}

#[inline]
fn is_leap_year(year: u64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

#[inline]
fn days_in_month(year: u64, month: u64) -> u64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => panic!("invalid month {}", month),
    }
}

/// Total number of civil days in `[1992-01-01, 1998-12-31]` (leap years 1992, 1996).
pub const TPCH_TOTAL_DAYS: u64 = 2557;

/// Map zero-based day offset in `0..2557` to a valid calendar date `YYYYMMDD` in `19920101..=19981231`.
pub fn day_offset_to_yyyymmdd(day_idx: u64) -> u64 {
    let mut rem = day_idx % TPCH_TOTAL_DAYS;
    let mut year = 1992u64;
    loop {
        let yd = if is_leap_year(year) { 366 } else { 365 };
        if rem < yd {
            break;
        }
        rem -= yd;
        year += 1;
    }
    let mut month = 1u64;
    loop {
        let md = days_in_month(year, month);
        if rem < md {
            break;
        }
        rem -= md;
        month += 1;
    }
    let day = rem + 1;
    year * 10_000 + month * 100 + day
}

/// Inverse mapping from a valid calendar date `YYYYMMDD` in `19920101..=19981231`
/// to zero-based day offset in `0..2557`.
pub fn yyyymmdd_to_day_offset(ymd: u64) -> u64 {
    let year = ymd / 10_000;
    let month = (ymd / 100) % 100;
    let day = ymd % 100;
    assert!(
        (1992..=1998).contains(&year) && (1..=12).contains(&month) && day >= 1 && day <= days_in_month(year, month),
        "invalid TPCH calendar date {}",
        ymd
    );
    let mut total = 0u64;
    for y in 1992..year {
        total += if is_leap_year(y) { 366 } else { 365 };
    }
    for m in 1..month {
        total += days_in_month(year, m);
    }
    total + (day - 1)
}

/// Convert a BN254 Fr challenge/value into Fiat-Shamir transcript.
#[derive(Clone, Debug)]
pub struct FsTranscript {
    hasher: Hasher,
}

impl FsTranscript {
    pub fn new(domain_sep: &[u8]) -> Self {
        let mut hasher = Hasher::new();
        hasher.update(b"VeriDelta-FS-v2::");
        hasher.update(&(domain_sep.len() as u64).to_le_bytes());
        hasher.update(domain_sep);
        Self { hasher }
    }

    pub fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        self.hasher.update(&(label.len() as u64).to_le_bytes());
        self.hasher.update(label);
        self.hasher.update(&(data.len() as u64).to_le_bytes());
        self.hasher.update(data);
    }

    pub fn absorb_u64(&mut self, label: &[u8], val: u64) {
        self.absorb_bytes(label, &val.to_le_bytes());
    }

    pub fn absorb_fr(&mut self, label: &[u8], f: &Fr) {
        let mut buf = Vec::with_capacity(32);
        ark_serialize::CanonicalSerialize::serialize_compressed(f, &mut buf)
            .expect("Fr serialization cannot fail");
        self.absorb_bytes(label, &buf);
    }

    pub fn absorb_g1(&mut self, label: &[u8], p: &ark_bn254::G1Affine) {
        let mut buf = Vec::with_capacity(32);
        ark_serialize::CanonicalSerialize::serialize_compressed(p, &mut buf)
            .expect("G1 serialization cannot fail");
        self.absorb_bytes(label, &buf);
    }

    pub fn challenge_fr(&mut self, label: &[u8]) -> Fr {
        self.absorb_bytes(b"CHALLENGE", label);
        let out = self.hasher.finalize();
        // Domain-advance transcript so subsequent challenges are independent.
        self.hasher.update(out.as_bytes());
        let mut c = hash_to_fr(out.as_bytes());
        if c == Fr::zero() {
            c = Fr::one();
        }
        c
    }
}

/// Predicate over tuple attributes (inclusive range bounds on date, value, and optional category).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangePredicate {
    pub date_lo: u64,
    pub date_hi: u64,
    pub val_lo: i64,
    pub val_hi: i64,
    pub cat_filter: Option<u64>,
}

impl RangePredicate {
    pub fn matches(&self, row: &TupleRow) -> bool {
        let ok_date = row.attr_date >= self.date_lo && row.attr_date <= self.date_hi;
        let ok_val = row.val >= self.val_lo && row.val <= self.val_hi;
        let ok_cat = match self.cat_filter {
            Some(c) => row.attr_cat == c,
            None => true,
        };
        ok_date && ok_val && ok_cat
    }

    /// True if `self` is logically subsumed by `envelope` (every row matching `self` matches `envelope`).
    pub fn subsumed_by(&self, envelope: &RangePredicate) -> bool {
        let ok_date = self.date_lo >= envelope.date_lo && self.date_hi <= envelope.date_hi;
        let ok_val = self.val_lo >= envelope.val_lo && self.val_hi <= envelope.val_hi;
        let ok_cat = match (self.cat_filter, envelope.cat_filter) {
            (_, None) => true,
            (Some(c1), Some(c2)) => c1 == c2,
            (None, Some(_)) => false,
        };
        ok_date && ok_val && ok_cat
    }

    pub fn union_envelope(preds: &[RangePredicate]) -> RangePredicate {
        let date_lo = preds.iter().map(|p| p.date_lo).min().unwrap_or(19920101);
        let date_hi = preds.iter().map(|p| p.date_hi).max().unwrap_or(19981231);
        let val_lo = preds.iter().map(|p| p.val_lo).min().unwrap_or(0);
        let val_hi = preds.iter().map(|p| p.val_hi).max().unwrap_or(1_000_000);
        let first_cat = preds.first().and_then(|p| p.cat_filter);
        let cat_filter = if preds.iter().all(|p| p.cat_filter == first_cat) {
            first_cat
        } else {
            None
        };
        RangePredicate {
            date_lo,
            date_hi,
            val_lo,
            val_hi,
            cat_filter,
        }
    }
}

/// Logical relational table schema metadata used by the optimizer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TableStats {
    pub name: String,
    pub cardinality: u64,
    pub delta_size: u64,
    pub avg_row_bytes: u64,
    pub distinct_keys: u64,
    /// Relative selectivity of pushed-down local filter (0, 1].
    pub filter_sel: f64,
    pub is_fact: bool,
}

impl TableStats {
    pub fn churn_ratio(&self) -> f64 {
        if self.cardinality == 0 {
            0.0
        } else {
            self.delta_size as f64 / self.cardinality as f64
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AggKind {
    Sum,
    Count,
    Avg,
    Max,
    Min,
}

/// Serializable `(group_id, count, sum)` triple supporting `ark_serialize` without signed primitive impls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AggTriple {
    pub gid: u64,
    pub count: i64,
    pub sum: i128,
}

impl CanonicalSerialize for AggTriple {
    fn serialize_with_mode<W: Write>(
        &self,
        mut writer: W,
        compress: Compress,
    ) -> Result<(), SerializationError> {
        self.gid.serialize_with_mode(&mut writer, compress)?;
        (self.count as u64).serialize_with_mode(&mut writer, compress)?;
        let raw_s = self.sum as u128;
        (raw_s as u64).serialize_with_mode(&mut writer, compress)?;
        ((raw_s >> 64) as u64).serialize_with_mode(&mut writer, compress)?;
        Ok(())
    }

    fn serialized_size(&self, _compress: Compress) -> usize {
        32
    }
}

impl Valid for AggTriple {
    fn check(&self) -> Result<(), SerializationError> {
        Ok(())
    }
}

impl CanonicalDeserialize for AggTriple {
    fn deserialize_with_mode<R: Read>(
        mut reader: R,
        compress: Compress,
        validate: Validate,
    ) -> Result<Self, SerializationError> {
        let gid = u64::deserialize_with_mode(&mut reader, compress, validate)?;
        let count = u64::deserialize_with_mode(&mut reader, compress, validate)? as i64;
        let lo = u64::deserialize_with_mode(&mut reader, compress, validate)? as u128;
        let hi = u64::deserialize_with_mode(&mut reader, compress, validate)? as u128;
        let sum = ((hi << 64) | lo) as i128;
        Ok(Self { gid, count, sum })
    }
}
