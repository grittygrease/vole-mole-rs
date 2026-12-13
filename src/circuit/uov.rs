// Copyright 2026 The vole-mole Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Evaluation of a random linear combination of the UOV public map on committed values.
//!
//! Wire-identical optimizations over naive term-by-term QuickSilver evaluation:
//! - Lazy `Wide::add_mul` accumulation per UOV row (fewer GF(2^128) modular reductions).
//! - Prover evaluates top-coefficient rows via GF(256) SIMD `row_madd` and constant-time
//!   [`Combination::combine_ct`] (zero secret-dependent table lookups), cutting Prover
//!   GF(2^128) multiplications in half.
//! - Split `P1+P2` / `P3` evaluation for shared-seed `AnchorSet`s.

use crate::uov::backend::Native;
use crate::uov::map::{acc45_zero, row_madd, store_target};
use crate::uov::{M, MAX_N, P3_BYTES, PublicKey, UovParams, for_each_monomial, p1_off, p2_off, p3_off};
use crate::voleith::block::Block;
use crate::voleith::gf128::{EMBED_BASIS, Wide, mul};
use crate::voleith::hash::Shake128;
use crate::voleith::qs::Qs;

/// Which slice of a UOV public map to evaluate.
#[derive(Clone, Copy)]
enum UovMapRef<'a> {
    /// Full expanded public map (`P1 || P2 || P3`, `EXPANDED_PUBLIC_KEY_BYTES`).
    Full(&'a [u8]),
    /// Shared `(P1 || P2)` prefix (`P1_BYTES + P2_BYTES`).
    P1P2(&'a [u8]),
    /// Per-anchor compact `P3` block (`P3_BYTES`).
    P3(&'a [u8]),
}

/// sum_k l[k] * a[k], with l derived from chal2.
pub struct Combination {
    l: [Block; M],
    tables: Vec<[Block; 256]>,
}

impl Combination {
    pub fn new(chal2: &[u8], dst: &[u8]) -> Combination {
        let mut h = Shake128::new();
        h.update(chal2).update(dst);
        let bytes: [u8; 16 * M] = h.finalize();
        Combination::from_coeffs(core::array::from_fn(|k| Block::load(&bytes[16 * k..])))
    }

    pub fn from_coeffs(l: [Block; M]) -> Combination {
        let tables = l
            .iter()
            .map(|&lk| {
                let mut t = [Block::ZERO; 256];
                for (b, &basis) in EMBED_BASIS.iter().enumerate() {
                    let p = mul(lk, basis);
                    let bit = 1 << b;
                    for a in 0..bit {
                        t[a | bit] = t[a] ^ p;
                    }
                }
                t
            })
            .collect();
        Combination { l, tables }
    }

    pub fn coeff(&self, k: usize) -> Block {
        self.l[k]
    }

    /// Table-based linear combination strictly for public UOV map bytes (`pk.expanded()`).
    #[inline(always)]
    pub fn combine(&self, a: &[u8; M]) -> Block {
        let mut out = self.tables[0][a[0] as usize];
        for (tbl, &byte) in self.tables[1..].iter().zip(&a[1..]) {
            out ^= tbl[byte as usize];
        }
        out
    }

    /// Constant-time linear combination `sum_k l[k] * a[k]` for secret vectors `a: &[u8; M]`.
    /// Never indexes memory by `a[k]`; traverses `self.l[0..M]` linearly using branchless
    /// `subtle::Choice` masking (`core_hint_black_box`), then folds the 8 bit-planes via `EMBED_BASIS`.
    #[inline]
    pub fn combine_ct(&self, a: &[u8; M]) -> Block {
        use subtle::{Choice, ConditionallySelectable};
        let mut bit_sums = [Block::ZERO; 8];
        for (&byte, &lk) in a.iter().zip(&self.l) {
            for (b, sum) in bit_sums.iter_mut().enumerate() {
                let term = Block::conditional_select(&Block::ZERO, &lk, Choice::from((byte >> b) & 1));
                *sum ^= term;
            }
        }
        let mut w = Wide::zero();
        for (&sum, &basis) in bit_sums[1..].iter().zip(&EMBED_BASIS[1..]) {
            w.add_mul(sum, basis);
        }
        bit_sums[0] ^ w.reduce()
    }
}

/// Precomputed per-proof MAC vector shared across all anchors in an evaluation.
pub struct PreparedMacs {
    s: Option<[Block; MAX_N]>,
}

/// Precompute degree-1 MACs for `s` when `q` supports fast lazy-reduction evaluation.
pub fn prepare_uov_macs<Q: Qs, U: UovParams>(q: &Q, s: &[Q::Val<1>]) -> PreparedMacs {
    assert_eq!(s.len(), U::N);
    if q.fast_val1_mac(&s[0]).is_some() {
        let mut buf = [Block::ZERO; MAX_N];
        for (dst, val) in buf[..U::N].iter_mut().zip(s) {
            *dst = q.fast_val1_mac(val).unwrap();
        }
        PreparedMacs { s: Some(buf) }
    } else {
        PreparedMacs { s: None }
    }
}

/// Evaluate `row_top[i] = l.combine_ct(sum_{j >= i} P[i, j] * s_bytes[j])` using GF(256) SIMD
/// `row_madd` and constant-time `combine_ct` (zero secret-dependent table lookups).
fn eval_row_tops<U: UovParams>(map: UovMapRef<'_>, s_bytes: &[u8], l: &Combination) -> [Block; MAX_N] {
    assert_eq!(s_bytes.len(), U::N);
    let mut out = [Block::ZERO; MAX_N];
    match map {
        UovMapRef::Full(pk_exp) => {
            for (i, slot) in out[..U::V].iter_mut().enumerate() {
                let mut acc = acc45_zero::<Native>();
                row_madd::<Native>(&mut acc, pk_exp, p1_off::<U>(i, i), &s_bytes[i..U::V]);
                row_madd::<Native>(&mut acc, pk_exp, U::P1_BYTES + p2_off(i, 0), &s_bytes[U::V..U::N]);
                *slot = l.combine_ct(&store_target::<Native>(acc));
            }
            for (a, slot) in out[U::V..U::N].iter_mut().enumerate() {
                let mut acc = acc45_zero::<Native>();
                row_madd::<Native>(
                    &mut acc,
                    pk_exp,
                    U::P1_BYTES + U::P2_BYTES + p3_off(a, a),
                    &s_bytes[U::V + a..U::N],
                );
                *slot = l.combine_ct(&store_target::<Native>(acc));
            }
        }
        UovMapRef::P1P2(p1p2) => {
            debug_assert_eq!(p1p2.len(), U::P1_BYTES + U::P2_BYTES);
            for (i, slot) in out[..U::V].iter_mut().enumerate() {
                let mut acc = acc45_zero::<Native>();
                row_madd::<Native>(&mut acc, p1p2, p1_off::<U>(i, i), &s_bytes[i..U::V]);
                row_madd::<Native>(&mut acc, p1p2, U::P1_BYTES + p2_off(i, 0), &s_bytes[U::V..U::N]);
                *slot = l.combine_ct(&store_target::<Native>(acc));
            }
        }
        UovMapRef::P3(p3) => {
            debug_assert_eq!(p3.len(), P3_BYTES);
            for (a, slot) in out[U::V..U::N].iter_mut().enumerate() {
                let mut acc = acc45_zero::<Native>();
                row_madd::<Native>(&mut acc, p3, p3_off(a, a), &s_bytes[U::V + a..U::N]);
                *slot = l.combine_ct(&store_target::<Native>(acc));
            }
        }
    }
    out
}

/// Evaluate `row_mac[i] = sum_{j >= i} l.combine(P[i, j]) * s[j]` with lazy `Wide::add_mul` per row.
fn eval_row_macs<U: UovParams>(map: UovMapRef<'_>, s: &[Block; MAX_N], l: &Combination) -> [Block; MAX_N] {
    let mut out = [Block::ZERO; MAX_N];
    match map {
        UovMapRef::Full(pk_exp) => {
            let mut p1 = 0usize;
            let mut p2 = U::P1_BYTES;
            for (i, slot) in out[..U::V].iter_mut().enumerate() {
                let mut w = Wide::zero();
                for &sj in &s[i..U::V] {
                    let a: &[u8; M] = pk_exp[p1..p1 + M].try_into().unwrap();
                    w.add_mul(l.combine(a), sj);
                    p1 += M;
                }
                for &sj in &s[U::V..U::N] {
                    let a: &[u8; M] = pk_exp[p2..p2 + M].try_into().unwrap();
                    w.add_mul(l.combine(a), sj);
                    p2 += M;
                }
                *slot = w.reduce();
            }
            let mut p3 = U::P1_BYTES + U::P2_BYTES;
            for (i, slot) in out[U::V..U::N].iter_mut().enumerate() {
                let mut w = Wide::zero();
                for &sj in &s[U::V + i..U::N] {
                    let a: &[u8; M] = pk_exp[p3..p3 + M].try_into().unwrap();
                    w.add_mul(l.combine(a), sj);
                    p3 += M;
                }
                *slot = w.reduce();
            }
        }
        UovMapRef::P1P2(p1p2) => {
            debug_assert_eq!(p1p2.len(), U::P1_BYTES + U::P2_BYTES);
            let mut p1 = 0usize;
            let mut p2 = U::P1_BYTES;
            for (i, slot) in out[..U::V].iter_mut().enumerate() {
                let mut w = Wide::zero();
                for &sj in &s[i..U::V] {
                    let a: &[u8; M] = p1p2[p1..p1 + M].try_into().unwrap();
                    w.add_mul(l.combine(a), sj);
                    p1 += M;
                }
                for &sj in &s[U::V..U::N] {
                    let a: &[u8; M] = p1p2[p2..p2 + M].try_into().unwrap();
                    w.add_mul(l.combine(a), sj);
                    p2 += M;
                }
                *slot = w.reduce();
            }
        }
        UovMapRef::P3(p3_buf) => {
            debug_assert_eq!(p3_buf.len(), P3_BYTES);
            let mut p3 = 0usize;
            for (i, slot) in out[U::V..U::N].iter_mut().enumerate() {
                let mut w = Wide::zero();
                for &sj in &s[U::V + i..U::N] {
                    let a: &[u8; M] = p3_buf[p3..p3 + M].try_into().unwrap();
                    w.add_mul(l.combine(a), sj);
                    p3 += M;
                }
                *slot = w.reduce();
            }
        }
    }
    out
}

/// Generic fallback evaluator using only core `Qs` operations.
fn eval_generic<Q: Qs, U: UovParams>(q: &Q, map: UovMapRef<'_>, s: &[Q::Val<1>], l: &Combination) -> Q::Val<2> {
    assert_eq!(s.len(), U::N);
    let zero = q.val_const::<1>(Block::ZERO);
    let mut y = q.val_const::<2>(Block::ZERO);
    match map {
        UovMapRef::Full(pk_exp) => {
            let mut row = zero;
            let mut cur = 0;
            for_each_monomial::<U>(pk_exp, |i, j, coeffs| {
                if i != cur {
                    y = q.val_add(&y, &q.val_mul::<1, 1, 2>(&s[cur], &row));
                    row = zero;
                    cur = i;
                }
                row = q.val_add(&row, &q.val_scale(l.combine(coeffs), &s[j]));
            });
            y = q.val_add(&y, &q.val_mul::<1, 1, 2>(&s[cur], &row));
        }
        UovMapRef::P1P2(p1p2) => {
            let mut p1 = 0usize;
            let mut p2 = U::P1_BYTES;
            for (i, si) in s[..U::V].iter().enumerate() {
                let mut row = zero;
                for sj in &s[i..U::V] {
                    let a: &[u8; M] = p1p2[p1..p1 + M].try_into().unwrap();
                    row = q.val_add(&row, &q.val_scale(l.combine(a), sj));
                    p1 += M;
                }
                for sj in &s[U::V..U::N] {
                    let a: &[u8; M] = p1p2[p2..p2 + M].try_into().unwrap();
                    row = q.val_add(&row, &q.val_scale(l.combine(a), sj));
                    p2 += M;
                }
                y = q.val_add(&y, &q.val_mul::<1, 1, 2>(si, &row));
            }
        }
        UovMapRef::P3(p3_buf) => {
            let mut p3 = 0usize;
            for (i, si) in s[U::V..U::N].iter().enumerate() {
                let mut row = zero;
                for sj in &s[U::V + i..U::N] {
                    let a: &[u8; M] = p3_buf[p3..p3 + M].try_into().unwrap();
                    row = q.val_add(&row, &q.val_scale(l.combine(a), sj));
                    p3 += M;
                }
                y = q.val_add(&y, &q.val_mul::<1, 1, 2>(si, &row));
            }
        }
    }
    y
}

fn eval_uov_map<Q: Qs, U: UovParams>(
    q: &Q,
    map: UovMapRef<'_>,
    s: &[Q::Val<1>],
    wit_off_s: usize,
    prep: &PreparedMacs,
    l: &Combination,
) -> Q::Val<2> {
    assert_eq!(s.len(), U::N);
    let Some(s_macs) = &prep.s else {
        return eval_generic::<Q, U>(q, map, s, l);
    };
    let row_mac = eval_row_macs::<U>(map, s_macs, l);
    let (lo, hi) = match map {
        UovMapRef::Full(_) => (0, U::N),
        UovMapRef::P1P2(_) => (0, U::V),
        UovMapRef::P3(_) => (U::V, U::N),
    };
    let rows: [Q::Val<1>; MAX_N] = if let Some(wit) = q.witness_bytes() {
        let s_bytes = &wit[wit_off_s..wit_off_s + U::N];
        let row_top = eval_row_tops::<U>(map, s_bytes, l);
        core::array::from_fn(|i| q.fast_val1_from_parts(row_mac[i], row_top[i]))
    } else {
        core::array::from_fn(|i| q.fast_val1_from_parts(row_mac[i], Block::ZERO))
    };
    q.val_inner_product(&s[lo..hi], &rows[lo..hi])
}

/// Evaluate `sum_k l[k] * P(s)[k]` for a single full UOV public map.
pub fn qs_eval_combined_public_map<Q: Qs, U: UovParams>(
    q: &Q,
    pk: &PublicKey<U>,
    s: &[Q::Val<1>],
    wit_off_s: usize,
    l: &Combination,
) -> Q::Val<2> {
    let prep = prepare_uov_macs::<Q, U>(q, s);
    eval_uov_map::<Q, U>(q, UovMapRef::Full(pk.expanded()), s, wit_off_s, &prep, l)
}

/// Evaluate `sum_k l[k] * P(s)[k]` reusing a precomputed [`PreparedMacs`].
pub fn qs_eval_combined_public_map_prepared<Q: Qs, U: UovParams>(
    q: &Q,
    pk: &PublicKey<U>,
    s: &[Q::Val<1>],
    wit_off_s: usize,
    prep: &PreparedMacs,
    l: &Combination,
) -> Q::Val<2> {
    eval_uov_map::<Q, U>(q, UovMapRef::Full(pk.expanded()), s, wit_off_s, prep, l)
}

/// Evaluate only the shared `P1 + P2` prefix of `sum_k l[k] * P(s)[k]`.
pub fn qs_eval_combined_p1p2<Q: Qs, U: UovParams>(
    q: &Q,
    p1p2: &[u8],
    s: &[Q::Val<1>],
    wit_off_s: usize,
    prep: &PreparedMacs,
    l: &Combination,
) -> Q::Val<2> {
    eval_uov_map::<Q, U>(q, UovMapRef::P1P2(p1p2), s, wit_off_s, prep, l)
}

/// Evaluate only the per-anchor `P3` block (`P3_BYTES`) of `sum_k l[k] * P(s)[k]`.
pub fn qs_eval_combined_p3<Q: Qs, U: UovParams>(
    q: &Q,
    p3: &[u8],
    s: &[Q::Val<1>],
    wit_off_s: usize,
    prep: &PreparedMacs,
    l: &Combination,
) -> Q::Val<2> {
    eval_uov_map::<Q, U>(q, UovMapRef::P3(p3), s, wit_off_s, prep, l)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uov::{OvIp, OvIpPlus2, key_pair_for};
    use crate::voleith::qs::{Prover, Verifier};

    fn check_fast_uov_matches_reference<U: UovParams>() {
        let mut sk_seed = [0u8; 32];
        for (i, b) in sk_seed.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        let (_sk, pk) = key_pair_for::<U>(&sk_seed);
        let mut wit = vec![0u8; U::N];
        for (i, b) in wit.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(73).wrapping_add(5);
        }
        let delta = Block::from_u64(0x1122334455667788, 0x99aabbccddeeff01);
        let mut macs = vec![Block::ZERO; 8 * U::N];
        let mut keys = vec![Block::ZERO; 8 * U::N];
        for i in 0..8 * U::N {
            let bit = ((wit[i / 8] >> (i % 8)) & 1) as u64;
            let m = Block::from_u64((i as u64).wrapping_mul(0x9e3779b97f4a7c15), (i as u64) ^ 0xa5a5_5a5a);
            macs[i] = m;
            keys[i] = m ^ (delta & Block::mask(bit));
        }
        let chal = [0x42u8; 56];
        let l = Combination::new(&chal, b"test-uov-fast");

        let p = Prover::<9>::new(&wit, &macs, &chal);
        let sp: Vec<crate::voleith::qs::PVal<1>> = (0..U::N).map(|i| p.witness_byte(i)).collect();
        let fast_p = qs_eval_combined_public_map::<_, U>(&p, &pk, &sp, 0, &l);
        let ref_p = eval_generic::<_, U>(&p, UovMapRef::Full(pk.expanded()), &sp, &l);
        assert_eq!(fast_p.c[0], ref_p.c[0], "Prover c[0] mismatch");
        assert_eq!(fast_p.c[1], ref_p.c[1], "Prover c[1] mismatch");
        assert_eq!(fast_p.top, ref_p.top, "Prover top mismatch");

        let prep_p = prepare_uov_macs::<_, U>(&p, &sp);
        let part12_p = qs_eval_combined_p1p2::<_, U>(&p, pk.expanded_p1p2(), &sp, 0, &prep_p, &l);
        let part3_p = qs_eval_combined_p3::<_, U>(&p, pk.p3_bytes(), &sp, 0, &prep_p, &l);
        assert_eq!(part12_p.c[0] ^ part3_p.c[0], ref_p.c[0]);
        assert_eq!(part12_p.c[1] ^ part3_p.c[1], ref_p.c[1]);
        assert_eq!(part12_p.top ^ part3_p.top, ref_p.top);

        let v = Verifier::<9>::new(&keys, delta, &chal);
        let sv: Vec<Block> = (0..U::N).map(|i| v.witness_byte(i)).collect();
        let fast_v = qs_eval_combined_public_map::<_, U>(&v, &pk, &sv, 0, &l);
        let ref_v = eval_generic::<_, U>(&v, UovMapRef::Full(pk.expanded()), &sv, &l);
        assert_eq!(fast_v, ref_v, "Verifier mismatch");

        let prep_v = prepare_uov_macs::<_, U>(&v, &sv);
        let part12_v = qs_eval_combined_p1p2::<_, U>(&v, pk.expanded_p1p2(), &sv, 0, &prep_v, &l);
        let part3_v = qs_eval_combined_p3::<_, U>(&v, pk.p3_bytes(), &sv, 0, &prep_v, &l);
        assert_eq!(part12_v ^ part3_v, ref_v);
    }

    #[test]
    fn fast_uov_matches_reference_prover_and_verifier() {
        check_fast_uov_matches_reference::<OvIp>();
        check_fast_uov_matches_reference::<OvIpPlus2>();
    }

    #[test]
    fn combination_combine_ct_matches_public_table() {
        let chal = [0x5Au8; 56];
        let l = Combination::new(&chal, b"test-combine-ct");
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..1_000 {
            let mut a = [0u8; M];
            for b in &mut a {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = (state >> 56) as u8;
            }
            assert_eq!(l.combine_ct(&a), l.combine(&a));
        }
    }
}
