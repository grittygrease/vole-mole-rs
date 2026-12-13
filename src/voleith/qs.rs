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

//! QuickSilver over GF(2^128), generic over prover and verifier so that each relation's constraints
//! are written once.
//!
//! A committed value of degree d is a polynomial p(X) of degree d whose top coefficient is the
//! value. The prover holds the coefficients; the verifier holds p(Delta). Committed bits are kept
//! separately: the prover holds the d lower coefficients and the bit, which makes products of bits
//! cheaper. Output degrees are explicit const parameters, and must equal the sum of the input
//! degrees (or exceed the input degree, for lifts).

use crate::voleith::block::Block;
use crate::voleith::gf128::{EMBED_BASIS, HashKey, Wide, mul};
use crate::voleith::params::{MAX_QS_DEGREE, QS_DEGREE};

pub trait Qs {
    type Bit<const D: usize>: Copy;
    type Val<const D: usize>: Copy;

    fn witness_bit(&self, i: usize) -> Self::Bit<1>;
    fn bit_const<const D: usize>(&self, b: bool) -> Self::Bit<D>;
    fn bit_add<const D: usize>(&self, a: &Self::Bit<D>, b: &Self::Bit<D>) -> Self::Bit<D>;
    fn bit_add_one<const D: usize>(&self, a: &Self::Bit<D>) -> Self::Bit<D>;
    fn bit_lift<const D: usize, const E: usize>(&self, a: &Self::Bit<D>) -> Self::Bit<E>;
    fn bit_mul<const A: usize, const B: usize, const C: usize>(
        &self,
        a: &Self::Bit<A>,
        b: &Self::Bit<B>,
    ) -> Self::Bit<C>;
    fn bit_to_val<const D: usize>(&self, a: &Self::Bit<D>) -> Self::Val<D>;
    fn bit_val_mul<const A: usize, const B: usize, const C: usize>(
        &self,
        a: &Self::Bit<A>,
        b: &Self::Val<B>,
    ) -> Self::Val<C>;

    fn val_const<const D: usize>(&self, c: Block) -> Self::Val<D>;
    fn val_add<const D: usize>(&self, a: &Self::Val<D>, b: &Self::Val<D>) -> Self::Val<D>;
    fn val_lift<const D: usize, const E: usize>(&self, a: &Self::Val<D>) -> Self::Val<E>;
    fn val_mul<const A: usize, const B: usize, const C: usize>(
        &self,
        a: &Self::Val<A>,
        b: &Self::Val<B>,
    ) -> Self::Val<C>;
    /// Multiply by a public constant.
    fn val_scale<const D: usize>(&self, c: Block, a: &Self::Val<D>) -> Self::Val<D>;

    /// Combine 8 bits into an element of the GF(256) subfield, bit j being the coefficient of x^j.
    fn combine8<const D: usize>(&self, bits: &[Self::Bit<D>; 8]) -> Self::Val<D>;

    /// Add the constraint x = 0.
    fn add_constraint<const D: usize>(&mut self, x: &Self::Val<D>);

    /// Load witness bits 8i..8i+8 and combine them.
    fn witness_byte(&self, i: usize) -> Self::Val<1> {
        let bits: [Self::Bit<1>; 8] = core::array::from_fn(|j| self.witness_bit(8 * i + j));
        self.combine8(&bits)
    }

    /// Add the constraint x (x + 1) = 0.
    fn add_bit_constraint(&mut self, x: &Self::Bit<1>) {
        let y = self.bit_add_one(x);
        let p = self.bit_mul::<1, 1, 2>(x, &y);
        let v = self.bit_to_val(&p);
        self.add_constraint(&v);
    }

    /// Optional raw witness byte slice (available to provers; `None` for verifiers and generic evaluators).
    #[inline(always)]
    fn witness_bytes(&self) -> Option<&[u8]> {
        None
    }

    /// Extract the degree-0 coefficient (MAC for prover, evaluated key for verifier) when this
    /// evaluator supports lazy-reduction bilinear evaluation.
    #[inline(always)]
    fn fast_val1_mac(&self, _a: &Self::Val<1>) -> Option<Block> {
        None
    }

    /// Construct a degree-1 value from its low coefficient (`mac`) and top value (`top`, prover only).
    /// Used only when [`Self::fast_val1_mac`] returns `Some`.
    #[inline(always)]
    fn fast_val1_from_parts(&self, mac: Block, _top: Block) -> Self::Val<1> {
        self.val_const(mac)
    }

    /// Inner product `sum_i a[i] * b[i]` of two equal-length slices of degree-1 values.
    #[inline(always)]
    fn val_inner_product(&self, a: &[Self::Val<1>], b: &[Self::Val<1>]) -> Self::Val<2> {
        debug_assert_eq!(a.len(), b.len());
        let mut y = self.val_const::<2>(Block::ZERO);
        for (x, r) in a.iter().zip(b.iter()) {
            y = self.val_add(&y, &self.val_mul::<1, 1, 2>(x, r));
        }
        y
    }
}

/// Polynomial hashes of up to N coefficient streams under two keys, sharing positions.
struct Hashers<const N: usize> {
    k: HashKey,
    k64: HashKey,
    state: [Block; N],
    state64: [Block; N],
    buf: [[Block; 8]; N],
    used: [u8; N],
    n: usize,
}

impl<const N: usize> Hashers<N> {
    fn new(k: Block, k64: Block) -> Self {
        Hashers {
            k: HashKey::new(k),
            k64: HashKey::new(k64),
            state: [Block::ZERO; N],
            state64: [Block::ZERO; N],
            buf: [[Block::ZERO; 8]; N],
            used: [0; N],
            n: 0,
        }
    }

    #[inline(always)]
    fn set(&mut self, s: usize, x: Block) {
        self.buf[s][self.n] = x;
        self.used[s] |= 1 << self.n;
    }

    #[inline(always)]
    fn next(&mut self) {
        self.n += 1;
        if self.n == 8 {
            self.flush(8);
            self.n = 0;
        }
    }

    #[inline(always)]
    fn flush(&mut self, r: usize) {
        for s in 0..N {
            let mut a = Wide::mul(self.state[s], self.k.pow(r));
            let mut a64 = Wide::mul(self.state64[s], self.k64.pow(r));
            let used = self.used[s];
            for j in 0..r {
                if used & (1 << j) != 0 {
                    let x = self.buf[s][j];
                    if j + 1 == r {
                        a.add(x);
                        a64.add(x);
                    } else {
                        a.add_mul(x, self.k.pow(r - 1 - j));
                        a64.add_mul(x, self.k64.pow(r - 1 - j));
                    }
                }
            }
            self.state[s] = a.reduce();
            self.state64[s] = a64.reduce();
            self.used[s] = 0;
        }
    }

    fn finalize(mut self) -> ([Block; N], [Block; N]) {
        if self.n > 0 {
            self.flush(self.n);
        }
        (self.state, self.state64)
    }
}

/// The QuickSilver challenge: hash combination coefficients and the two hash keys.
fn parse_challenge(chal: &[u8]) -> (Block, Block, Block, Block) {
    let hc0 = Block::load(&chal[0..]);
    let hc1 = Block::load(&chal[16..]);
    let k = Block::load(&chal[32..]);
    let k64 = Block::from_u64(u64::from_le_bytes(chal[48..56].try_into().unwrap()), 0);
    (hc0, hc1, k, k64)
}

// Prover.

#[derive(Clone, Copy)]
pub struct PBit<const D: usize> {
    pub mac: [Block; D],
    /// All ones if the bit is set.
    pub v: Block,
}

#[derive(Clone, Copy)]
pub struct PVal<const D: usize> {
    /// Coefficients 0..D.
    pub c: [Block; D],
    /// Coefficient D, the value.
    pub top: Block,
}

pub struct Prover<'a, const MAX_D: usize = QS_DEGREE> {
    witness: &'a [u8],
    macs: &'a [Block],
    hc: [Block; 2],
    h: Hashers<MAX_D>,
    #[cfg(test)]
    allow_unsatisfied: bool,
    #[cfg(test)]
    unsatisfied_count: usize,
}

impl<'a, const MAX_D: usize> Prover<'a, MAX_D> {
    pub fn new(witness: &'a [u8], macs: &'a [Block], chal: &[u8]) -> Self {
        const { assert!(MAX_D >= 2 && MAX_D <= MAX_QS_DEGREE) };
        let (hc0, hc1, k, k64) = parse_challenge(chal);
        Prover {
            witness,
            macs,
            hc: [hc0, hc1],
            h: Hashers::new(k, k64),
            #[cfg(test)]
            allow_unsatisfied: false,
            #[cfg(test)]
            unsatisfied_count: 0,
        }
    }

    /// Test-only prover that counts unsatisfied constraints without panicking on debug assertions.
    #[cfg(test)]
    pub fn new_malicious(witness: &'a [u8], macs: &'a [Block], chal: &[u8]) -> Self {
        let mut p = Self::new(witness, macs, chal);
        p.allow_unsatisfied = true;
        p
    }

    #[cfg(test)]
    pub fn unsatisfied_count(&self) -> usize {
        self.unsatisfied_count
    }

    /// Returns the check value and writes the proof (`MAX_D - 1` blocks).
    pub fn prove(self, u_mask: &[Block], v_mask: &[Block], proof: &mut [u8]) -> [u8; 16] {
        let mut masks = [Block::ZERO; MAX_D];
        masks[1..MAX_D].copy_from_slice(&u_mask[..MAX_D - 1]);
        for (m, &v) in masks[..MAX_D - 1].iter_mut().zip(v_mask) {
            *m ^= v;
        }
        let hc = self.hc;
        let (h, h64) = self.h.finalize();
        let mut check = [0u8; 16];
        for i in 0..MAX_D {
            let mut acc = Wide::from(masks[i]);
            acc.add_mul(hc[0], h[i]);
            acc.add_mul(hc[1], h64[i]);
            let out = acc.reduce();
            if i == 0 {
                out.store(&mut check);
            } else {
                out.store(&mut proof[16 * (i - 1)..]);
            }
        }
        check
    }
}

#[inline(always)]
fn poly_mul_2x2(a: &[Block], b: &[Block], acc: &mut [Wide]) {
    let p0 = Wide::mul(a[0], b[0]);
    let p2 = Wide::mul(a[1], b[1]);
    let mut p1 = Wide::mul(a[0] ^ a[1], b[0] ^ b[1]);
    p1.xor_assign(p0);
    p1.xor_assign(p2);
    acc[0].xor_assign(p0);
    acc[1].xor_assign(p1);
    acc[2].xor_assign(p2);
}

#[inline(always)]
fn poly_mul_3x3(a: &[Block], b: &[Block], acc: &mut [Wide]) {
    let p0 = Wide::mul(a[0], b[0]);
    let p1 = Wide::mul(a[1], b[1]);
    let p2 = Wide::mul(a[2], b[2]);
    let mut m01 = Wide::mul(a[0] ^ a[1], b[0] ^ b[1]);
    m01.xor_assign(p0);
    m01.xor_assign(p1);
    let mut m02 = Wide::mul(a[0] ^ a[2], b[0] ^ b[2]);
    m02.xor_assign(p0);
    m02.xor_assign(p2);
    m02.xor_assign(p1);
    let mut m12 = Wide::mul(a[1] ^ a[2], b[1] ^ b[2]);
    m12.xor_assign(p1);
    m12.xor_assign(p2);
    acc[0].xor_assign(p0);
    acc[1].xor_assign(m01);
    acc[2].xor_assign(m02);
    acc[3].xor_assign(m12);
    acc[4].xor_assign(p2);
}

#[inline(always)]
fn poly_mul_4x4(a: &[Block], b: &[Block], acc: &mut [Wide]) {
    let mut z0 = [Wide::zero(); 3];
    let mut z2 = [Wide::zero(); 3];
    let mut z1 = [Wide::zero(); 3];
    poly_mul_2x2(&a[0..2], &b[0..2], &mut z0);
    poly_mul_2x2(&a[2..4], &b[2..4], &mut z2);
    let sa = [a[0] ^ a[2], a[1] ^ a[3]];
    let sb = [b[0] ^ b[2], b[1] ^ b[3]];
    poly_mul_2x2(&sa, &sb, &mut z1);
    for k in 0..3 {
        acc[k].xor_assign(z0[k]);
        acc[4 + k].xor_assign(z2[k]);
        let mut mid = z1[k];
        mid.xor_assign(z0[k]);
        mid.xor_assign(z2[k]);
        acc[2 + k].xor_assign(mid);
    }
}

#[inline(always)]
fn poly_mul_5x5(a: &[Block], b: &[Block], acc: &mut [Wide]) {
    let mut z0 = [Wide::zero(); 3];
    let mut z2 = [Wide::zero(); 5];
    let mut z1 = [Wide::zero(); 5];
    poly_mul_2x2(&a[0..2], &b[0..2], &mut z0);
    poly_mul_3x3(&a[2..5], &b[2..5], &mut z2);
    let sa = [a[0] ^ a[2], a[1] ^ a[3], a[4]];
    let sb = [b[0] ^ b[2], b[1] ^ b[3], b[4]];
    poly_mul_3x3(&sa, &sb, &mut z1);
    for k in 0..3 {
        acc[k].xor_assign(z0[k]);
    }
    for k in 0..5 {
        acc[4 + k].xor_assign(z2[k]);
        let mut mid = z1[k];
        if k < 3 {
            mid.xor_assign(z0[k]);
        }
        mid.xor_assign(z2[k]);
        acc[2 + k].xor_assign(mid);
    }
}

#[inline(always)]
fn poly_mul_8x8(a: &[Block], b: &[Block], acc: &mut [Wide]) {
    let mut z0 = [Wide::zero(); 7];
    let mut z2 = [Wide::zero(); 7];
    let mut z1 = [Wide::zero(); 7];
    poly_mul_4x4(&a[0..4], &b[0..4], &mut z0);
    poly_mul_4x4(&a[4..8], &b[4..8], &mut z2);
    let sa: [Block; 4] = core::array::from_fn(|i| a[i] ^ a[4 + i]);
    let sb: [Block; 4] = core::array::from_fn(|i| b[i] ^ b[4 + i]);
    poly_mul_4x4(&sa, &sb, &mut z1);
    for k in 0..7 {
        acc[k].xor_assign(z0[k]);
        acc[8 + k].xor_assign(z2[k]);
        let mut mid = z1[k];
        mid.xor_assign(z0[k]);
        mid.xor_assign(z2[k]);
        acc[4 + k].xor_assign(mid);
    }
}

#[inline(always)]
fn poly_mul_9x9(a: &[Block], b: &[Block], acc: &mut [Wide]) {
    let mut z0 = [Wide::zero(); 7];
    let mut z2 = [Wide::zero(); 9];
    let mut z1 = [Wide::zero(); 9];
    poly_mul_4x4(&a[0..4], &b[0..4], &mut z0);
    poly_mul_5x5(&a[4..9], &b[4..9], &mut z2);
    let sa: [Block; 5] = [a[0] ^ a[4], a[1] ^ a[5], a[2] ^ a[6], a[3] ^ a[7], a[8]];
    let sb: [Block; 5] = [b[0] ^ b[4], b[1] ^ b[5], b[2] ^ b[6], b[3] ^ b[7], b[8]];
    poly_mul_5x5(&sa, &sb, &mut z1);
    for k in 0..7 {
        acc[k].xor_assign(z0[k]);
    }
    for k in 0..9 {
        acc[8 + k].xor_assign(z2[k]);
        let mut mid = z1[k];
        if k < 7 {
            mid.xor_assign(z0[k]);
        }
        mid.xor_assign(z2[k]);
        acc[4 + k].xor_assign(mid);
    }
}

#[inline(always)]
fn poly_mul_16x16(a: &[Block], b: &[Block], acc: &mut [Wide]) {
    let mut z0 = [Wide::zero(); 15];
    let mut z2 = [Wide::zero(); 15];
    let mut z1 = [Wide::zero(); 15];
    poly_mul_8x8(&a[0..8], &b[0..8], &mut z0);
    poly_mul_8x8(&a[8..16], &b[8..16], &mut z2);
    let sa: [Block; 8] = core::array::from_fn(|i| a[i] ^ a[8 + i]);
    let sb: [Block; 8] = core::array::from_fn(|i| b[i] ^ b[8 + i]);
    poly_mul_8x8(&sa, &sb, &mut z1);
    for k in 0..15 {
        acc[k].xor_assign(z0[k]);
        acc[16 + k].xor_assign(z2[k]);
        let mut mid = z1[k];
        mid.xor_assign(z0[k]);
        mid.xor_assign(z2[k]);
        acc[8 + k].xor_assign(mid);
    }
}

/// Zero-intermediate-reduction Karatsuba over `Wide`, const-specialized for all Keccak-p[800]
/// degrees (`out[k] = sum_{i+j=k} a[i] * b[j]` for `k < C`).
#[inline(always)]
fn poly_mul_into<const A: usize, const B: usize, const C: usize>(a: &[Block; A], b: &[Block; B], acc: &mut [Wide; C]) {
    match (A, B) {
        (16, 16) if C >= 31 => poly_mul_16x16(a, b, acc),
        (9, 18) if C >= 26 => {
            poly_mul_9x9(a, &b[0..9], &mut acc[0..17]);
            poly_mul_9x9(a, &b[9..18], &mut acc[9..26]);
        }
        (9, 9) if C >= 17 => poly_mul_9x9(a, b, acc),
        (8, 8) if C >= 15 => poly_mul_8x8(a, b, acc),
        (4, 4) if C >= 7 => poly_mul_4x4(a, b, acc),
        (3, 6) if C >= 8 => {
            poly_mul_3x3(a, &b[0..3], &mut acc[0..5]);
            poly_mul_3x3(a, &b[3..6], &mut acc[3..8]);
        }
        (3, 3) if C >= 5 => poly_mul_3x3(a, b, acc),
        (2, 2) if C >= 3 => poly_mul_2x2(a, b, acc),
        _ => {
            for (i, &x) in a.iter().enumerate() {
                for (j, &y) in b.iter().enumerate() {
                    if i + j < C {
                        acc[i + j].add_mul(x, y);
                    }
                }
            }
        }
    }
}

const ONE: Block = Block::from_u128_const(1);

impl<const MAX_D: usize> Qs for Prover<'_, MAX_D> {
    type Bit<const D: usize> = PBit<D>;
    type Val<const D: usize> = PVal<D>;

    #[inline(always)]
    fn witness_bit(&self, i: usize) -> PBit<1> {
        PBit { mac: [self.macs[i]], v: Block::mask(((self.witness[i / 8] >> (i % 8)) & 1) as u64) }
    }

    #[inline(always)]
    fn bit_const<const D: usize>(&self, b: bool) -> PBit<D> {
        PBit { mac: [Block::ZERO; D], v: Block::mask(b as u64) }
    }

    #[inline(always)]
    fn bit_add<const D: usize>(&self, a: &PBit<D>, b: &PBit<D>) -> PBit<D> {
        PBit { mac: core::array::from_fn(|i| a.mac[i] ^ b.mac[i]), v: a.v ^ b.v }
    }

    #[inline(always)]
    fn bit_add_one<const D: usize>(&self, a: &PBit<D>) -> PBit<D> {
        PBit { mac: a.mac, v: a.v ^ Block::ONES }
    }

    #[inline(always)]
    fn bit_lift<const D: usize, const E: usize>(&self, a: &PBit<D>) -> PBit<E> {
        const { assert!(E >= D) };
        let s = E - D;
        PBit { mac: core::array::from_fn(|i| if i >= s { a.mac[i - s] } else { Block::ZERO }), v: a.v }
    }

    #[inline(always)]
    fn bit_mul<const A: usize, const B: usize, const C: usize>(&self, a: &PBit<A>, b: &PBit<B>) -> PBit<C> {
        const { assert!(C == A + B) };
        let mut acc = [Wide::zero(); C];
        poly_mul_into(&a.mac, &b.mac, &mut acc);
        for i in 0..A {
            acc[i + B].add(a.mac[i] & b.v);
        }
        for j in 0..B {
            acc[j + A].add(b.mac[j] & a.v);
        }
        PBit { mac: acc.map(|w| w.reduce()), v: a.v & b.v }
    }

    #[inline(always)]
    fn bit_to_val<const D: usize>(&self, a: &PBit<D>) -> PVal<D> {
        PVal { c: a.mac, top: a.v & ONE }
    }

    #[inline(always)]
    fn bit_val_mul<const A: usize, const B: usize, const C: usize>(&self, a: &PBit<A>, b: &PVal<B>) -> PVal<C> {
        const { assert!(C == A + B) };
        let mut acc = [Wide::zero(); C];
        poly_mul_into(&a.mac, &b.c, &mut acc);
        for i in 0..A {
            // a.mac[i] * b.top lands at i + B < C.
            acc[i + B].add_mul(a.mac[i], b.top);
        }
        for j in 0..B {
            acc[j + A].add(b.c[j] & a.v);
        }
        PVal { c: acc.map(|w| w.reduce()), top: b.top & a.v }
    }

    #[inline(always)]
    fn val_const<const D: usize>(&self, c: Block) -> PVal<D> {
        PVal { c: [Block::ZERO; D], top: c }
    }

    #[inline(always)]
    fn val_add<const D: usize>(&self, a: &PVal<D>, b: &PVal<D>) -> PVal<D> {
        PVal { c: core::array::from_fn(|i| a.c[i] ^ b.c[i]), top: a.top ^ b.top }
    }

    #[inline(always)]
    fn val_lift<const D: usize, const E: usize>(&self, a: &PVal<D>) -> PVal<E> {
        const { assert!(E >= D) };
        let s = E - D;
        PVal { c: core::array::from_fn(|i| if i >= s { a.c[i - s] } else { Block::ZERO }), top: a.top }
    }

    #[inline(always)]
    fn val_mul<const A: usize, const B: usize, const C: usize>(&self, a: &PVal<A>, b: &PVal<B>) -> PVal<C> {
        const { assert!(C == A + B) };
        let mut acc = [Wide::zero(); C];
        poly_mul_into(&a.c, &b.c, &mut acc);
        for i in 0..A {
            acc[i + B].add_mul(a.c[i], b.top);
        }
        for j in 0..B {
            acc[j + A].add_mul(b.c[j], a.top);
        }
        PVal { c: acc.map(|w| w.reduce()), top: mul(a.top, b.top) }
    }

    #[inline(always)]
    fn val_scale<const D: usize>(&self, c: Block, a: &PVal<D>) -> PVal<D> {
        PVal { c: a.c.map(|x| mul(c, x)), top: mul(c, a.top) }
    }

    #[inline(always)]
    fn combine8<const D: usize>(&self, bits: &[PBit<D>; 8]) -> PVal<D> {
        let c = core::array::from_fn(|i| {
            let mut acc = Wide::from(bits[0].mac[i]);
            for j in 1..8 {
                acc.add_mul(bits[j].mac[i], EMBED_BASIS[j]);
            }
            acc.reduce()
        });
        let mut top = bits[0].v & EMBED_BASIS[0];
        for j in 1..8 {
            top ^= bits[j].v & EMBED_BASIS[j];
        }
        PVal { c, top }
    }

    #[inline(always)]
    fn add_constraint<const D: usize>(&mut self, x: &PVal<D>) {
        assert!(D <= MAX_D, "constraint degree {D} exceeds MAX_D={MAX_D}");
        #[cfg(test)]
        {
            if !x.top.is_zero() {
                self.unsatisfied_count += 1;
                if !self.allow_unsatisfied {
                    debug_assert!(x.top.is_zero(), "unsatisfied constraint");
                }
            }
        }
        #[cfg(not(test))]
        debug_assert!(x.top.is_zero(), "unsatisfied constraint");
        let s = MAX_D - D;
        for i in 0..D {
            self.h.set(s + i, x.c[i]);
        }
        self.h.next();
    }

    #[inline(always)]
    fn witness_bytes(&self) -> Option<&[u8]> {
        Some(self.witness)
    }

    #[inline(always)]
    fn fast_val1_mac(&self, a: &PVal<1>) -> Option<Block> {
        Some(a.c[0])
    }

    #[inline(always)]
    fn fast_val1_from_parts(&self, mac: Block, top: Block) -> PVal<1> {
        PVal { c: [mac], top }
    }

    #[inline(always)]
    fn val_inner_product(&self, a: &[PVal<1>], b: &[PVal<1>]) -> PVal<2> {
        debug_assert_eq!(a.len(), b.len());
        let mut c0 = Wide::zero();
        let mut c1 = Wide::zero();
        let mut top = Wide::zero();
        for (x, r) in a.iter().zip(b.iter()) {
            c0.add_mul(x.c[0], r.c[0]);
            c1.add_mul(x.c[0], r.top);
            c1.add_mul(x.top, r.c[0]);
            top.add_mul(x.top, r.top);
        }
        PVal { c: [c0.reduce(), c1.reduce()], top: top.reduce() }
    }
}

// Verifier.

pub struct Verifier<'a, const MAX_D: usize = QS_DEGREE> {
    keys: &'a [Block],
    /// delta_pow[k] = Delta^k for k <= MAX_D.
    delta_pow: [Block; MAX_QS_DEGREE + 1],
    hc: [Block; 2],
    h: Hashers<1>,
}

impl<'a, const MAX_D: usize> Verifier<'a, MAX_D> {
    /// `keys` are the corrected, lifted VOLE keys of the witness rows.
    pub fn new(keys: &'a [Block], delta: Block, chal: &[u8]) -> Self {
        const { assert!(MAX_D >= 2 && MAX_D <= MAX_QS_DEGREE) };
        let (hc0, hc1, k, k64) = parse_challenge(chal);
        let mut delta_pow = [ONE; MAX_QS_DEGREE + 1];
        for i in 1..=MAX_D {
            delta_pow[i] = mul(delta_pow[i - 1], delta);
        }
        Verifier { keys, delta_pow, hc: [hc0, hc1], h: Hashers::new(k, k64) }
    }

    pub fn verify(self, q_mask: &[Block], proof: &[u8]) -> [u8; 16] {
        let dp = self.delta_pow;
        let mut mask = Wide::from(q_mask[0]);
        for i in 1..MAX_D - 1 {
            mask.add_mul(Block::load(&proof[16 * (i - 1)..]) ^ q_mask[i], dp[i]);
        }
        mask.add_mul(Block::load(&proof[16 * (MAX_D - 2)..]), dp[MAX_D - 1]);
        let hc = self.hc;
        let (h, h64) = self.h.finalize();
        mask.add_mul(hc[0], h[0]);
        mask.add_mul(hc[1], h64[0]);
        mask.reduce().to_bytes()
    }
}

impl<const MAX_D: usize> Qs for Verifier<'_, MAX_D> {
    type Bit<const D: usize> = Block;
    type Val<const D: usize> = Block;

    #[inline(always)]
    fn witness_bit(&self, i: usize) -> Block {
        self.keys[i]
    }

    #[inline(always)]
    fn bit_const<const D: usize>(&self, b: bool) -> Block {
        assert!(D <= MAX_D);
        self.delta_pow[D] & Block::mask(b as u64)
    }

    #[inline(always)]
    fn bit_add<const D: usize>(&self, a: &Block, b: &Block) -> Block {
        *a ^ *b
    }

    #[inline(always)]
    fn bit_add_one<const D: usize>(&self, a: &Block) -> Block {
        assert!(D <= MAX_D);
        *a ^ self.delta_pow[D]
    }

    #[inline(always)]
    fn bit_lift<const D: usize, const E: usize>(&self, a: &Block) -> Block {
        const { assert!(E >= D) };
        assert!(E - D <= MAX_D);
        if E == D { *a } else { mul(*a, self.delta_pow[E - D]) }
    }

    #[inline(always)]
    fn bit_mul<const A: usize, const B: usize, const C: usize>(&self, a: &Block, b: &Block) -> Block {
        const { assert!(C == A + B) };
        mul(*a, *b)
    }

    #[inline(always)]
    fn bit_to_val<const D: usize>(&self, a: &Block) -> Block {
        *a
    }

    #[inline(always)]
    fn bit_val_mul<const A: usize, const B: usize, const C: usize>(&self, a: &Block, b: &Block) -> Block {
        const { assert!(C == A + B) };
        mul(*a, *b)
    }

    #[inline(always)]
    fn val_const<const D: usize>(&self, c: Block) -> Block {
        assert!(D <= MAX_D);
        if D == 0 { c } else { mul(c, self.delta_pow[D]) }
    }

    #[inline(always)]
    fn val_add<const D: usize>(&self, a: &Block, b: &Block) -> Block {
        *a ^ *b
    }

    #[inline(always)]
    fn val_lift<const D: usize, const E: usize>(&self, a: &Block) -> Block {
        const { assert!(E >= D) };
        assert!(E - D <= MAX_D);
        if E == D { *a } else { mul(*a, self.delta_pow[E - D]) }
    }

    #[inline(always)]
    fn val_mul<const A: usize, const B: usize, const C: usize>(&self, a: &Block, b: &Block) -> Block {
        const { assert!(C == A + B) };
        mul(*a, *b)
    }

    #[inline(always)]
    fn val_scale<const D: usize>(&self, c: Block, a: &Block) -> Block {
        mul(c, *a)
    }

    #[inline(always)]
    fn combine8<const D: usize>(&self, bits: &[Block; 8]) -> Block {
        let mut acc = Wide::from(bits[0]);
        for j in 1..8 {
            acc.add_mul(bits[j], EMBED_BASIS[j]);
        }
        acc.reduce()
    }

    #[inline(always)]
    fn add_constraint<const D: usize>(&mut self, x: &Block) {
        assert!(D <= MAX_D, "constraint degree {D} exceeds MAX_D={MAX_D}");
        let y = if D == MAX_D { *x } else { mul(*x, self.delta_pow[MAX_D - D]) };
        self.h.set(0, y);
        self.h.next();
    }

    #[inline(always)]
    fn fast_val1_mac(&self, a: &Block) -> Option<Block> {
        Some(*a)
    }

    #[inline(always)]
    fn fast_val1_from_parts(&self, mac: Block, _top: Block) -> Block {
        mac
    }

    #[inline(always)]
    fn val_inner_product(&self, a: &[Block], b: &[Block]) -> Block {
        debug_assert_eq!(a.len(), b.len());
        let mut acc = Wide::zero();
        for (&x, &r) in a.iter().zip(b.iter()) {
            acc.add_mul(x, r);
        }
        acc.reduce()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_poly_mul<const A: usize, const B: usize, const C: usize>() {
        let a: [Block; A] = core::array::from_fn(|i| {
            let x = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            Block::from_u64(x, x.rotate_left(23) ^ 0xa5a5_5a5a_f0f0_0f0f)
        });
        let b: [Block; B] = core::array::from_fn(|j| {
            let y = (j as u64 + 17).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            Block::from_u64(y ^ 0x1234_5678_9abc_def0, y.rotate_right(19))
        });
        let mut got = [Wide::zero(); C];
        poly_mul_into(&a, &b, &mut got);
        let mut want = [Wide::zero(); C];
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                if i + j < C {
                    want[i + j].add_mul(x, y);
                }
            }
        }
        for k in 0..C {
            assert_eq!(got[k].reduce(), want[k].reduce(), "shape ({A}x{B}->{C}) coeff {k}");
        }
    }

    #[test]
    fn karatsuba_poly_mul_matches_schoolbook() {
        check_poly_mul::<2, 2, 4>();
        check_poly_mul::<3, 3, 6>();
        check_poly_mul::<3, 6, 9>();
        check_poly_mul::<4, 4, 8>();
        check_poly_mul::<8, 8, 16>();
        check_poly_mul::<9, 9, 18>();
        check_poly_mul::<9, 18, 27>();
        check_poly_mul::<16, 16, 32>();
    }
}
