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

//! GF(256) arithmetic, GF(2)[x] / (x^8 + x^4 + x^3 + x + 1), on vectors of 16 elements.

use subtle::{Choice, ConditionallySelectable};

/// Multiplication in GF(256) for `const` reduction-table generation and tests.
///
/// Runtime GF(256) multiplication in [`soft::Soft::mul_u8`] uses `subtle` instead so the compiler
/// cannot fold secret bit selections into branches or conditional moves.
pub(super) const fn gf_mul(a: u8, b: u8) -> u8 {
    let mut r = 0u8;
    let mut a = a;
    let mut i = 0;
    while i < 8 {
        r ^= a & 0u8.wrapping_sub((b >> i) & 1);
        a = (a << 1) ^ ((a >> 7) * 0x1b);
        i += 1;
    }
    r
}

/// Reduction tables for 16-bit carry-less products: the high byte h (< 0x80) contributes
/// `R_LO[h & 15] ^ R_HI[h >> 4]`.
#[cfg_attr(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")), allow(dead_code))]
pub(super) const R_LO: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut n = 0;
    while n < 16 {
        t[n] = gf_mul(n as u8, 0x1b);
        n += 1;
    }
    t
};
#[cfg_attr(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")), allow(dead_code))]
pub(super) const R_HI: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut n = 0;
    while n < 16 {
        t[n] = gf_mul((n as u8) << 4, 0x1b);
        n += 1;
    }
    t
};

/// 0xff if `c` is set, else 0x00.
#[inline(always)]
pub(super) fn mask(c: Choice) -> u8 {
    u8::conditional_select(&0, &0xff, c)
}

/// Vector operations on 16-byte chunks of GF(256) elements.
///
/// `Acc` accumulates sums of products of chunks with scalars, possibly unreduced.
pub(crate) trait Backend {
    type Ch: Copy;
    type Sc: Copy;
    type Acc: Copy;

    fn zero() -> Self::Ch;
    fn splat(b: u8) -> Self::Ch;
    /// # Safety
    /// `p` must be valid for reading 16 bytes.
    unsafe fn load(p: *const u8) -> Self::Ch;
    /// # Safety
    /// `p` must be valid for writing 16 bytes.
    unsafe fn store(p: *mut u8, v: Self::Ch);
    fn xor(a: Self::Ch, b: Self::Ch) -> Self::Ch;
    fn and(a: Self::Ch, b: Self::Ch) -> Self::Ch;
    fn sc(c: u8) -> Self::Sc;
    fn acc_zero() -> Self::Acc;
    /// acc += a * c
    fn madd(acc: &mut Self::Acc, a: Self::Ch, c: Self::Sc);
    fn reduce(acc: Self::Acc) -> Self::Ch;
    fn mul_u8(a: u8, b: u8) -> u8;

    /// acc += a * c + b * d
    #[inline(always)]
    fn madd2(acc: &mut Self::Acc, a: Self::Ch, c: Self::Sc, b: Self::Ch, d: Self::Sc) {
        Self::madd(acc, a, c);
        Self::madd(acc, b, d);
    }

    #[inline(always)]
    fn mul(a: Self::Ch, c: Self::Sc) -> Self::Ch {
        let mut acc = Self::acc_zero();
        Self::madd(&mut acc, a, c);
        Self::reduce(acc)
    }
}

/// Portable backend: bitwise multiplication on pairs of u64 lanes.
#[cfg_attr(
    any(
        all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    allow(dead_code)
)]
pub(super) mod soft;

/// NEON backend: carry-less multiplication (PMULL.8) with lazy reduction.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
#[allow(unused_unsafe)]
mod neon;

/// WebAssembly SIMD128 backend: constant-time `u8x16_swizzle` GF(256) multiply-add.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
pub(crate) type Native = neon::Neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) type Native = wasm::WasmSimd;
#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
pub(crate) type Native = soft::Soft;

/// Constant-time inversion in GF(256) (0 maps to 0): a^254.
pub(super) fn gf_inv<B: Backend>(a: u8) -> u8 {
    let a2 = B::mul_u8(a, a);
    let a4 = B::mul_u8(a2, a2);
    let a8 = B::mul_u8(a4, a4);
    let a16 = B::mul_u8(a8, a8);
    let a32 = B::mul_u8(a16, a16);
    let a64 = B::mul_u8(a32, a32);
    let a128 = B::mul_u8(a64, a64);
    let r = B::mul_u8(a2, a4);
    let r = B::mul_u8(r, a8);
    let r = B::mul_u8(r, a16);
    let r = B::mul_u8(r, a32);
    let r = B::mul_u8(r, a64);
    B::mul_u8(r, a128)
}
