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

//! WebAssembly SIMD128 backend: constant-time `u8x16_swizzle` GF(256) multiply-add.

use super::Backend;
use core::arch::wasm32::*;

pub struct WasmSimd;

const M0: v128 = u8x16(0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff);
const M1: v128 = u8x16(0, 0, 0xff, 0xff, 0, 0, 0xff, 0xff, 0, 0, 0xff, 0xff, 0, 0, 0xff, 0xff);
const M2: v128 = u8x16(0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff);
const M3: v128 = u8x16(0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff);

#[inline(always)]
fn xtime(v: v128) -> v128 {
    let hi = i8x16_shr(v, 7);
    v128_xor(u8x16_shl(v, 1), v128_and(hi, u8x16_splat(0x1b)))
}

impl Backend for WasmSimd {
    type Ch = v128;
    type Sc = (v128, v128);
    type Acc = v128;

    #[inline(always)]
    fn zero() -> v128 {
        u8x16_splat(0)
    }
    #[inline(always)]
    fn splat(b: u8) -> v128 {
        u8x16_splat(b)
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> v128 {
        unsafe { v128_load(p.cast()) }
    }
    #[inline(always)]
    unsafe fn store(p: *mut u8, v: v128) {
        unsafe { v128_store(p.cast(), v) }
    }
    #[inline(always)]
    fn xor(a: v128, b: v128) -> v128 {
        v128_xor(a, b)
    }
    #[inline(always)]
    fn and(a: v128, b: v128) -> v128 {
        v128_and(a, b)
    }
    #[inline(always)]
    fn sc(c: u8) -> (v128, v128) {
        let c1 = u8x16_splat(c);
        let c2 = xtime(c1);
        let c4 = xtime(c2);
        let c8 = xtime(c4);
        let lo = v128_xor(v128_xor(v128_and(c1, M0), v128_and(c2, M1)), v128_xor(v128_and(c4, M2), v128_and(c8, M3)));
        let c16 = xtime(c8);
        let c32 = xtime(c16);
        let c64 = xtime(c32);
        let c128 = xtime(c64);
        let hi =
            v128_xor(v128_xor(v128_and(c16, M0), v128_and(c32, M1)), v128_xor(v128_and(c64, M2), v128_and(c128, M3)));
        (lo, hi)
    }
    #[inline(always)]
    fn acc_zero() -> v128 {
        u8x16_splat(0)
    }
    #[inline(always)]
    fn madd(acc: &mut v128, a: v128, c: (v128, v128)) {
        let lo = v128_and(a, u8x16_splat(0x0f));
        let hi = u8x16_shr(a, 4);
        let p = v128_xor(u8x16_swizzle(c.0, lo), u8x16_swizzle(c.1, hi));
        *acc = v128_xor(*acc, p);
    }
    #[inline(always)]
    fn reduce(acc: v128) -> v128 {
        acc
    }
    #[inline(always)]
    fn mul_u8(a: u8, b: u8) -> u8 {
        let c = Self::sc(b);
        let mut acc = Self::acc_zero();
        Self::madd(&mut acc, u8x16_splat(a), c);
        u8x16_extract_lane::<0>(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uov::backend::soft::Soft;

    /// Exhaustively verify every GF(256) byte pair (256 x 256 = 65,536) across all 16 SIMD lanes
    /// against the portable `Soft` backend.
    #[test]
    fn exhaustive_gf256_matches_soft_all_lanes() {
        for b in 0u8..=255 {
            let sc_w = WasmSimd::sc(b);
            let sc_s = Soft::sc(b);
            for hi_nib in 0u8..16 {
                let mut chunk = [0u8; 16];
                for lane in 0..16 {
                    chunk[lane] = (hi_nib << 4) | (lane as u8);
                }
                let mut acc_w = WasmSimd::acc_zero();
                let mut acc_s = Soft::acc_zero();
                let a_w = unsafe { WasmSimd::load(chunk.as_ptr()) };
                let a_s = unsafe { Soft::load(chunk.as_ptr()) };
                WasmSimd::madd(&mut acc_w, a_w, sc_w);
                Soft::madd(&mut acc_s, a_s, sc_s);
                let mut out_w = [0u8; 16];
                let mut out_s = [0u8; 16];
                unsafe {
                    WasmSimd::store(out_w.as_mut_ptr(), WasmSimd::reduce(acc_w));
                    Soft::store(out_s.as_mut_ptr(), Soft::reduce(acc_s));
                }
                assert_eq!(out_w, out_s, "mismatch for b={b:#04x}, hi_nib={hi_nib:#x}");
                for lane in 0..16 {
                    assert_eq!(WasmSimd::mul_u8(chunk[lane], b), out_s[lane]);
                }
            }
        }
    }
}
