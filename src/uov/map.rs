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

//! The public map, and the operations on vectors of M elements it's built from.

use super::*;

// A vector of M = 45 elements is handled as three chunks at offsets 0, 16 and 29. The last two
// overlap, but all operations are lane-wise, so the overlapping lanes always agree.
pub(super) const C2: usize = M - 16;

pub(super) type Ch45<B> = [<B as Backend>::Ch; 3];
pub(crate) type Acc45<B> = [<B as Backend>::Acc; 3];

/// # Safety
/// `p` must be valid for reading M bytes.
#[inline(always)]
pub(super) unsafe fn load45<B: Backend>(p: *const u8) -> Ch45<B> {
    unsafe { [B::load(p), B::load(p.add(16)), B::load(p.add(C2))] }
}

/// # Safety
/// `p` must be valid for writing M bytes.
#[inline(always)]
pub(super) unsafe fn store45<B: Backend>(p: *mut u8, v: Ch45<B>) {
    unsafe {
        B::store(p, v[0]);
        B::store(p.add(16), v[1]);
        B::store(p.add(C2), v[2]);
    }
}

#[inline(always)]
pub(crate) fn acc45_zero<B: Backend>() -> Acc45<B> {
    [B::acc_zero(); 3]
}

#[inline(always)]
pub(super) fn madd45<B: Backend>(acc: &mut Acc45<B>, a: &Ch45<B>, c: B::Sc) {
    for t in 0..3 {
        B::madd(&mut acc[t], a[t], c);
    }
}

#[inline(always)]
pub(super) fn madd45x2<B: Backend>(acc: &mut Acc45<B>, a: &Ch45<B>, c: B::Sc, b: &Ch45<B>, d: B::Sc) {
    for t in 0..3 {
        B::madd2(&mut acc[t], a[t], c, b[t], d);
    }
}

#[inline(always)]
pub(super) fn reduce45<B: Backend>(acc: Acc45<B>) -> Ch45<B> {
    [B::reduce(acc[0]), B::reduce(acc[1]), B::reduce(acc[2])]
}

/// acc += sum_t coeffs[t] * vec_t, where vec_t is the M-byte vector at `off + M * t` in `base`.
#[inline(always)]
pub(crate) fn row_madd<B: Backend>(acc: &mut Acc45<B>, base: &[u8], off: usize, coeffs: &[u8]) {
    assert!(coeffs.len().checked_mul(M).and_then(|n| off.checked_add(n)).is_some_and(|end| end <= base.len()));
    let p = unsafe { base.as_ptr().add(off) };
    let pairs = coeffs.len() / 2;
    for t in 0..pairs {
        let x0 = unsafe { load45::<B>(p.add(M * 2 * t)) };
        let x1 = unsafe { load45::<B>(p.add(M * (2 * t + 1))) };
        madd45x2::<B>(acc, &x0, B::sc(coeffs[2 * t]), &x1, B::sc(coeffs[2 * t + 1]));
    }
    if coeffs.len() % 2 == 1 {
        let t = coeffs.len() - 1;
        let x = unsafe { load45::<B>(p.add(M * t)) };
        madd45::<B>(acc, &x, B::sc(coeffs[t]));
    }
}

/// For j in 0..M: dst[off(j)..][..M] += sum_k cs[k][j] * xs[k].
#[inline(always)]
pub(super) fn lincomb_kernel<B: Backend>(xs: &[Ch45<B>], cs: &[[u8; M]], dst: &mut [u8], off: impl Fn(usize) -> usize) {
    assert_eq!(xs.len(), cs.len());
    const J: usize = 3;
    for jb in (0..M).step_by(J) {
        let mut acc = [acc45_zero::<B>(); J];
        let (xs2, xs1) = xs.as_chunks::<2>();
        let (cs2, cs1) = cs.as_chunks::<2>();
        for (x, c) in xs2.iter().zip(cs2) {
            for jj in 0..J {
                let (s0, s1) = (B::sc(c[0][jb + jj]), B::sc(c[1][jb + jj]));
                madd45x2::<B>(&mut acc[jj], &x[0], s0, &x[1], s1);
            }
        }
        for (x, c) in xs1.iter().zip(cs1) {
            for jj in 0..J {
                madd45::<B>(&mut acc[jj], x, B::sc(c[jb + jj]));
            }
        }
        for (jj, a) in acc.into_iter().enumerate() {
            let o = off(jb + jj);
            assert!(o.checked_add(M).is_some_and(|end| end <= dst.len()));
            let r = reduce45::<B>(a);
            unsafe {
                let p = dst.as_mut_ptr().add(o);
                let d = load45::<B>(p);
                store45::<B>(p, [B::xor(d[0], r[0]), B::xor(d[1], r[1]), B::xor(d[2], r[2])]);
            }
        }
    }
}

/// dst = sum_i coeffs[i] * src[i * L..(i + 1) * L], where `L = dst.len()`.
pub(super) fn lincomb_long<B: Backend>(dst: &mut [u8], src: &[u8], coeffs: &[u8]) {
    const G: usize = 8;
    let len = dst.len();
    assert!((16..=2048).contains(&len));
    assert!(coeffs.len().checked_mul(len).is_some_and(|end| end <= src.len()));
    // Chunk offsets, with the last chunk overlapping its predecessor and the list padded to a
    // multiple of G by repeating the last offset.
    let n_chunks = len.div_ceil(16);
    let n_padded = n_chunks.div_ceil(G) * G;
    let mut offs = [0usize; 2048 / 16 + G];
    for (t, o) in offs[..n_padded].iter_mut().enumerate() {
        *o = (16 * t).min(len - 16);
    }
    for g in offs[..n_padded].as_chunks::<G>().0 {
        let mut acc = [B::acc_zero(); G];
        let (c2, c1) = coeffs.as_chunks::<2>();
        for (i, c) in c2.iter().enumerate() {
            let (s0, s1) = (B::sc(c[0]), B::sc(c[1]));
            let b0 = unsafe { src.as_ptr().add(2 * i * len) };
            let b1 = unsafe { b0.add(len) };
            for q in 0..G {
                let (x0, x1) = unsafe { (B::load(b0.add(g[q])), B::load(b1.add(g[q]))) };
                B::madd2(&mut acc[q], x0, s0, x1, s1);
            }
        }
        if let [c] = c1 {
            let s = B::sc(*c);
            let base = unsafe { src.as_ptr().add(2 * c2.len() * len) };
            for q in 0..G {
                B::madd(&mut acc[q], unsafe { B::load(base.add(g[q])) }, s);
            }
        }
        for q in 0..G {
            unsafe { B::store(dst.as_mut_ptr().add(g[q]), B::reduce(acc[q])) };
        }
    }
}

/// sum_{i <= j < U::V} P1[i][j] v_i v_j
pub(super) fn eval_p1<B: Backend, U: UovParams>(p1: &[u8], v: &[u8]) -> Acc45<B> {
    assert_eq!(p1.len(), U::P1_BYTES);
    assert_eq!(v.len(), U::V);
    let mut y = acc45_zero::<B>();
    for i in 0..U::V {
        let mut inner = acc45_zero::<B>();
        row_madd::<B>(&mut inner, p1, p1_off::<U>(i, i), &v[i..U::V]);
        madd45::<B>(&mut y, &reduce45::<B>(inner), B::sc(v[i]));
    }
    y
}

pub(crate) fn store_target<B: Backend>(acc: Acc45<B>) -> Target {
    let mut out = [0u8; M];
    unsafe { store45::<B>(out.as_mut_ptr(), reduce45::<B>(acc)) };
    out
}

/// P(x) for the expanded public key `pk`, in constant time.
pub(super) fn eval<B: Backend, U: UovParams>(pk: &[u8], x: &[u8]) -> Target {
    assert_eq!(pk.len(), U::EXPANDED_PUBLIC_KEY_BYTES);
    assert_eq!(x.len(), U::N);
    let mut y = acc45_zero::<B>();
    for i in 0..U::V {
        let mut inner = acc45_zero::<B>();
        row_madd::<B>(&mut inner, pk, p1_off::<U>(i, i), &x[i..U::V]);
        row_madd::<B>(&mut inner, pk, U::P1_BYTES + p2_off(i, 0), &x[U::V..U::N]);
        madd45::<B>(&mut y, &reduce45::<B>(inner), B::sc(x[i]));
    }
    for a in 0..O {
        let mut inner = acc45_zero::<B>();
        row_madd::<B>(&mut inner, pk, U::P1_BYTES + U::P2_BYTES + p3_off(a, a), &x[U::V + a..U::N]);
        madd45::<B>(&mut y, &reduce45::<B>(inner), B::sc(x[U::V + a]));
    }
    store_target::<B>(y)
}

/// Evaluate only the `P1 + P2` part of `P(x)` from a shared `P1 || P2` buffer (`U::P1_BYTES + U::P2_BYTES`).
pub(super) fn eval_p1p2<B: Backend, U: UovParams>(p1p2: &[u8], x: &[u8]) -> Target {
    assert_eq!(p1p2.len(), U::P1_BYTES + U::P2_BYTES);
    assert_eq!(x.len(), U::N);
    let mut y = acc45_zero::<B>();
    for i in 0..U::V {
        let mut inner = acc45_zero::<B>();
        row_madd::<B>(&mut inner, p1p2, p1_off::<U>(i, i), &x[i..U::V]);
        row_madd::<B>(&mut inner, p1p2, U::P1_BYTES + p2_off(i, 0), &x[U::V..U::N]);
        madd45::<B>(&mut y, &reduce45::<B>(inner), B::sc(x[i]));
    }
    store_target::<B>(y)
}

/// Evaluate only the `P3` part of `P(x)` from a compact `P3` slice (`P3_BYTES`).
pub(super) fn eval_p3<B: Backend, U: UovParams>(p3: &[u8], x: &[u8]) -> Target {
    assert_eq!(p3.len(), P3_BYTES);
    assert_eq!(x.len(), U::N);
    let mut y = acc45_zero::<B>();
    for a in 0..O {
        let mut inner = acc45_zero::<B>();
        row_madd::<B>(&mut inner, p3, p3_off(a, a), &x[U::V + a..U::N]);
        madd45::<B>(&mut y, &reduce45::<B>(inner), B::sc(x[U::V + a]));
    }
    store_target::<B>(y)
}
