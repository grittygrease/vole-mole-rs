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

//! Preimage derivation (pqov's `ov_derive_preimage`).

use super::*;
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};
use zeroize::Zeroizing;

/// Solve L x = rhs in constant time, where `l` is column-major (column j is `l[j * M..][..M]`).
/// Returns None if L is singular. Matches pqov's gf256mat_gaussian_elim/back_substitute.
pub(super) fn solve<B: Backend>(l: &[u8; O * M], rhs: &[u8; M]) -> Option<[u8; O]> {
    const W: usize = 48;
    let mut rows = Zeroizing::new([[0u8; W]; M]);
    for (j, row) in rows.iter_mut().enumerate() {
        for c in 0..O {
            row[c] = l[c * M + j];
        }
        row[O] = rhs[j];
    }

    let mut ok = Choice::from(1);
    for i in 0..M {
        let t0 = i / 16;
        let mut ai = [B::zero(); 3];
        for t in t0..3 {
            ai[t] = unsafe { B::load(rows[i].as_ptr().add(16 * t)) };
        }
        let mut pivot = rows[i][i];
        for j in i + 1..M {
            let is_zero = pivot.ct_eq(&0);
            pivot.conditional_assign(&rows[j][i], is_zero);
            let mv = B::splat(mask(is_zero));
            for t in t0..3 {
                let aj = unsafe { B::load(rows[j].as_ptr().add(16 * t)) };
                ai[t] = B::xor(ai[t], B::and(mv, aj));
            }
        }
        ok &= !pivot.ct_eq(&0);
        let inv = B::sc(gf_inv::<B>(pivot));
        for t in t0..3 {
            ai[t] = B::mul(ai[t], inv);
            unsafe { B::store(rows[i].as_mut_ptr().add(16 * t), ai[t]) };
        }
        for j in i + 1..M {
            let f = B::sc(rows[j][i]);
            for t in t0..3 {
                let p = unsafe { rows[j].as_mut_ptr().add(16 * t) };
                unsafe { B::store(p, B::xor(B::load(p), B::mul(ai[t], f))) };
            }
        }
    }

    // Back substitution on the unit upper triangular system.
    let mut x = Zeroizing::new([0u8; W]);
    for (j, row) in rows.iter().enumerate() {
        x[j] = row[O];
    }
    let mut col = Zeroizing::new([0u8; W]);
    for i in (1..M).rev() {
        for j in 0..i {
            col[j] = rows[j][i];
        }
        col[i] = 0;
        let f = B::sc(x[i]);
        for t in 0..3 {
            unsafe {
                let p = x.as_mut_ptr().add(16 * t);
                let c = B::load(col.as_ptr().add(16 * t));
                B::store(p, B::xor(B::load(p), B::mul(c, f)));
            }
        }
    }

    // Whether L is singular is not secret (see derive_preimage).
    if bool::from(ok) { Some(x[..O].try_into().unwrap()) } else { None }
}

pub(super) fn derive_preimage<B: Backend, U: UovParams>(
    sk: &SecretKey<U>,
    pk: &PublicKey<U>,
    target: &Target,
) -> Result<U::Preimage, Error> {
    // vinegar <- H(target || sk_seed || DST || ctr)
    let mut prefix = Shake256::new();
    prefix.absorb(target);
    prefix.absorb(&sk.sk_seed);
    prefix.absorb(PREIMAGE_DST);

    let p1 = &pk.expanded[..U::P1_BYTES];
    for n_attempt in 0..MAX_ATTEMPT_VINEGAR {
        let mut h = prefix.clone();
        h.absorb(&[n_attempt as u8]);
        let mut vinegar = Zeroizing::new([0u8; MAX_V]);
        h.finalize(&mut vinegar[..U::V]);

        // L = sum_i v_i S_i, column-major.
        let mut l = Zeroizing::new([0u8; O * M]);
        lincomb_long::<B>(&mut l[..], &sk.s, &vinegar[..U::V]);
        let mut rhs = store_target::<B>(eval_p1::<B, U>(p1, &vinegar[..U::V]));
        for (r, &y) in rhs.iter_mut().zip(target) {
            *r ^= y;
        }
        // Rejection sampling: whether the system is singular is not secret.
        let Some(x) = solve::<B>(&l, &rhs) else {
            continue;
        };

        // w = (v + O x, x)
        let mut ox = Zeroizing::new([0u8; MAX_V]);
        lincomb_long::<B>(&mut ox[..U::V], &sk.o, &x);
        let mut w = U::zero_preimage();
        let w_mut = w.as_mut();
        for k in 0..U::V {
            w_mut[k] = vinegar[k] ^ ox[k];
        }
        w_mut[U::V..U::N].copy_from_slice(&x);
        return Ok(w);
    }
    Err(Error)
}
