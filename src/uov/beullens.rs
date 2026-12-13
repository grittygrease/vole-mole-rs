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

//! Free UOV public-key compression (Beullens, IACR ePrint 2026/3081, Algorithm 2).
//!
//! Prescribes `U::BEULLENS_PRESCRIBED_BYTES = M + (O - 2) * U::V` bytes of `P^(3)` directly from
//! `pk_seed` by solving the biaffine off-diagonal equations for the columns of `O` over `GF(256)`
//! via constant-time batched Gaussian elimination. Signing, verification, and VOLEitH circuits
//! operate on the exact same expanded public map with zero runtime overhead.

use super::*;
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};
use zeroize::Zeroizing;

const MAX_KEYGEN_ATTEMPTS: u32 = 256;

/// Return the number of prescribed equation coordinates in cell `P^(3)[a, b]` (`a <= b`).
#[inline(always)]
const fn prescribed_in_cell<U: UovParams>(a: usize, b: usize) -> usize {
    if a == 0 && b >= 1 {
        M
    } else if a == 1 && b >= 2 {
        U::ROW1_PRESCRIBED
    } else {
        0
    }
}

/// Build `L_i^T` (`M x U::V`, row-major: `out[k * U::V + w]`) from `P^(1)`, `P^(2)`, and secret
/// oil column `o_i` in branchless constant time using the SIMD `Backend` primitives.
fn build_l_transpose<B: Backend, U: UovParams>(
    p1: &[u8],
    p2: &[u8],
    o_i: &[u8; MAX_V],
    i_col: usize,
) -> Zeroizing<[u8; M * MAX_V]> {
    assert_eq!(p1.len(), U::P1_BYTES);
    assert_eq!(p2.len(), U::P2_BYTES);
    assert!(i_col < O);
    let mut lt = Zeroizing::new([0u8; M * MAX_V]);
    for w in 0..U::V {
        let mut acc = acc45_zero::<B>();
        for u in 0..U::V {
            if u == w {
                continue;
            }
            let (lo, hi) = if u < w { (u, w) } else { (w, u) };
            let x = unsafe { load45::<B>(p1.as_ptr().add(p1_off::<U>(lo, hi))) };
            madd45::<B>(&mut acc, &x, B::sc(o_i[u]));
        }
        let mut col = store_target::<B>(acc);
        let p2_w = &p2[p2_off(w, i_col)..p2_off(w, i_col) + M];
        for k in 0..M {
            col[k] ^= p2_w[k];
            lt[k * U::V + w] = col[k];
        }
    }
    lt
}

/// Compute `c_{i, j} = sum_{u=0}^{U::V-1} o_i[u] * P^(2)[u, j]` in `GF(256)^M` in constant time.
fn compute_const_term<B: Backend, U: UovParams>(p2: &[u8], o_i: &[u8; MAX_V], j_col: usize) -> [u8; M] {
    assert_eq!(p2.len(), U::P2_BYTES);
    assert!(j_col < O);
    let mut acc = acc45_zero::<B>();
    for u in 0..U::V {
        let x = unsafe { load45::<B>(p2.as_ptr().add(p2_off(u, j_col))) };
        madd45::<B>(&mut acc, &x, B::sc(o_i[u]));
    }
    store_target::<B>(acc)
}

/// Solve an underdetermined `M x U::V` linear system `L x = rhs` over `GF(256)` in constant time,
/// fixing the `U::V - M` free coordinates to `u_rand[M..U::V]` and solving the leading `M x M`
/// block with `preimage::solve` (branchless SIMD Gaussian elimination).
fn solve_underdetermined_m_by_v<B: Backend, U: UovParams>(
    lt: &[u8; M * MAX_V],
    rhs: &[u8; M],
    u_rand: &[u8; MAX_V],
) -> Option<Zeroizing<[u8; MAX_V]>> {
    let mut adj = Zeroizing::new(*rhs);
    for k in 0..M {
        let row = &lt[k * U::V..(k + 1) * U::V];
        let mut dot = 0u8;
        for w in M..U::V {
            dot ^= B::mul_u8(row[w], u_rand[w]);
        }
        adj[k] ^= dot;
    }

    // Column-major leading M x M block for constant-time preimage::solve.
    let mut l_head = Zeroizing::new([0u8; O * M]);
    for c in 0..M {
        for r in 0..M {
            l_head[c * M + r] = lt[r * U::V + c];
        }
    }

    let x_head = Zeroizing::new(preimage::solve::<B>(&l_head, &adj)?);
    let mut sol = Zeroizing::new(*u_rand);
    sol[..M].copy_from_slice(&x_head[..]);
    Some(sol)
}

/// Solve a batched square `U::V x U::V` linear system `A X = RHS` over `GF(256)` for
/// `num_rhs = O - 2` columns simultaneously in branchless constant time.
fn solve_batched_v_by_v<B: Backend, U: UovParams>(
    a: &[u8; MAX_V * MAX_V],
    rhs: &[u8; MAX_V * (O - 2)],
) -> Option<Zeroizing<[u8; (O - 2) * MAX_V]>> {
    // Disjoint 16-byte SIMD chunk layout:
    //   chunks 0..5 (bytes 0..80): V x V matrix A (V <= 76 <= 80)
    //   chunks 5..8 (bytes 80..128): V x (O - 2) RHS block (O - 2 = 43 <= 48)
    const A_CHUNKS: usize = 5;
    const RHS_OFF: usize = A_CHUNKS * 16;
    const TOTAL_CHUNKS: usize = 8;
    const W: usize = TOTAL_CHUNKS * 16;
    const NUM_RHS: usize = O - 2;
    const _: () = assert!(MAX_V <= RHS_OFF && NUM_RHS <= W - RHS_OFF);

    let mut rows = Zeroizing::new([[0u8; W]; MAX_V]);
    for r in 0..U::V {
        rows[r][..U::V].copy_from_slice(&a[r * U::V..(r + 1) * U::V]);
        rows[r][RHS_OFF..RHS_OFF + NUM_RHS].copy_from_slice(&rhs[r * NUM_RHS..(r + 1) * NUM_RHS]);
    }

    let mut ok = Choice::from(1);
    for i in 0..U::V {
        let t0 = i / 16;
        let mut ai = [B::zero(); TOTAL_CHUNKS];
        for t in t0..TOTAL_CHUNKS {
            ai[t] = unsafe { B::load(rows[i].as_ptr().add(16 * t)) };
        }
        let mut pivot = rows[i][i];
        for j in i + 1..U::V {
            let is_zero = pivot.ct_eq(&0);
            pivot.conditional_assign(&rows[j][i], is_zero);
            let mv = B::splat(mask(is_zero));
            for t in t0..TOTAL_CHUNKS {
                let aj = unsafe { B::load(rows[j].as_ptr().add(16 * t)) };
                ai[t] = B::xor(ai[t], B::and(mv, aj));
            }
        }
        ok &= !pivot.ct_eq(&0);
        let inv = B::sc(gf_inv::<B>(pivot));
        for t in t0..TOTAL_CHUNKS {
            ai[t] = B::mul(ai[t], inv);
            unsafe { B::store(rows[i].as_mut_ptr().add(16 * t), ai[t]) };
        }
        for j in i + 1..U::V {
            let f = B::sc(rows[j][i]);
            for t in t0..TOTAL_CHUNKS {
                let p = unsafe { rows[j].as_mut_ptr().add(16 * t) };
                unsafe { B::store(p, B::xor(B::load(p), B::mul(ai[t], f))) };
            }
        }
    }

    // Branchless SIMD back-substitution on the disjoint RHS chunks 5..8.
    for i in (1..U::V).rev() {
        let mut ri = [B::zero(); TOTAL_CHUNKS - A_CHUNKS];
        for (idx, t) in (A_CHUNKS..TOTAL_CHUNKS).enumerate() {
            ri[idx] = unsafe { B::load(rows[i].as_ptr().add(16 * t)) };
        }
        for r in 0..i {
            let f = B::sc(rows[r][i]);
            for (idx, t) in (A_CHUNKS..TOTAL_CHUNKS).enumerate() {
                let p = unsafe { rows[r].as_mut_ptr().add(16 * t) };
                unsafe { B::store(p, B::xor(B::load(p), B::mul(ri[idx], f))) };
            }
        }
    }

    if !bool::from(ok) {
        return None;
    }

    let mut out = Zeroizing::new([0u8; NUM_RHS * MAX_V]);
    for col in 0..NUM_RHS {
        for r in 0..U::V {
            out[col * U::V + r] = rows[r][RHS_OFF + col];
        }
    }
    Some(out)
}

/// Check that every prescribed `P^(3)` coordinate matches `r_targets` in constant time.
fn check_prescribed_p3<U: UovParams>(p3: &[u8; P3_BYTES], r_targets: &[u8]) -> bool {
    assert_eq!(r_targets.len(), U::BEULLENS_PRESCRIBED_BYTES);
    let mut eq = Choice::from(1);
    let mut r_pos = 0usize;
    eq &= p3[p3_off(0, 1)..p3_off(0, 1) + M].ct_eq(&r_targets[r_pos..r_pos + M]);
    r_pos += M;
    for j in 2..O {
        eq &= p3[p3_off(0, j)..p3_off(0, j) + M].ct_eq(&r_targets[r_pos..r_pos + M]);
        r_pos += M;
        eq &= p3[p3_off(1, j)..p3_off(1, j) + U::ROW1_PRESCRIBED].ct_eq(&r_targets[r_pos..r_pos + U::ROW1_PRESCRIBED]);
        r_pos += U::ROW1_PRESCRIBED;
    }
    debug_assert_eq!(r_pos, U::BEULLENS_PRESCRIBED_BYTES);
    bool::from(eq)
}

/// Pack non-prescribed `P^(3)` bytes after validating in constant time that all prescribed bytes
/// match `r_targets`.
fn pack_beullens_pk_checked<U: UovParams>(
    pk_seed: &[u8; PK_SEED_BYTES],
    p3: &[u8; P3_BYTES],
    r_targets: &[u8],
) -> Result<Box<U::BeullensPublicKeyBytes>, Error> {
    if !check_prescribed_p3::<U>(p3, r_targets) {
        return Err(Error);
    }
    let mut out = vec![0u8; U::BEULLENS_PUBLIC_KEY_BYTES];
    out[..PK_SEED_BYTES].copy_from_slice(pk_seed);
    let mut pos = PK_SEED_BYTES;
    for a in 0..O {
        for b in a..O {
            let skip = prescribed_in_cell::<U>(a, b);
            let cell = &p3[p3_off(a, b)..p3_off(a, b) + M];
            let rem = &cell[skip..];
            out[pos..pos + rem.len()].copy_from_slice(rem);
            pos += rem.len();
        }
    }
    debug_assert_eq!(pos, U::BEULLENS_PUBLIC_KEY_BYTES);
    Ok(U::beullens_pk_box_from_vec(out))
}

/// Validate that `p3` matches the seed-prescribed Beullens bytes and pack the remaining bytes.
pub(super) fn pack_beullens_pk<U: UovParams>(
    pk_seed: &[u8; PK_SEED_BYTES],
    p3: &[u8; P3_BYTES],
) -> Result<Box<U::BeullensPublicKeyBytes>, Error> {
    let mut stream = Zeroizing::new(vec![0u8; U::P1_BYTES + U::P2_BYTES + U::BEULLENS_PRESCRIBED_BYTES]);
    expand_p1p2(pk_seed, &mut stream);
    let r_targets = &stream[U::P1_BYTES + U::P2_BYTES..];
    pack_beullens_pk_checked::<U>(pk_seed, p3, r_targets)
}

/// Reconstruct an expanded `SecretKey<U>` from compact Beullens secret bytes (`vinegar_seed || O`)
/// and its matching `PublicKey<U>` without re-solving linear systems, verifying in constant time
/// that `O` reproduces `P^(3)`.
pub(super) fn expand_beullens_secret_key<B: Backend, U: UovParams>(
    sk_bytes: &[u8],
    pk: &PublicKey<U>,
) -> Result<SecretKey<U>, Error> {
    if sk_bytes.len() != U::BEULLENS_SECRET_KEY_BYTES {
        return Err(Error);
    }
    let mut sk_seed = Zeroizing::new([0u8; SECRET_KEY_BYTES]);
    sk_seed.copy_from_slice(&sk_bytes[..SECRET_KEY_BYTES]);
    let o: Box<[u8]> = sk_bytes[SECRET_KEY_BYTES..].to_vec().into_boxed_slice();

    let (ep1, rest) = pk.expanded.split_at(U::P1_BYTES);
    let (ep2, expected_p3) = rest.split_at(U::P2_BYTES);
    let mut p3_check = Box::new([0u8; P3_BYTES]);
    let s = compute_p3_and_s::<B, U>(ep1, ep2, &o, &mut p3_check);

    // Construct `SecretKey` (which implements `ZeroizeOnDrop`) before checking `P^(3)` so
    // `sk_seed`, `o`, and `s` are automatically wiped on mismatch or unwind.
    let sk = SecretKey { sk_seed: *sk_seed, o, s, _uov: PhantomData };
    if !bool::from(p3_check.as_slice().ct_eq(expected_p3)) {
        return Err(Error);
    }
    Ok(sk)
}

/// Expand a Beullens-compressed public key (`U::BEULLENS_PUBLIC_KEY_BYTES`) into a standard
/// `PublicKey<U>`.
pub(super) fn expand_beullens_pk<U: UovParams>(compressed: &[u8]) -> PublicKey<U> {
    assert_eq!(compressed.len(), U::BEULLENS_PUBLIC_KEY_BYTES);
    let pk_seed: &[u8; PK_SEED_BYTES] = compressed[..PK_SEED_BYTES].try_into().unwrap();
    let mut stream = Zeroizing::new(vec![0u8; U::P1_BYTES + U::P2_BYTES + U::BEULLENS_PRESCRIBED_BYTES]);
    expand_p1p2(pk_seed, &mut stream);
    let (p1p2, r_targets) = stream.split_at(U::P1_BYTES + U::P2_BYTES);

    let mut expanded = vec![0u8; U::EXPANDED_PUBLIC_KEY_BYTES].into_boxed_slice();
    expanded[..U::P1_BYTES + U::P2_BYTES].copy_from_slice(p1p2);

    let p3 = &mut expanded[U::P1_BYTES + U::P2_BYTES..];
    let mut r_pos = 0usize;
    p3[p3_off(0, 1)..p3_off(0, 1) + M].copy_from_slice(&r_targets[r_pos..r_pos + M]);
    r_pos += M;
    for j in 2..O {
        p3[p3_off(0, j)..p3_off(0, j) + M].copy_from_slice(&r_targets[r_pos..r_pos + M]);
        r_pos += M;
        p3[p3_off(1, j)..p3_off(1, j) + U::ROW1_PRESCRIBED]
            .copy_from_slice(&r_targets[r_pos..r_pos + U::ROW1_PRESCRIBED]);
        r_pos += U::ROW1_PRESCRIBED;
    }
    debug_assert_eq!(r_pos, U::BEULLENS_PRESCRIBED_BYTES);

    let mut s_pos = PK_SEED_BYTES;
    for a in 0..O {
        for b in a..O {
            let skip = prescribed_in_cell::<U>(a, b);
            let rem_len = M - skip;
            let cell = &mut p3[p3_off(a, b)..p3_off(a, b) + M];
            cell[skip..].copy_from_slice(&compressed[s_pos..s_pos + rem_len]);
            s_pos += rem_len;
        }
    }
    debug_assert_eq!(s_pos, U::BEULLENS_PUBLIC_KEY_BYTES);

    let mut standard_bytes: Box<[u8; PUBLIC_KEY_BYTES]> =
        vec![0u8; PUBLIC_KEY_BYTES].into_boxed_slice().try_into().unwrap();
    standard_bytes[..PK_SEED_BYTES].copy_from_slice(pk_seed);
    standard_bytes[PK_SEED_BYTES..].copy_from_slice(&expanded[U::P1_BYTES + U::P2_BYTES..]);

    let mut digest = [0u8; PUBLIC_KEY_DIGEST_BYTES];
    shake256(&[&standard_bytes[..]], &mut digest);
    PublicKey { bytes: standard_bytes, expanded, digest, _uov: PhantomData }
}

/// Generate a UOV key pair using Beullens (ePrint 2026/3081, Algorithm 2).
///
/// Stores a domain-separated `vinegar_seed = SHAKE256("UOV-VINEGAR-SEED-BEULLENS" || pk_seed || sk_seed)`
/// in `SecretKey.sk_seed` so generating both standard and Beullens keys from the same `sk_seed`
/// never reuses a vinegar vector on the same target.
pub(super) fn keygen_beullens<B: Backend, U: UovParams>(
    sk_seed: &[u8; SECRET_KEY_BYTES],
) -> Result<BeullensGenerated<U>, Error> {
    keygen_beullens_with_limit::<B, U>(sk_seed, MAX_KEYGEN_ATTEMPTS)
}

fn keygen_beullens_with_limit<B: Backend, U: UovParams>(
    sk_seed: &[u8; SECRET_KEY_BYTES],
    max_attempts: u32,
) -> Result<BeullensGenerated<U>, Error> {
    // Hoist the 286+ KiB AES-CTR expansion buffer outside the rejection loop and zeroize on drop.
    let mut stream = Zeroizing::new(vec![0u8; U::P1_BYTES + U::P2_BYTES + U::BEULLENS_PRESCRIBED_BYTES]);
    let mut h_out = Zeroizing::new([0u8; PK_SEED_BYTES + 2 * MAX_V]);
    let mut o0 = Zeroizing::new([0u8; MAX_V]);
    let mut u1 = Zeroizing::new([0u8; MAX_V]);
    let mut a_mat = Zeroizing::new([0u8; MAX_V * MAX_V]);
    let mut rhs_all = Zeroizing::new([0u8; MAX_V * (O - 2)]);

    for attempt in 0..max_attempts {
        // Derive (pk_seed, o_0, u_1) from sk_seed || DST || attempt
        let h_len = PK_SEED_BYTES + 2 * U::V;
        shake256(&[sk_seed, b"beullens-2026-3081-uov-keygen", &attempt.to_le_bytes()], &mut h_out[..h_len]);
        let pk_seed: [u8; PK_SEED_BYTES] = h_out[..PK_SEED_BYTES].try_into().unwrap();
        o0[..U::V].copy_from_slice(&h_out[PK_SEED_BYTES..PK_SEED_BYTES + U::V]);
        u1[..U::V].copy_from_slice(&h_out[PK_SEED_BYTES + U::V..h_len]);

        // Expand P1 || P2 || R from pk_seed
        expand_p1p2(&pk_seed, &mut stream);
        let (p1p2, r_targets) = stream.split_at(U::P1_BYTES + U::P2_BYTES);
        let (p1, p2) = p1p2.split_at(U::P1_BYTES);

        // Step 1: Build L_0^T (M x V) and solve for o_1 so P^(3)[0, 1] == r_1
        let l0_t = build_l_transpose::<B, U>(p1, p2, &o0, 0);
        let c01 = compute_const_term::<B, U>(p2, &o0, 1);
        let mut rhs1 = [0u8; M];
        for k in 0..M {
            rhs1[k] = r_targets[k] ^ c01[k];
        }
        let Some(o1) = solve_underdetermined_m_by_v::<B, U>(&l0_t, &rhs1, &u1) else {
            continue;
        };

        // Step 2: Build L_1^T (M x V); form common V x V matrix A = [L_0^T; (L_1^T)[0..ROW1_PRESCRIBED]]
        let l1_t = build_l_transpose::<B, U>(p1, p2, &o1, 1);
        a_mat[..M * U::V].copy_from_slice(&l0_t[..M * U::V]);
        a_mat[M * U::V..U::V * U::V].copy_from_slice(&l1_t[..U::ROW1_PRESCRIBED * U::V]);

        // Assemble batched RHS for j = 2..O (O - 2 = 43 columns)
        const NUM_RHS: usize = O - 2;
        let mut r_pos = M;
        for (col_idx, j) in (2..O).enumerate() {
            let c0j = compute_const_term::<B, U>(p2, &o0, j);
            let c1j = compute_const_term::<B, U>(p2, &o1, j);
            for k in 0..M {
                rhs_all[k * NUM_RHS + col_idx] = r_targets[r_pos + k] ^ c0j[k];
            }
            r_pos += M;
            for k in 0..U::ROW1_PRESCRIBED {
                rhs_all[(M + k) * NUM_RHS + col_idx] = r_targets[r_pos + k] ^ c1j[k];
            }
            r_pos += U::ROW1_PRESCRIBED;
        }
        debug_assert_eq!(r_pos, U::BEULLENS_PRESCRIBED_BYTES);

        let Some(o_rest) = solve_batched_v_by_v::<B, U>(&a_mat, &rhs_all) else {
            continue;
        };

        // Assemble full oil matrix O (column-major, U::O_BYTES bytes)
        let mut o_vec = vec![0u8; U::O_BYTES];
        o_vec[0..U::V].copy_from_slice(&o0[..U::V]);
        o_vec[U::V..2 * U::V].copy_from_slice(&o1[..U::V]);
        o_vec[2 * U::V..].copy_from_slice(&o_rest[..NUM_RHS * U::V]);
        let o: Box<[u8]> = o_vec.into_boxed_slice();

        // Compute P^(3) and S via shared compute_p3_and_s helper
        let mut expanded = vec![0u8; U::EXPANDED_PUBLIC_KEY_BYTES].into_boxed_slice();
        expanded[..U::P1_BYTES + U::P2_BYTES].copy_from_slice(p1p2);
        let (ep1p2, p3_slice) = expanded.split_at_mut(U::P1_BYTES + U::P2_BYTES);
        let (ep1, ep2) = ep1p2.split_at(U::P1_BYTES);
        let p3: &mut [u8; P3_BYTES] = p3_slice.try_into().unwrap();
        let s = compute_p3_and_s::<B, U>(ep1, ep2, &o, p3);

        // Domain-separated vinegar seed binds `(U::N, U::V, pk_seed, sk_seed)` so standard,
        // shared-seed, Beullens, and cross-parameter keys derived from the same `sk_seed` never
        // reuse a vinegar vector on the same target.
        let param_id = [U::N as u8, U::V as u8];
        let mut vinegar_seed = Zeroizing::new([0u8; SECRET_KEY_BYTES]);
        shake256(&[b"UOV-VINEGAR-SEED-BEULLENS", &param_id, &pk_seed, sk_seed], &mut vinegar_seed[..]);
        // Construct `SecretKey` (ZeroizeOnDrop) before fallible packing so `sk_seed`, `o`, `s`
        // are always wiped if packing ever returns an error.
        let sk = SecretKey { sk_seed: *vinegar_seed, o, s, _uov: PhantomData };

        // Constant-time validation and packing of prescribed P^(3) bytes (no release assert_eq!)
        let compressed = pack_beullens_pk_checked::<U>(&pk_seed, p3, r_targets)?;

        let mut public_key: Box<[u8; PUBLIC_KEY_BYTES]> =
            vec![0u8; PUBLIC_KEY_BYTES].into_boxed_slice().try_into().unwrap();
        public_key[..PK_SEED_BYTES].copy_from_slice(&pk_seed);
        public_key[PK_SEED_BYTES..].copy_from_slice(p3);
        let mut digest = [0u8; PUBLIC_KEY_DIGEST_BYTES];
        shake256(&[&public_key[..]], &mut digest);

        return Ok(BeullensGenerated {
            sk,
            pk: PublicKey { bytes: public_key, expanded, digest, _uov: PhantomData },
            compressed_pk: compressed,
            attempts: attempt + 1,
        });
    }
    Err(Error)
}

#[cfg(test)]
pub(super) fn check_rank_deficiency_and_retry_exhaustion<U: UovParams>() {
    // 1. Singular leading M x M block in solve_underdetermined_m_by_v (row 1 == row 0).
    let mut bad_lt = [0u8; M * MAX_V];
    for r in 0..M {
        bad_lt[r * U::V + r] = 1;
    }
    bad_lt[U::V + 1] = 0;
    bad_lt[U::V] = 1;
    let rhs = [0x33u8; M];
    let u_rand = [0x55u8; MAX_V];
    assert!(solve_underdetermined_m_by_v::<Native, U>(&bad_lt, &rhs, &u_rand).is_none());

    // 2. Singular V x V matrix in solve_batched_v_by_v (last row is XOR of rows 0 and 1).
    let mut bad_a = [0u8; MAX_V * MAX_V];
    for r in 0..U::V {
        bad_a[r * U::V + r] = 1;
    }
    bad_a[(U::V - 1) * U::V + (U::V - 1)] = 0;
    bad_a[(U::V - 1) * U::V] = 1;
    bad_a[(U::V - 1) * U::V + 1] = 1;
    let bad_rhs = [0x77u8; MAX_V * (O - 2)];
    assert!(solve_batched_v_by_v::<Native, U>(&bad_a, &bad_rhs).is_none());

    // 3. Retry exhaustion returns structured Err(Error) instead of panicking.
    let seed = [0x99u8; SECRET_KEY_BYTES];
    assert!(keygen_beullens_with_limit::<Native, U>(&seed, 0).is_err());
}

#[cfg(test)]
pub(super) fn verify_oil_isotropy<U: UovParams>(sk: &SecretKey<U>, pk: &PublicKey<U>, oil_vec: &[u8; O]) -> bool {
    let mut x = U::zero_preimage();
    let xm = x.as_mut();
    for k in 0..U::V {
        let mut acc = 0u8;
        for (j, &oj) in oil_vec.iter().enumerate() {
            acc ^= Native::mul_u8(sk.o[j * U::V + k], oj);
        }
        xm[k] = acc;
    }
    xm[U::V..U::N].copy_from_slice(oil_vec);
    pk.eval(&x) == [0u8; M]
}
