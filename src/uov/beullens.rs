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
//! Prescribes `N_PRESCRIBED = sum_{j=1}^{O-1} min(j * M, V) = M + (O - 2) * V` bytes of `P^(3)`
//! directly from `pk_seed` by solving the biaffine off-diagonal equations for the columns of `O`
//! over `GF(256)` via batched Gaussian elimination. Signing, verification, and VOLEitH circuits run
//! on the exact same expanded public map `pk_t` with zero runtime overhead.

use super::*;
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};

/// Number of `P^(3)` bytes prescribed from `pk_seed`:
/// `sum_{j=2}^{O} min((j - 1) * M, V) = M + (O - 2) * V` (since `M < V < 2 * M` for `ov-Ip`, `ov-Ip+2`, `ov-Ip+4`).
pub const BEULLENS_PRESCRIBED_BYTES: usize = M + (O - 2) * V;

/// Number of `P^(3)` bytes remaining to be stored explicitly in the compressed public key.
pub const BEULLENS_STORED_P3_BYTES: usize = P3_BYTES - BEULLENS_PRESCRIBED_BYTES;

/// Total compressed public-key size under Beullens (ePrint 2026/3081):
/// - `ov-Ip` (`V=74`): `43,364 B` (`-3,227 B`, `>= 6.92%` reduction)
/// - `ov-Ip+2` (`V=76`): `43,278 B` (`-3,313 B`, `>= 7.11%` reduction)
/// - `ov-Ip+4` (`V=78`): `43,192 B` (`-3,399 B`, `>= 7.29%` reduction)
pub const BEULLENS_PUBLIC_KEY_BYTES: usize = PK_SEED_BYTES + BEULLENS_STORED_P3_BYTES;

/// Compact secret-key size storing `(sk_seed, O)` so signing requires no re-solving.
pub const BEULLENS_SECRET_KEY_BYTES: usize = SECRET_KEY_BYTES + V * O;

const ROW1_PRESCRIBED: usize = V - M;
const MAX_KEYGEN_ATTEMPTS: u32 = 256;

const _: () = {
    assert!(M < V && V < 2 * M, "Beullens t = ceil(V / M) == 2 invariant");
    assert!(BEULLENS_PRESCRIBED_BYTES == M + (O - 2) * (M + ROW1_PRESCRIBED));
    assert!(BEULLENS_PUBLIC_KEY_BYTES + BEULLENS_PRESCRIBED_BYTES == PUBLIC_KEY_BYTES);
    #[cfg(all(not(feature = "ov-ip-plus-2"), not(feature = "ov-ip-plus-4")))]
    assert!(BEULLENS_PUBLIC_KEY_BYTES == 43_364 && BEULLENS_SECRET_KEY_BYTES == 3_362);
    #[cfg(feature = "ov-ip-plus-2")]
    assert!(BEULLENS_PUBLIC_KEY_BYTES == 43_278 && BEULLENS_SECRET_KEY_BYTES == 3_452);
    #[cfg(feature = "ov-ip-plus-4")]
    assert!(BEULLENS_PUBLIC_KEY_BYTES == 43_192 && BEULLENS_SECRET_KEY_BYTES == 3_542);
};

/// Return the number of prescribed equation coordinates in cell `P^(3)[a, b]` (`a <= b`).
#[inline(always)]
const fn prescribed_in_cell(a: usize, b: usize) -> usize {
    if a == 0 && b >= 1 {
        M
    } else if a == 1 && b >= 2 {
        ROW1_PRESCRIBED
    } else {
        0
    }
}

/// Build `L_i^T` (`M x V`, row-major: `out[k * V + w]`) from `P^(1)`, `P^(2)`, and secret oil
/// column `o_i` in branchless constant time using the SIMD `Backend` primitives.
///
/// `(L_i^T)[k, w] = P^(2)_k[w, i] + sum_{u != w} P^(1)_k[min(u, w), max(u, w)] * o_i[u]`.
fn build_l_transpose<B: Backend>(p1: &[u8], p2: &[u8], o_i: &[u8; V], i_col: usize) -> Vec<u8> {
    let mut lt = vec![0u8; M * V];
    for w in 0..V {
        let mut acc = acc45_zero::<B>();
        for u in 0..V {
            if u == w {
                continue;
            }
            let (lo, hi) = if u < w { (u, w) } else { (w, u) };
            let x = unsafe { load45::<B>(p1.as_ptr().add(p1_off(lo, hi))) };
            madd45::<B>(&mut acc, &x, B::sc(o_i[u]));
        }
        let mut col = store_target::<B>(acc);
        let p2_w = &p2[p2_off(w, i_col)..p2_off(w, i_col) + M];
        for k in 0..M {
            col[k] ^= p2_w[k];
            lt[k * V + w] = col[k];
        }
    }
    lt
}

/// Compute `c_{i, j} = sum_{u=0}^{V-1} o_i[u] * P^(2)[u, j]` in `GF(256)^M` in constant time.
fn compute_const_term<B: Backend>(p2: &[u8], o_i: &[u8; V], j_col: usize) -> [u8; M] {
    let mut acc = acc45_zero::<B>();
    for u in 0..V {
        let x = unsafe { load45::<B>(p2.as_ptr().add(p2_off(u, j_col))) };
        madd45::<B>(&mut acc, &x, B::sc(o_i[u]));
    }
    store_target::<B>(acc)
}

/// Solve an underdetermined `M x V` linear system `L x = rhs` over `GF(256)` in constant time,
/// fixing the `V - M` free coordinates to `u_rand[M..V]` and solving the leading `M x M` block
/// with `preimage::solve` (branchless SIMD Gaussian elimination).
///
/// Conditional on invertibility of the leading `M x M` block (probability `~1 - 1/256`), `x` is
/// uniformly distributed over `{x : L x = rhs}` whenever `u_rand[M..V]` is uniform. Returns `None`
/// if the leading `M x M` block is singular (triggering rejection sampling with a fresh seed).
fn solve_underdetermined_m_by_v<B: Backend>(lt: &[u8], rhs: &[u8; M], u_rand: &[u8; V]) -> Option<[u8; V]> {
    let mut adj = *rhs;
    for k in 0..M {
        let row = &lt[k * V..(k + 1) * V];
        let mut dot = 0u8;
        for w in M..V {
            dot ^= B::mul_u8(row[w], u_rand[w]);
        }
        adj[k] ^= dot;
    }

    // Column-major leading M x M block for upstream constant-time preimage::solve.
    let mut l_head = [0u8; O * M];
    for c in 0..M {
        for r in 0..M {
            l_head[c * M + r] = lt[r * V + c];
        }
    }

    let x_head = preimage::solve::<B>(&l_head, &adj)?;
    let mut sol = *u_rand;
    sol[..M].copy_from_slice(&x_head);
    Some(sol)
}

/// Solve a batched square `V x V` linear system `A X = RHS` over `GF(256)` for `num_rhs = O - 2`
/// columns simultaneously in branchless constant time (mirroring `preimage::solve`).
///
/// `a` is `V x V` row-major, `rhs` is `V x num_rhs` row-major (`num_rhs <= 48`, `V <= 80`).
/// Because `A` is constructed from secret oil columns `o_0, o_1`, all pivot selection, scaling,
/// and row elimination execute unconditionally with zero secret-dependent branches; only the
/// final non-singularity bit is branched on for rejection sampling (rejected seeds are discarded).
fn solve_batched_v_by_v<B: Backend>(a: &[u8], rhs: &[u8], num_rhs: usize) -> Option<Vec<u8>> {
    // Disjoint 16-byte SIMD chunk layout:
    //   chunks 0..5 (bytes 0..80): V x V matrix A (V <= 78 <= 80)
    //   chunks 5..8 (bytes 80..128): V x num_rhs RHS block (num_rhs = 43 <= 48)
    const A_CHUNKS: usize = 5;
    const RHS_OFF: usize = A_CHUNKS * 16;
    const TOTAL_CHUNKS: usize = 8;
    const W: usize = TOTAL_CHUNKS * 16;
    const _: () = assert!(V <= RHS_OFF && (O - 2) <= W - RHS_OFF);
    debug_assert!(num_rhs <= W - RHS_OFF);

    let mut rows = [[0u8; W]; V];
    for r in 0..V {
        rows[r][..V].copy_from_slice(&a[r * V..(r + 1) * V]);
        rows[r][RHS_OFF..RHS_OFF + num_rhs].copy_from_slice(&rhs[r * num_rhs..(r + 1) * num_rhs]);
    }

    let mut ok = Choice::from(1);
    for i in 0..V {
        let t0 = i / 16;
        let mut ai = [B::zero(); TOTAL_CHUNKS];
        for t in t0..TOTAL_CHUNKS {
            ai[t] = unsafe { B::load(rows[i].as_ptr().add(16 * t)) };
        }
        let mut pivot = rows[i][i];
        for j in i + 1..V {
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
        for j in i + 1..V {
            let f = B::sc(rows[j][i]);
            for t in t0..TOTAL_CHUNKS {
                let p = unsafe { rows[j].as_mut_ptr().add(16 * t) };
                unsafe { B::store(p, B::xor(B::load(p), B::mul(ai[t], f))) };
            }
        }
    }

    // Branchless SIMD back-substitution on the disjoint RHS chunks 5..8.
    for i in (1..V).rev() {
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

    let mut out = vec![0u8; num_rhs * V];
    for col in 0..num_rhs {
        for r in 0..V {
            out[col * V + r] = rows[r][RHS_OFF + col];
        }
    }
    Some(out)
}

/// Check that every prescribed `P^(3)` coordinate matches `r_targets` in constant time.
fn check_prescribed_p3(p3: &[u8], r_targets: &[u8]) -> bool {
    let mut eq = Choice::from(1);
    let mut r_pos = 0usize;
    eq &= p3[p3_off(0, 1)..p3_off(0, 1) + M].ct_eq(&r_targets[r_pos..r_pos + M]);
    r_pos += M;
    for j in 2..O {
        eq &= p3[p3_off(0, j)..p3_off(0, j) + M].ct_eq(&r_targets[r_pos..r_pos + M]);
        r_pos += M;
        eq &= p3[p3_off(1, j)..p3_off(1, j) + ROW1_PRESCRIBED].ct_eq(&r_targets[r_pos..r_pos + ROW1_PRESCRIBED]);
        r_pos += ROW1_PRESCRIBED;
    }
    debug_assert_eq!(r_pos, BEULLENS_PRESCRIBED_BYTES);
    bool::from(eq)
}

/// Pack non-prescribed `P^(3)` bytes after validating that all prescribed bytes match `r_targets`.
fn pack_beullens_pk_checked(
    pk_seed: &[u8; PK_SEED_BYTES],
    p3: &[u8],
    r_targets: &[u8],
) -> Result<Box<[u8; BEULLENS_PUBLIC_KEY_BYTES]>, Error> {
    if !check_prescribed_p3(p3, r_targets) {
        return Err(Error);
    }
    let mut out = vec![0u8; BEULLENS_PUBLIC_KEY_BYTES];
    out[..PK_SEED_BYTES].copy_from_slice(pk_seed);
    let mut pos = PK_SEED_BYTES;
    for a in 0..O {
        for b in a..O {
            let skip = prescribed_in_cell(a, b);
            let cell = &p3[p3_off(a, b)..p3_off(a, b) + M];
            let rem = &cell[skip..];
            out[pos..pos + rem.len()].copy_from_slice(rem);
            pos += rem.len();
        }
    }
    assert_eq!(pos, BEULLENS_PUBLIC_KEY_BYTES);
    Ok(out.into_boxed_slice().try_into().unwrap())
}

/// Validate that `p3` matches the seed-prescribed Beullens bytes and pack the remaining bytes.
/// Returns `Err(Error)` if called on an ordinary non-Beullens public key or tampered `P^(3)`.
pub(super) fn pack_beullens_pk(
    pk_seed: &[u8; PK_SEED_BYTES],
    p3: &[u8],
) -> Result<Box<[u8; BEULLENS_PUBLIC_KEY_BYTES]>, Error> {
    let mut stream = vec![0u8; P1_BYTES + P2_BYTES + BEULLENS_PRESCRIBED_BYTES];
    expand_p1p2(pk_seed, &mut stream);
    let r_targets = &stream[P1_BYTES + P2_BYTES..];
    pack_beullens_pk_checked(pk_seed, p3, r_targets)
}

/// Reconstruct an expanded `SecretKey` from compact Beullens secret bytes (`sk_seed || O`) and its
/// matching `PublicKey` without re-solving any linear systems, verifying that `O` reproduces `P^(3)`.
pub(super) fn expand_beullens_secret_key<B: Backend>(
    sk_bytes: &[u8; BEULLENS_SECRET_KEY_BYTES],
    pk: &PublicKey,
) -> Result<SecretKey, Error> {
    let sk_seed: [u8; SECRET_KEY_BYTES] = sk_bytes[..SECRET_KEY_BYTES].try_into().unwrap();
    let o: Box<[u8; V * O]> = sk_bytes[SECRET_KEY_BYTES..].to_vec().into_boxed_slice().try_into().unwrap();

    let mut ot = [[0u8; M]; V];
    for j in 0..O {
        for k in 0..V {
            ot[k][j] = o[j * V + k];
        }
    }
    let (ep1, rest) = pk.expanded.split_at(P1_BYTES);
    let (ep2, expected_p3) = rest.split_at(P2_BYTES);

    // Compute F = P1 O + P2 and verify UT(O^T F + F^T O) == P^(3).
    let mut xs = [[B::zero(); 3]; V];
    let mut s = ep2.to_vec().into_boxed_slice();
    for i in 0..V {
        for k in i..V {
            xs[k - i] = unsafe { load45::<B>(ep1.as_ptr().add(p1_off(i, k))) };
        }
        lincomb_kernel::<B>(&xs[..V - i], &ot[i..], &mut s[p2_off(i, 0)..p2_off(i + 1, 0)], |j| M * j);
    }

    let mut t = vec![0u8; M * O * O];
    for b in 0..O {
        for k in 0..V {
            xs[k] = unsafe { load45::<B>(s.as_ptr().add(p2_off(k, b))) };
        }
        lincomb_kernel::<B>(&xs, &ot, &mut t, |a| M * (a * O + b));
    }

    let mut p3_check = vec![0u8; P3_BYTES];
    for a in 0..O {
        for b in a..O {
            let dst = &mut p3_check[p3_off(a, b)..p3_off(a, b) + M];
            dst.copy_from_slice(&t[M * (a * O + b)..][..M]);
            if a != b {
                for (d, &x) in dst.iter_mut().zip(&t[M * (b * O + a)..][..M]) {
                    *d ^= x;
                }
            }
        }
    }
    if !bool::from(p3_check.as_slice().ct_eq(expected_p3)) {
        return Err(Error);
    }

    // Complete S = F + P1^T O = (P1 + P1^T) O + P2.
    for i in 0..V {
        for k in 0..=i {
            xs[k] = unsafe { load45::<B>(ep1.as_ptr().add(p1_off(k, i))) };
        }
        lincomb_kernel::<B>(&xs[..=i], &ot[..=i], &mut s[p2_off(i, 0)..p2_off(i + 1, 0)], |j| M * j);
    }

    Ok(SecretKey { sk_seed, o, s })
}

/// Expand a Beullens-compressed public key (`BEULLENS_PUBLIC_KEY_BYTES`) into a full standard `PublicKey`.
///
/// The expanded public map `P^(1) || P^(2) || P^(3)` has the exact layout of standard UOV, so signing,
/// verification, and VOLEitH circuits operate with zero overhead.
pub(super) fn expand_beullens_pk(compressed: &[u8; BEULLENS_PUBLIC_KEY_BYTES]) -> PublicKey {
    let pk_seed: &[u8; PK_SEED_BYTES] = compressed[..PK_SEED_BYTES].try_into().unwrap();
    // Expand P1 || P2 || R directly from pk_seed using the continuous AES-128-CTR stream
    let mut stream = vec![0u8; P1_BYTES + P2_BYTES + BEULLENS_PRESCRIBED_BYTES];
    expand_p1p2(pk_seed, &mut stream);
    let (p1p2, r_targets) = stream.split_at(P1_BYTES + P2_BYTES);

    let mut expanded = vec![0u8; EXPANDED_PUBLIC_KEY_BYTES].into_boxed_slice();
    expanded[..P1_BYTES + P2_BYTES].copy_from_slice(p1p2);

    // Reassemble full P^(3) from prescribed R targets + stored non-prescribed bytes
    let p3 = &mut expanded[P1_BYTES + P2_BYTES..];
    // R is ordered column-by-column:
    //   j = 1: M bytes for P^(3)[0, 1]
    //   j = 2..O: M bytes for P^(3)[0, j], then ROW1_PRESCRIBED bytes for P^(3)[1, j][0..ROW1_PRESCRIBED]
    let mut r_pos = 0usize;
    p3[p3_off(0, 1)..p3_off(0, 1) + M].copy_from_slice(&r_targets[r_pos..r_pos + M]);
    r_pos += M;
    for j in 2..O {
        p3[p3_off(0, j)..p3_off(0, j) + M].copy_from_slice(&r_targets[r_pos..r_pos + M]);
        r_pos += M;
        p3[p3_off(1, j)..p3_off(1, j) + ROW1_PRESCRIBED].copy_from_slice(&r_targets[r_pos..r_pos + ROW1_PRESCRIBED]);
        r_pos += ROW1_PRESCRIBED;
    }
    assert_eq!(r_pos, BEULLENS_PRESCRIBED_BYTES);

    let mut s_pos = PK_SEED_BYTES;
    for a in 0..O {
        for b in a..O {
            let skip = prescribed_in_cell(a, b);
            let rem_len = M - skip;
            let cell = &mut p3[p3_off(a, b)..p3_off(a, b) + M];
            cell[skip..].copy_from_slice(&compressed[s_pos..s_pos + rem_len]);
            s_pos += rem_len;
        }
    }
    assert_eq!(s_pos, BEULLENS_PUBLIC_KEY_BYTES);

    // Build standard PublicKey (whose `bytes` stores standard 46,591 B form and `beullens_bytes` stores compressed form)
    let mut standard_bytes: Box<[u8; PUBLIC_KEY_BYTES]> =
        vec![0u8; PUBLIC_KEY_BYTES].into_boxed_slice().try_into().unwrap();
    standard_bytes[..PK_SEED_BYTES].copy_from_slice(pk_seed);
    standard_bytes[PK_SEED_BYTES..].copy_from_slice(&expanded[P1_BYTES + P2_BYTES..]);

    let mut digest = [0u8; PUBLIC_KEY_DIGEST_BYTES];
    shake256(&[&standard_bytes[..]], &mut digest);
    PublicKey { bytes: standard_bytes, expanded, digest }
}

/// Generate a UOV key pair using Beullens (ePrint 2026/3081, Algorithm 2).
///
/// Returns `Ok((SecretKey, PublicKey, compressed_pk_bytes, attempts_taken))`, or `Err(Error)` if
/// retry sampling exceeds `MAX_KEYGEN_ATTEMPTS`.
/// Guaranteed: `PublicKey::from_beullens_compressed(&compressed_pk_bytes)` expands to the
/// bit-for-bit identical `PublicKey` (same `expanded`, same `bytes`, same `digest`), and `P(O x) = 0`.
pub(super) fn keygen_beullens<B: Backend>(
    sk_seed: &[u8; SECRET_KEY_BYTES],
) -> Result<(SecretKey, PublicKey, Box<[u8; BEULLENS_PUBLIC_KEY_BYTES]>, u32), Error> {
    keygen_beullens_with_limit::<B>(sk_seed, MAX_KEYGEN_ATTEMPTS)
}

fn keygen_beullens_with_limit<B: Backend>(
    sk_seed: &[u8; SECRET_KEY_BYTES],
    max_attempts: u32,
) -> Result<(SecretKey, PublicKey, Box<[u8; BEULLENS_PUBLIC_KEY_BYTES]>, u32), Error> {
    for attempt in 0..max_attempts {
        // Derive (pk_seed, o_0, u_1) from sk_seed || DST || attempt
        let mut h_out = [0u8; PK_SEED_BYTES + 2 * V];
        shake256(&[sk_seed, b"beullens-2026-3081-uov-keygen", &attempt.to_le_bytes()], &mut h_out);
        let pk_seed: [u8; PK_SEED_BYTES] = h_out[..PK_SEED_BYTES].try_into().unwrap();
        let o0: [u8; V] = h_out[PK_SEED_BYTES..PK_SEED_BYTES + V].try_into().unwrap();
        let u1: [u8; V] = h_out[PK_SEED_BYTES + V..PK_SEED_BYTES + 2 * V].try_into().unwrap();

        // Expand P1 || P2 || R from pk_seed
        let mut stream = vec![0u8; P1_BYTES + P2_BYTES + BEULLENS_PRESCRIBED_BYTES];
        expand_p1p2(&pk_seed, &mut stream);
        let (p1p2, r_targets) = stream.split_at(P1_BYTES + P2_BYTES);
        let (p1, p2) = p1p2.split_at(P1_BYTES);

        // Step 1: Build L_0^T (M x V) and solve for o_1 so P^(3)[0, 1] == r_1
        let l0_t = build_l_transpose::<B>(p1, p2, &o0, 0);
        let c01 = compute_const_term::<B>(p2, &o0, 1);
        let mut rhs1 = [0u8; M];
        for k in 0..M {
            rhs1[k] = r_targets[k] ^ c01[k];
        }
        let Some(o1) = solve_underdetermined_m_by_v::<B>(&l0_t, &rhs1, &u1) else {
            continue;
        };

        // Step 2: Build L_1^T (M x V); form common V x V matrix A = [L_0^T; (L_1^T)[0..ROW1_PRESCRIBED]]
        let l1_t = build_l_transpose::<B>(p1, p2, &o1, 1);
        let mut a_mat = vec![0u8; V * V];
        a_mat[..M * V].copy_from_slice(&l0_t);
        a_mat[M * V..].copy_from_slice(&l1_t[..ROW1_PRESCRIBED * V]);

        // Assemble batched RHS for j = 2..O (O - 2 = 43 columns)
        let num_rhs = O - 2;
        let mut rhs_all = vec![0u8; V * num_rhs];
        let mut r_pos = M;
        for (col_idx, j) in (2..O).enumerate() {
            let c0j = compute_const_term::<B>(p2, &o0, j);
            let c1j = compute_const_term::<B>(p2, &o1, j);
            for k in 0..M {
                rhs_all[k * num_rhs + col_idx] = r_targets[r_pos + k] ^ c0j[k];
            }
            r_pos += M;
            for k in 0..ROW1_PRESCRIBED {
                rhs_all[(M + k) * num_rhs + col_idx] = r_targets[r_pos + k] ^ c1j[k];
            }
            r_pos += ROW1_PRESCRIBED;
        }
        assert_eq!(r_pos, BEULLENS_PRESCRIBED_BYTES);

        let Some(o_rest) = solve_batched_v_by_v::<B>(&a_mat, &rhs_all, num_rhs) else {
            continue;
        };

        // Assemble full oil matrix O (column-major, V * O bytes)
        let mut o_vec = vec![0u8; V * O];
        o_vec[0..V].copy_from_slice(&o0);
        o_vec[V..2 * V].copy_from_slice(&o1);
        o_vec[2 * V..].copy_from_slice(&o_rest);
        let o: Box<[u8; V * O]> = o_vec.into_boxed_slice().try_into().unwrap();

        // Now compute P^(3) and S using the EXACT standard keygen formulas from (P1, P2, O)
        let mut ot = [[0u8; M]; V];
        for j in 0..O {
            for k in 0..V {
                ot[k][j] = o[j * V + k];
            }
        }
        let mut expanded = vec![0u8; EXPANDED_PUBLIC_KEY_BYTES].into_boxed_slice();
        expanded[..P1_BYTES + P2_BYTES].copy_from_slice(p1p2);
        let (ep1p2, p3) = expanded.split_at_mut(P1_BYTES + P2_BYTES);
        let (ep1, ep2) = ep1p2.split_at(P1_BYTES);

        let mut xs = [[B::zero(); 3]; V];
        let mut s = ep2.to_vec().into_boxed_slice();
        for i in 0..V {
            for k in i..V {
                xs[k - i] = unsafe { load45::<B>(ep1.as_ptr().add(p1_off(i, k))) };
            }
            lincomb_kernel::<B>(&xs[..V - i], &ot[i..], &mut s[p2_off(i, 0)..p2_off(i + 1, 0)], |j| M * j);
        }

        let mut t = vec![0u8; M * O * O];
        for b in 0..O {
            for k in 0..V {
                xs[k] = unsafe { load45::<B>(s.as_ptr().add(p2_off(k, b))) };
            }
            lincomb_kernel::<B>(&xs, &ot, &mut t, |a| M * (a * O + b));
        }
        for a in 0..O {
            for b in a..O {
                let dst = &mut p3[p3_off(a, b)..p3_off(a, b) + M];
                dst.copy_from_slice(&t[M * (a * O + b)..][..M]);
                if a != b {
                    for (d, &x) in dst.iter_mut().zip(&t[M * (b * O + a)..][..M]) {
                        *d ^= x;
                    }
                }
            }
        }

        // Verify ALL N = M + (O - 2) * V prescribed bytes of P^(3) match R verbatim!
        let mut chk = 0usize;
        assert_eq!(&p3[p3_off(0, 1)..p3_off(0, 1) + M], &r_targets[chk..chk + M]);
        chk += M;
        for j in 2..O {
            assert_eq!(&p3[p3_off(0, j)..p3_off(0, j) + M], &r_targets[chk..chk + M]);
            chk += M;
            assert_eq!(&p3[p3_off(1, j)..p3_off(1, j) + ROW1_PRESCRIBED], &r_targets[chk..chk + ROW1_PRESCRIBED]);
            chk += ROW1_PRESCRIBED;
        }
        assert_eq!(chk, BEULLENS_PRESCRIBED_BYTES);

        // Compute S = (P1 + P1^T) O + P2
        for i in 0..V {
            for k in 0..=i {
                xs[k] = unsafe { load45::<B>(ep1.as_ptr().add(p1_off(k, i))) };
            }
            lincomb_kernel::<B>(&xs[..=i], &ot[..=i], &mut s[p2_off(i, 0)..p2_off(i + 1, 0)], |j| M * j);
        }

        let compressed = pack_beullens_pk_checked(&pk_seed, p3, r_targets)?;

        let mut public_key: Box<[u8; PUBLIC_KEY_BYTES]> =
            vec![0u8; PUBLIC_KEY_BYTES].into_boxed_slice().try_into().unwrap();
        public_key[..PK_SEED_BYTES].copy_from_slice(&pk_seed);
        public_key[PK_SEED_BYTES..].copy_from_slice(p3);
        let mut digest = [0u8; PUBLIC_KEY_DIGEST_BYTES];
        shake256(&[&public_key[..]], &mut digest);

        return Ok((
            SecretKey { sk_seed: *sk_seed, o, s },
            PublicKey { bytes: public_key, expanded, digest },
            compressed,
            attempt + 1,
        ));
    }
    Err(Error)
}

/// Exercise injected rank-deficiency rejection in both linear solvers and retry-exhaustion error
/// handling in `keygen_beullens_with_limit` without panicking.
#[cfg(any(test, feature = "adversarial-prover"))]
pub fn check_rank_deficiency_and_retry_exhaustion() -> u32 {
    // 1. Singular leading M x M block in solve_underdetermined_m_by_v (row 1 == row 0).
    let mut bad_lt = vec![0u8; M * V];
    for r in 0..M {
        bad_lt[r * V + r] = 1;
    }
    bad_lt[V + 1] = 0;
    bad_lt[V] = 1;
    let rhs = [0x33u8; M];
    let u_rand = [0x55u8; V];
    assert!(solve_underdetermined_m_by_v::<Native>(&bad_lt, &rhs, &u_rand).is_none());

    // 2. Singular V x V matrix in solve_batched_v_by_v (last row is XOR of rows 0 and 1).
    let mut bad_a = vec![0u8; V * V];
    for r in 0..V {
        bad_a[r * V + r] = 1;
    }
    bad_a[(V - 1) * V + (V - 1)] = 0;
    bad_a[(V - 1) * V] = 1;
    bad_a[(V - 1) * V + 1] = 1;
    let bad_rhs = vec![0x77u8; V * (O - 2)];
    assert!(solve_batched_v_by_v::<Native>(&bad_a, &bad_rhs, O - 2).is_none());

    // 3. Retry exhaustion returns structured Err(Error) instead of panicking.
    let seed = [0x99u8; SECRET_KEY_BYTES];
    assert!(keygen_beullens_with_limit::<Native>(&seed, 0).is_err());
    3
}

/// Verify that the oil space `O` stored in `sk` is truly isotropic (`P(O x) == 0`) on random oil vectors.
#[cfg(any(test, feature = "adversarial-prover"))]
pub fn verify_oil_isotropy(sk: &SecretKey, pk: &PublicKey, oil_vec: &[u8; O]) -> bool {
    let mut x = [0u8; N];
    // Vinegar part = O * oil_vec
    for k in 0..V {
        let mut acc = 0u8;
        for j in 0..O {
            acc ^= Native::mul_u8(sk.o[j * V + k], oil_vec[j]);
        }
        x[k] = acc;
    }
    // Oil part = oil_vec
    x[V..].copy_from_slice(oil_vec);
    pk.eval(&x) == [0u8; M]
}
