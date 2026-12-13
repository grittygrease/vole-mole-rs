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

//! Key generation (pqov's `generate_keypair_pkc`).

use super::*;
use zeroize::Zeroizing;

pub(super) fn keygen<B: Backend>(sk_seed: &[u8; SECRET_KEY_BYTES]) -> (SecretKey, PublicKey) {
    // pk_seed || O <- SHAKE256(sk_seed)
    let mut buf = Zeroizing::new([0u8; PK_SEED_BYTES + V * O]);
    shake256(&[sk_seed], &mut buf[..]);
    let pk_seed: [u8; PK_SEED_BYTES] = buf[..PK_SEED_BYTES].try_into().unwrap();
    let o: Box<[u8; V * O]> = buf[PK_SEED_BYTES..].to_vec().into_boxed_slice().try_into().unwrap();
    keygen_from_parts::<B>(sk_seed, &pk_seed, o)
}

/// Generate a UOV key pair under a CRS/epoch `pk_seed` shared across an AnchorSet.
///
/// Both the secret oil matrix `O` and the vinegar seed stored in `SecretKey.sk_seed` are
/// domain-separated by `(N, V, pk_seed, sk_seed)` so deriving multiple epoch or parameter-set keys
/// from the same `sk_seed` never reuses a vinegar vector on the same target.
pub(super) fn keygen_with_pk_seed<B: Backend>(
    sk_seed: &[u8; SECRET_KEY_BYTES],
    pk_seed: &[u8; PK_SEED_BYTES],
) -> (SecretKey, PublicKey) {
    let param_id = [N as u8, V as u8];
    let mut o: Box<[u8; V * O]> = vec![0u8; V * O].into_boxed_slice().try_into().unwrap();
    shake256(&[b"UOV-SHARED-PKSEED-O", &param_id, pk_seed, sk_seed], &mut o[..]);
    let mut vinegar_seed = Zeroizing::new([0u8; SECRET_KEY_BYTES]);
    shake256(&[b"UOV-VINEGAR-SEED", &param_id, pk_seed, sk_seed], &mut vinegar_seed[..]);
    keygen_from_parts::<B>(&vinegar_seed, pk_seed, o)
}

fn keygen_from_parts<B: Backend>(
    vinegar_seed: &[u8; SECRET_KEY_BYTES],
    pk_seed: &[u8; PK_SEED_BYTES],
    o: Box<[u8; V * O]>,
) -> (SecretKey, PublicKey) {
    // Row-major copy of O: ot[k][j] is the coefficient of oil variable j in vinegar variable k.
    let mut ot = Zeroizing::new([[0u8; M]; V]);
    for j in 0..O {
        for k in 0..V {
            ot[k][j] = o[j * V + k];
        }
    }

    // P1 and P2 are the same AES-CTR stream as in the expanded public key.
    let mut expanded = vec![0u8; EXPANDED_PUBLIC_KEY_BYTES].into_boxed_slice();
    expand_p1p2(pk_seed, &mut expanded[..P1_BYTES + P2_BYTES]);
    let (p1p2, p3) = expanded.split_at_mut(P1_BYTES + P2_BYTES);
    let (p1, p2) = p1p2.split_at(P1_BYTES);

    let mut xs = [[B::zero(); 3]; V];

    // F = P1 O + P2, with P1 upper triangular.
    let mut s = p2.to_vec().into_boxed_slice();
    for i in 0..V {
        for k in i..V {
            xs[k - i] = unsafe { load45::<B>(p1.as_ptr().add(p1_off(i, k))) };
        }
        lincomb_kernel::<B>(&xs[..V - i], &ot[i..], &mut s[p2_off(i, 0)..p2_off(i + 1, 0)], |j| M * j);
    }

    // T = O^T F; P3 = UT(T + T^T)
    let mut t = Zeroizing::new(vec![0u8; M * O * O]);
    for b in 0..O {
        for k in 0..V {
            xs[k] = unsafe { load45::<B>(s.as_ptr().add(p2_off(k, b))) };
        }
        lincomb_kernel::<B>(&xs, &ot[..], &mut t, |a| M * (a * O + b));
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

    // S = F + P1^T O = (P1 + P1^T) O + P2. The diagonal of P1 is added twice and cancels.
    for i in 0..V {
        for k in 0..=i {
            xs[k] = unsafe { load45::<B>(p1.as_ptr().add(p1_off(k, i))) };
        }
        lincomb_kernel::<B>(&xs[..=i], &ot[..=i], &mut s[p2_off(i, 0)..p2_off(i + 1, 0)], |j| M * j);
    }

    let mut public_key: Box<[u8; PUBLIC_KEY_BYTES]> =
        vec![0u8; PUBLIC_KEY_BYTES].into_boxed_slice().try_into().unwrap();
    public_key[..PK_SEED_BYTES].copy_from_slice(pk_seed);
    public_key[PK_SEED_BYTES..].copy_from_slice(p3);
    let mut digest = [0u8; PUBLIC_KEY_DIGEST_BYTES];
    shake256(&[&public_key[..]], &mut digest);

    (SecretKey { sk_seed: *vinegar_seed, o, s }, PublicKey { bytes: public_key, expanded, digest })
}
