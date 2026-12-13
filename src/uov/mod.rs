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

//! UOV OV(256,119,45) with compressed public keys (pqov's `uov-Ip-pkc`).
//!
//! A port of the parts of pqov used by `src/uov/uov.cpp`: key generation from a seed, public key
//! expansion, preimage derivation (`ov_derive_preimage`), and constant-time evaluation of the
//! public map (`ov_publicmap_ct`). Outputs are byte-identical to pqov.
//!
//! [`SecretKey::derive_preimage`] signs whatever target it's given, so it's a building block for
//! the protocols in this crate, not a signing API. The protocols wrap these keys in their own key
//! types, so that a key can only be used with one protocol.

#![allow(clippy::needless_range_loop)]

pub(crate) mod backend;
pub(crate) mod beullens;
mod keygen;
pub(crate) mod map;
mod preimage;
mod symmetric;

use backend::*;
#[allow(unused_imports)]
pub use beullens::{
    BEULLENS_PRESCRIBED_BYTES, BEULLENS_PUBLIC_KEY_BYTES, BEULLENS_SECRET_KEY_BYTES, BEULLENS_STORED_P3_BYTES,
};
use keygen::*;
use map::*;
use preimage::*;
use symmetric::*;

#[cfg(all(feature = "ov-ip-plus-2", feature = "ov-ip-plus-4"))]
compile_error!("Enable at most one of `ov-ip-plus-2` and `ov-ip-plus-4`");

/// Number of variables (preimage length): 119 (`ov-Ip`), 121 (`ov-Ip+2`), or 123 (`ov-Ip+4`).
#[cfg(all(not(feature = "ov-ip-plus-2"), not(feature = "ov-ip-plus-4")))]
pub const N: usize = 119;
#[cfg(feature = "ov-ip-plus-2")]
pub const N: usize = 121;
#[cfg(feature = "ov-ip-plus-4")]
pub const N: usize = 123;
/// Number of equations (target length).
pub const M: usize = 45;
/// Number of vinegar variables. The last `M` variables are the oil variables.
pub const V: usize = N - M;

pub const SECRET_KEY_BYTES: usize = 32;
pub const PUBLIC_KEY_BYTES: usize = PK_SEED_BYTES + P3_BYTES;
/// Size of the expanded public map: `M` coefficients for each monomial x_i * x_j with i <= j.
pub const EXPANDED_PUBLIC_KEY_BYTES: usize = M * N * (N + 1) / 2;
pub const PUBLIC_KEY_DIGEST_BYTES: usize = 32;

pub type Target = [u8; M];
pub type Preimage = [u8; N];

pub(crate) const O: usize = M;
pub(crate) const PK_SEED_BYTES: usize = 16;
pub(crate) const P1_BYTES: usize = M * V * (V + 1) / 2;
pub(crate) const P2_BYTES: usize = M * V * O;
pub(crate) const P3_BYTES: usize = M * O * (O + 1) / 2;
const MAX_ATTEMPT_VINEGAR: usize = 256;
const PREIMAGE_DST: &[u8] = b"pqov-derive-preimage";

const _: () = assert!(PUBLIC_KEY_BYTES == 46591);
const _: () = assert!(EXPANDED_PUBLIC_KEY_BYTES == P1_BYTES + P2_BYTES + P3_BYTES);

/// Key generation or preimage derivation failed.
#[derive(Debug)]
pub struct Error;

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("UOV operation failed")
    }
}

impl std::error::Error for Error {}

/// An expanded secret key.
pub struct SecretKey {
    sk_seed: [u8; SECRET_KEY_BYTES],
    /// The secret oil space, column-major: column j (oil variable j) is `o[j * V..(j + 1) * V]`.
    o: Box<[u8; V * O]>,
    /// S = (P1 + P1^T) O + P2, in the layout of P2.
    s: Box<[u8]>,
}

/// Expand the key pair from the compact secret key (pqov's `generate_keypair_pkc`).
pub fn key_pair(bytes: &[u8; SECRET_KEY_BYTES]) -> (SecretKey, PublicKey) {
    keygen::<Native>(bytes)
}

/// Expand the shared `(P1, P2)` public map prefix once from a CRS/epoch `pk_seed` (`274.7 KB`).
pub fn expand_shared_p1p2(pk_seed: &[u8; PK_SEED_BYTES]) -> Box<[u8]> {
    let mut p1p2 = vec![0u8; P1_BYTES + P2_BYTES].into_boxed_slice();
    expand_p1p2(pk_seed, &mut p1p2);
    p1p2
}

/// Compute the SHAKE256 digest of a compressed public key given `(pk_seed, p3)`.
pub fn digest_from_parts(pk_seed: &[u8; PK_SEED_BYTES], p3: &[u8; P3_BYTES]) -> [u8; PUBLIC_KEY_DIGEST_BYTES] {
    let mut digest = [0u8; PUBLIC_KEY_DIGEST_BYTES];
    shake256(&[pk_seed, p3], &mut digest);
    digest
}

/// Generate a UOV key pair sharing a CRS/epoch `pk_seed` (for fast, compact shared-seed `AnchorSet`s).
pub fn key_pair_with_pk_seed(
    sk_seed: &[u8; SECRET_KEY_BYTES],
    pk_seed: &[u8; PK_SEED_BYTES],
    shared_p1p2: Option<&[u8]>,
) -> (SecretKey, PublicKey) {
    keygen_with_pk_seed::<Native>(sk_seed, pk_seed, shared_p1p2)
}

/// Evaluate only the `P1 + P2` part of `P(preimage)` from a shared `P1 || P2` buffer.
pub fn eval_p1p2(p1p2: &[u8], preimage: &Preimage) -> Target {
    map::eval_p1p2::<Native>(p1p2, preimage)
}

/// Evaluate only the `P3` part of `P(preimage)` from a compact `P3` slice.
pub fn eval_p3(p3: &[u8], preimage: &Preimage) -> Target {
    map::eval_p3::<Native>(p3, preimage)
}

/// Generate a UOV key pair using Beullens (ePrint 2026/3081, Algorithm 2), returning
/// `Ok((SecretKey, PublicKey, compressed_pk_bytes, attempts_taken))`.
pub fn key_pair_beullens(
    bytes: &[u8; SECRET_KEY_BYTES],
) -> Result<(SecretKey, PublicKey, Box<[u8; BEULLENS_PUBLIC_KEY_BYTES]>, u32), Error> {
    beullens::keygen_beullens::<Native>(bytes)
}

impl SecretKey {
    /// Derive the preimage of the given target under the key pair's public key `pk`, i.e.,
    /// P(preimage) = target, where P is the public map (pqov's `ov_derive_preimage`).
    ///
    /// WARNING: This can be used to construct a UOV signature for any message. The secret key must
    /// not be reused for applications that require full UOV signatures.
    pub fn derive_preimage(&self, pk: &PublicKey, target: &Target) -> Result<Preimage, Error> {
        derive_preimage::<Native>(self, pk, target)
    }

    /// Encode `(sk_seed, O)` for Beullens compact secret keys (`BEULLENS_SECRET_KEY_BYTES`).
    pub fn to_beullens_secret_bytes(&self) -> Box<[u8; BEULLENS_SECRET_KEY_BYTES]> {
        let mut out = vec![0u8; BEULLENS_SECRET_KEY_BYTES];
        out[..SECRET_KEY_BYTES].copy_from_slice(&self.sk_seed);
        out[SECRET_KEY_BYTES..].copy_from_slice(&self.o[..]);
        out.into_boxed_slice().try_into().unwrap()
    }

    /// Reconstruct an expanded `SecretKey` from compact Beullens secret bytes (`sk_seed || O`) and
    /// its corresponding `PublicKey` without re-solving linear systems. Returns `Err(Error)` if
    /// `O` does not reproduce `pk`'s `P^(3)` block.
    pub fn from_beullens_secret_bytes(bytes: &[u8; BEULLENS_SECRET_KEY_BYTES], pk: &PublicKey) -> Result<Self, Error> {
        beullens::expand_beullens_secret_key::<Native>(bytes, pk)
    }
}

/// An expanded public key.
pub struct PublicKey {
    bytes: Box<[u8; PUBLIC_KEY_BYTES]>,
    expanded: Box<[u8]>,
    digest: [u8; PUBLIC_KEY_DIGEST_BYTES],
}

impl PublicKey {
    /// Expand the compressed public key (pqov's `expand_pk`).
    pub fn new(bytes: &[u8; PUBLIC_KEY_BYTES]) -> Self {
        let mut expanded = vec![0u8; EXPANDED_PUBLIC_KEY_BYTES].into_boxed_slice();
        let seed: &[u8; PK_SEED_BYTES] = bytes[..PK_SEED_BYTES].try_into().unwrap();
        expand_p1p2(seed, &mut expanded[..P1_BYTES + P2_BYTES]);
        expanded[P1_BYTES + P2_BYTES..].copy_from_slice(&bytes[PK_SEED_BYTES..]);
        let mut digest = [0u8; PUBLIC_KEY_DIGEST_BYTES];
        shake256(&[bytes], &mut digest);
        Self { bytes: bytes.to_vec().into_boxed_slice().try_into().unwrap(), expanded, digest }
    }

    /// Expand a Beullens-compressed public key (`ePrint 2026/3081`, `BEULLENS_PUBLIC_KEY_BYTES`).
    pub fn from_beullens_compressed(bytes: &[u8; BEULLENS_PUBLIC_KEY_BYTES]) -> Self {
        beullens::expand_beullens_pk(bytes)
    }

    /// Validate prescribed `P^(3)` bytes and pack this public key into Beullens compressed form.
    /// Returns `Err(Error)` if this public key was not generated with Beullens compression.
    pub fn to_beullens_compressed(&self) -> Result<Box<[u8; BEULLENS_PUBLIC_KEY_BYTES]>, Error> {
        let seed: &[u8; PK_SEED_BYTES] = self.bytes[..PK_SEED_BYTES].try_into().unwrap();
        beullens::pack_beullens_pk(seed, &self.expanded[P1_BYTES + P2_BYTES..])
    }

    /// The compressed public key.
    pub fn bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
        &self.bytes
    }

    /// Evaluate the public map P at `preimage` in constant time (pqov's `ov_publicmap_ct`).
    pub fn eval(&self, preimage: &Preimage) -> Target {
        eval::<Native>(&self.expanded, preimage)
    }

    /// The expanded public map in pqov's layout (see [`for_each_monomial`]).
    pub fn expanded(&self) -> &[u8] {
        &self.expanded
    }

    /// A digest of the compressed public key (SHAKE256), which identifies the key.
    pub fn digest(&self) -> &[u8; PUBLIC_KEY_DIGEST_BYTES] {
        &self.digest
    }

    /// The 16-byte `pk_seed` generating `(P1, P2)`.
    pub fn pk_seed(&self) -> &[u8; PK_SEED_BYTES] {
        self.bytes[..PK_SEED_BYTES].try_into().unwrap()
    }

    /// The expanded `(P1, P2)` prefix (`P1_BYTES + P2_BYTES`).
    pub fn expanded_p1p2(&self) -> &[u8] {
        &self.expanded[..P1_BYTES + P2_BYTES]
    }

    /// The compact `P3` block (`P3_BYTES` = 46,575 B).
    pub fn p3_bytes(&self) -> &[u8; P3_BYTES] {
        self.bytes[PK_SEED_BYTES..].try_into().unwrap()
    }
}

/// Call `f(i, j, coeffs)` for each monomial x_i * x_j (i <= j) of the public map P, where `coeffs`
/// holds the coefficients of the monomial in each of the M components of P.
///
/// Monomials are visited in increasing order of i. The expanded public map is laid out as three
/// blocks, stored one after the other and each row by row: P1 (vinegar x vinegar, upper
/// triangular), P2 (vinegar x oil), and P3 (oil x oil, upper triangular).
pub fn for_each_monomial(pk: &[u8], mut f: impl FnMut(usize, usize, &[u8; M])) {
    assert_eq!(pk.len(), EXPANDED_PUBLIC_KEY_BYTES);
    let coeffs = |off: usize| -> &[u8; M] { pk[off..off + M].try_into().unwrap() };
    let mut p1 = 0;
    let mut p2 = P1_BYTES;
    let mut p3 = P1_BYTES + P2_BYTES;
    for i in 0..V {
        for j in i..V {
            f(i, j, coeffs(p1));
            p1 += M;
        }
        for j in V..N {
            f(i, j, coeffs(p2));
            p2 += M;
        }
    }
    for i in V..N {
        for j in i..N {
            f(i, j, coeffs(p3));
            p3 += M;
        }
    }
}

// Layout helpers.

/// Offset of the coefficients of x_i x_j (i <= j < V) in P1.
pub(crate) const fn p1_off(i: usize, j: usize) -> usize {
    M * (i * (2 * V - i + 1) / 2 + (j - i))
}

/// Offset of the coefficients of x_i x_{V+j} in P2 (relative to the start of P2).
pub(crate) const fn p2_off(i: usize, j: usize) -> usize {
    M * (i * O + j)
}

/// Offset of the coefficients of x_{V+a} x_{V+b} (a <= b) in P3 (relative to the start of P3).
pub(crate) const fn p3_off(a: usize, b: usize) -> usize {
    M * (a * (2 * O - a + 1) / 2 + (b - a))
}

#[cfg(test)]
mod tests;
