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
mod beullens;
mod keygen;
pub(crate) mod map;
mod preimage;
mod symmetric;

use backend::*;
use beullens::*;
use core::marker::PhantomData;
use keygen::*;
use map::*;
use preimage::*;
use symmetric::*;
use zeroize::{Zeroize, ZeroizeOnDrop};

mod sealed {
    pub trait Sealed {}
}

/// Additive UOV parameter set (`ov-Ip` or `ov-Ip+2`), sharing `M = O = 45` and `GF(256)`.
pub trait UovParams: sealed::Sealed + 'static {
    /// Human-readable parameter set name.
    const NAME: &'static str;
    /// Number of variables (preimage length).
    const N: usize;
    /// Number of vinegar variables (`N - M`).
    const V: usize;
    /// Size of P1 (vinegar x vinegar upper-triangular block).
    const P1_BYTES: usize = M * Self::V * (Self::V + 1) / 2;
    /// Size of P2 (vinegar x oil block).
    const P2_BYTES: usize = M * Self::V * O;
    /// Size of the expanded public map (`P1 || P2 || P3`).
    const EXPANDED_PUBLIC_KEY_BYTES: usize = Self::P1_BYTES + Self::P2_BYTES + P3_BYTES;
    /// Size of the secret oil matrix `O` (`V * O` bytes).
    const O_BYTES: usize = Self::V * O;
    /// Prescribed `P3` bytes under Beullens (ePrint 2026/3081, Algorithm 2).
    const BEULLENS_PRESCRIBED_BYTES: usize = M + (O - 2) * Self::V;
    /// Explicitly stored `P3` bytes under Beullens compression.
    const BEULLENS_STORED_P3_BYTES: usize = P3_BYTES - Self::BEULLENS_PRESCRIBED_BYTES;
    /// Compressed Beullens public-key length (`pk_seed || stored_p3`).
    const BEULLENS_PUBLIC_KEY_BYTES: usize = PK_SEED_BYTES + Self::BEULLENS_STORED_P3_BYTES;
    /// Compact Beullens secret-key length (`vinegar_seed || O`).
    const BEULLENS_SECRET_KEY_BYTES: usize = SECRET_KEY_BYTES + Self::O_BYTES;
    /// Number of prescribed coordinates in row 1 (`V - M`).
    const ROW1_PRESCRIBED: usize = Self::V - M;
    /// Serialized VOLE-ACT spend response length (`CREDIT_BYTES + N`).
    const ACT_SPEND_RESPONSE_BYTES: usize = 8 + Self::N;
    /// Serialized VOLE-ACT token length (`24 + 8 + 16 + 8 + N`).
    const ACT_TOKEN_BYTES: usize = 24 + 8 + 16 + 8 + Self::N;
    /// Serialized VOLE-IHAT token length (`16 + 16 + N`).
    const IHAT_TOKEN_BYTES: usize = 16 + 16 + Self::N;

    /// Fixed-size preimage array (`[u8; 119]` for `OvIp`, `[u8; 121]` for `OvIpPlus2`).
    type Preimage: AsRef<[u8]> + AsMut<[u8]> + Copy + Zeroize + PartialEq + Eq + core::fmt::Debug;
    /// Fixed-size Beullens compressed public key (`[u8; 43_364]` or `[u8; 43_278]`).
    type BeullensPublicKeyBytes: AsRef<[u8]> + AsMut<[u8]> + Copy + PartialEq + Eq;
    /// Fixed-size Beullens compact secret key (`[u8; 3_362]` or `[u8; 3_452]`).
    type BeullensSecretKeyBytes: AsRef<[u8]> + AsMut<[u8]> + Copy + Zeroize + PartialEq + Eq;
    /// Fixed-size VOLE-ACT spend response (`[u8; 127]` or `[u8; 129]`).
    type ActSpendResponse: AsRef<[u8]> + AsMut<[u8]> + Copy + PartialEq + Eq + core::fmt::Debug;
    /// Fixed-size serialized VOLE-ACT token (`[u8; 175]` or `[u8; 177]`).
    type ActTokenBytes: AsRef<[u8]> + AsMut<[u8]> + Copy + Zeroize + PartialEq + Eq;
    /// Fixed-size serialized VOLE-IHAT token (`[u8; 151]` or `[u8; 153]`).
    type IhatTokenBytes: AsRef<[u8]> + AsMut<[u8]> + Copy + Zeroize + PartialEq + Eq;

    fn zero_preimage() -> Self::Preimage;
    fn preimage_from_slice(s: &[u8]) -> Option<Self::Preimage>;
    fn beullens_pk_box_from_vec(v: Vec<u8>) -> Box<Self::BeullensPublicKeyBytes>;
    fn beullens_sk_box_from_vec(v: Vec<u8>) -> Box<Self::BeullensSecretKeyBytes>;
    fn zero_act_spend_response() -> Self::ActSpendResponse;
    fn zero_act_token_bytes() -> Self::ActTokenBytes;
    fn zero_ihat_token_bytes() -> Self::IhatTokenBytes;
}

/// Standard `ov-Ip`: `OV(256, 119, 45)` (`V = 74`, `O = M = 45`, `N = 119`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OvIp;

impl sealed::Sealed for OvIp {}
impl UovParams for OvIp {
    const NAME: &'static str = "ov-Ip";
    const N: usize = 119;
    const V: usize = 74;

    type Preimage = [u8; 119];
    type BeullensPublicKeyBytes = [u8; 43_364];
    type BeullensSecretKeyBytes = [u8; 3_362];
    type ActSpendResponse = [u8; 127];
    type ActTokenBytes = [u8; 175];
    type IhatTokenBytes = [u8; 151];

    fn zero_preimage() -> Self::Preimage {
        [0u8; 119]
    }
    fn preimage_from_slice(s: &[u8]) -> Option<Self::Preimage> {
        s.try_into().ok()
    }
    fn beullens_pk_box_from_vec(v: Vec<u8>) -> Box<Self::BeullensPublicKeyBytes> {
        v.into_boxed_slice().try_into().unwrap()
    }
    fn beullens_sk_box_from_vec(v: Vec<u8>) -> Box<Self::BeullensSecretKeyBytes> {
        v.into_boxed_slice().try_into().unwrap()
    }
    fn zero_act_spend_response() -> Self::ActSpendResponse {
        [0u8; 127]
    }
    fn zero_act_token_bytes() -> Self::ActTokenBytes {
        [0u8; 175]
    }
    fn zero_ihat_token_bytes() -> Self::IhatTokenBytes {
        [0u8; 151]
    }
}

/// Hardened `ov-Ip+2`: `OV(256, 121, 45)` (`V = 76`, `O = M = 45`, `N = 121`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OvIpPlus2;

impl sealed::Sealed for OvIpPlus2 {}
impl UovParams for OvIpPlus2 {
    const NAME: &'static str = "ov-Ip+2";
    const N: usize = 121;
    const V: usize = 76;

    type Preimage = [u8; 121];
    type BeullensPublicKeyBytes = [u8; 43_278];
    type BeullensSecretKeyBytes = [u8; 3_452];
    type ActSpendResponse = [u8; 129];
    type ActTokenBytes = [u8; 177];
    type IhatTokenBytes = [u8; 153];

    fn zero_preimage() -> Self::Preimage {
        [0u8; 121]
    }
    fn preimage_from_slice(s: &[u8]) -> Option<Self::Preimage> {
        s.try_into().ok()
    }
    fn beullens_pk_box_from_vec(v: Vec<u8>) -> Box<Self::BeullensPublicKeyBytes> {
        v.into_boxed_slice().try_into().unwrap()
    }
    fn beullens_sk_box_from_vec(v: Vec<u8>) -> Box<Self::BeullensSecretKeyBytes> {
        v.into_boxed_slice().try_into().unwrap()
    }
    fn zero_act_spend_response() -> Self::ActSpendResponse {
        [0u8; 129]
    }
    fn zero_act_token_bytes() -> Self::ActTokenBytes {
        [0u8; 177]
    }
    fn zero_ihat_token_bytes() -> Self::IhatTokenBytes {
        [0u8; 153]
    }
}

/// Upper bound on `U::V` across all supported UOV parameter sets (for fixed-size scratch buffers).
pub(crate) const MAX_V: usize = 76;
/// Upper bound on `U::N` across all supported UOV parameter sets (for fixed-size scratch buffers).
pub(crate) const MAX_N: usize = MAX_V + O;

/// Number of variables for default `ov-Ip` (preimage length).
pub const N: usize = OvIp::N;
/// Number of equations (target length), identical across `ov-Ip` and `ov-Ip+2`.
pub const M: usize = 45;
/// Number of vinegar variables for default `ov-Ip`.
#[cfg(test)]
pub const V: usize = OvIp::V;

pub const SECRET_KEY_BYTES: usize = 32;
pub const PUBLIC_KEY_BYTES: usize = PK_SEED_BYTES + P3_BYTES;
pub const PUBLIC_KEY_DIGEST_BYTES: usize = 32;

pub type Target = [u8; M];
#[cfg(test)]
pub type Preimage = [u8; N];

pub(crate) const O: usize = M;
pub(crate) const PK_SEED_BYTES: usize = 16;
#[cfg(test)]
pub(crate) const P1_BYTES: usize = OvIp::P1_BYTES;
pub(crate) const P3_BYTES: usize = M * O * (O + 1) / 2;
const MAX_ATTEMPT_VINEGAR: usize = 256;
const PREIMAGE_DST: &[u8] = b"pqov-derive-preimage";

const _: () = {
    assert!(PUBLIC_KEY_BYTES == 46_591);
    assert!(OvIp::EXPANDED_PUBLIC_KEY_BYTES == OvIp::P1_BYTES + OvIp::P2_BYTES + P3_BYTES);
    assert!(OvIpPlus2::EXPANDED_PUBLIC_KEY_BYTES == OvIpPlus2::P1_BYTES + OvIpPlus2::P2_BYTES + P3_BYTES);
    assert!(OvIp::BEULLENS_PUBLIC_KEY_BYTES == 43_364 && OvIp::BEULLENS_SECRET_KEY_BYTES == 3_362);
    assert!(OvIpPlus2::BEULLENS_PUBLIC_KEY_BYTES == 43_278 && OvIpPlus2::BEULLENS_SECRET_KEY_BYTES == 3_452);
    assert!(OvIp::V <= MAX_V && OvIpPlus2::V <= MAX_V);
};

/// Key generation or preimage derivation failed.
#[derive(Debug)]
pub struct Error;

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("UOV operation failed")
    }
}

impl std::error::Error for Error {}

/// An expanded secret key for UOV parameter set `U`.
#[derive(ZeroizeOnDrop)]
pub struct SecretKey<U: UovParams = OvIp> {
    sk_seed: [u8; SECRET_KEY_BYTES],
    /// The secret oil space, column-major: column j (oil variable j) is `o[j * U::V..(j + 1) * U::V]`.
    o: Box<[u8]>,
    /// S = (P1 + P1^T) O + P2, in the layout of P2 (`U::P2_BYTES`).
    s: Box<[u8]>,
    #[zeroize(skip)]
    _uov: PhantomData<U>,
}

/// Expand the key pair from the compact secret key (pqov's `generate_keypair_pkc`).
#[cfg(test)]
pub fn key_pair(bytes: &[u8; SECRET_KEY_BYTES]) -> (SecretKey<OvIp>, PublicKey<OvIp>) {
    keygen::<Native, OvIp>(bytes)
}

/// Expand a key pair for UOV parameter set `U`.
pub fn key_pair_for<U: UovParams>(bytes: &[u8; SECRET_KEY_BYTES]) -> (SecretKey<U>, PublicKey<U>) {
    keygen::<Native, U>(bytes)
}

/// Generate a key pair under an externally supplied shared CRS/epoch `pk_seed` (16 bytes).
/// Both the secret oil matrix `O` and the vinegar derivation seed are domain-separated by
/// `pk_seed` and `sk_seed`.
pub fn key_pair_with_pk_seed_for<U: UovParams>(
    bytes: &[u8; SECRET_KEY_BYTES],
    pk_seed: &[u8; PK_SEED_BYTES],
) -> (SecretKey<U>, PublicKey<U>) {
    keygen_with_pk_seed::<Native, U>(bytes, pk_seed)
}

/// Output of Beullens (ePrint 2026/3081, Algorithm 2) key generation.
pub(crate) struct BeullensGenerated<U: UovParams> {
    pub(crate) sk: SecretKey<U>,
    pub(crate) pk: PublicKey<U>,
    pub(crate) compressed_pk: Box<U::BeullensPublicKeyBytes>,
    pub(crate) attempts: u32,
}

/// Generate a Beullens (ePrint 2026/3081, Algorithm 2) compressed key pair for UOV parameter set `U`.
pub(crate) fn key_pair_beullens_for<U: UovParams>(
    bytes: &[u8; SECRET_KEY_BYTES],
) -> Result<BeullensGenerated<U>, Error> {
    keygen_beullens::<Native, U>(bytes)
}

/// Expand shared `(P1 || P2)` once from a 16-byte `pk_seed` for parameter set `U`.
pub fn expand_shared_p1p2_for<U: UovParams>(pk_seed: &[u8; PK_SEED_BYTES]) -> Box<[u8]> {
    let mut p1p2 = vec![0u8; U::P1_BYTES + U::P2_BYTES].into_boxed_slice();
    expand_p1p2(pk_seed, &mut p1p2);
    p1p2
}

/// Compute the standard `PublicKey` digest `SHAKE256(pk_seed || p3)` without expanding `(P1, P2)`.
pub fn digest_from_parts(pk_seed: &[u8; PK_SEED_BYTES], p3: &[u8; P3_BYTES]) -> [u8; PUBLIC_KEY_DIGEST_BYTES] {
    let mut digest = [0u8; PUBLIC_KEY_DIGEST_BYTES];
    shake256(&[pk_seed, p3], &mut digest);
    digest
}

/// Evaluate only the shared `P1 + P2` part of `P(preimage)` in constant time.
pub fn eval_p1p2_for<U: UovParams>(p1p2: &[u8], preimage: &U::Preimage) -> Target {
    map::eval_p1p2::<Native, U>(p1p2, preimage.as_ref())
}

/// Evaluate only the per-anchor `P3` part of `P(preimage)` in constant time.
pub fn eval_p3_for<U: UovParams>(p3: &[u8], preimage: &U::Preimage) -> Target {
    map::eval_p3::<Native, U>(p3, preimage.as_ref())
}

impl<U: UovParams> SecretKey<U> {
    /// Derive the preimage of the given target under the key pair's public key `pk`, i.e.,
    /// P(preimage) = target, where P is the public map (pqov's `ov_derive_preimage`).
    ///
    /// WARNING: This can be used to construct a UOV signature for any message. The secret key must
    /// not be reused for applications that require full UOV signatures.
    pub fn derive_preimage(&self, pk: &PublicKey<U>, target: &Target) -> Result<U::Preimage, Error> {
        derive_preimage::<Native, U>(self, pk, target)
    }

    /// Encode compact Beullens secret bytes (`vinegar_seed || O`).
    pub fn to_beullens_secret_bytes(&self) -> Box<U::BeullensSecretKeyBytes> {
        let mut out = Vec::with_capacity(U::BEULLENS_SECRET_KEY_BYTES);
        out.extend_from_slice(&self.sk_seed);
        out.extend_from_slice(&self.o);
        U::beullens_sk_box_from_vec(out)
    }

    /// Reconstruct an expanded `SecretKey<U>` from compact Beullens secret bytes (`vinegar_seed || O`)
    /// and its matching `PublicKey<U>`, verifying in constant time that `O` reproduces `P3`.
    pub fn from_beullens_secret_bytes(sk_bytes: &U::BeullensSecretKeyBytes, pk: &PublicKey<U>) -> Result<Self, Error> {
        expand_beullens_secret_key::<Native, U>(sk_bytes.as_ref(), pk)
    }
}

/// An expanded public key for UOV parameter set `U`.
pub struct PublicKey<U: UovParams = OvIp> {
    bytes: Box<[u8; PUBLIC_KEY_BYTES]>,
    expanded: Box<[u8]>,
    digest: [u8; PUBLIC_KEY_DIGEST_BYTES],
    _uov: PhantomData<U>,
}

impl<U: UovParams> PublicKey<U> {
    /// Expand the compressed public key (pqov's `expand_pk`).
    pub fn new(bytes: &[u8; PUBLIC_KEY_BYTES]) -> Self {
        let mut expanded = vec![0u8; U::EXPANDED_PUBLIC_KEY_BYTES].into_boxed_slice();
        let seed: &[u8; PK_SEED_BYTES] = bytes[..PK_SEED_BYTES].try_into().unwrap();
        expand_p1p2(seed, &mut expanded[..U::P1_BYTES + U::P2_BYTES]);
        expanded[U::P1_BYTES + U::P2_BYTES..].copy_from_slice(&bytes[PK_SEED_BYTES..]);
        let mut digest = [0u8; PUBLIC_KEY_DIGEST_BYTES];
        shake256(&[bytes], &mut digest);
        Self { bytes: bytes.to_vec().into_boxed_slice().try_into().unwrap(), expanded, digest, _uov: PhantomData }
    }

    /// Expand a Beullens (ePrint 2026/3081) compressed public key into a standard `PublicKey<U>`.
    pub fn from_beullens_compressed(bytes: &U::BeullensPublicKeyBytes) -> Self {
        expand_beullens_pk::<U>(bytes.as_ref())
    }

    /// Validate prescribed `P3` bytes and pack this public key into Beullens compressed format.
    pub fn to_beullens_compressed(&self) -> Result<Box<U::BeullensPublicKeyBytes>, Error> {
        pack_beullens_pk::<U>(self.pk_seed(), self.p3_bytes())
    }

    /// The compressed public key.
    pub fn bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
        &self.bytes
    }

    /// Evaluate the public map P at `preimage` in constant time (pqov's `ov_publicmap_ct`).
    pub fn eval(&self, preimage: &U::Preimage) -> Target {
        eval::<Native, U>(&self.expanded, preimage.as_ref())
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

    /// The compact `P3` portion (`P3_BYTES`) of the compressed public key.
    pub fn p3_bytes(&self) -> &[u8; P3_BYTES] {
        self.bytes[PK_SEED_BYTES..].try_into().unwrap()
    }

    /// The expanded `(P1 || P2)` prefix (`U::P1_BYTES + U::P2_BYTES`).
    pub fn expanded_p1p2(&self) -> &[u8] {
        &self.expanded[..U::P1_BYTES + U::P2_BYTES]
    }
}

/// Call `f(i, j, coeffs)` for each monomial x_i * x_j (i <= j) of the public map P, where `coeffs`
/// holds the coefficients of the monomial in each of the M components of P.
///
/// Monomials are visited in increasing order of i. The expanded public map is laid out as three
/// blocks, stored one after the other and each row by row: P1 (vinegar x vinegar, upper
/// triangular), P2 (vinegar x oil), and P3 (oil x oil, upper triangular).
pub fn for_each_monomial<U: UovParams>(pk: &[u8], mut f: impl FnMut(usize, usize, &[u8; M])) {
    assert_eq!(pk.len(), U::EXPANDED_PUBLIC_KEY_BYTES);
    let coeffs = |off: usize| -> &[u8; M] { pk[off..off + M].try_into().unwrap() };
    let mut p1 = 0;
    let mut p2 = U::P1_BYTES;
    let mut p3 = U::P1_BYTES + U::P2_BYTES;
    for i in 0..U::V {
        for j in i..U::V {
            f(i, j, coeffs(p1));
            p1 += M;
        }
        for j in U::V..U::N {
            f(i, j, coeffs(p2));
            p2 += M;
        }
    }
    for i in U::V..U::N {
        for j in i..U::N {
            f(i, j, coeffs(p3));
            p3 += M;
        }
    }
}

// Layout helpers.

/// Offset of the coefficients of x_i x_j (i <= j < U::V) in P1.
pub(crate) const fn p1_off<U: UovParams>(i: usize, j: usize) -> usize {
    M * (i * (2 * U::V - i + 1) / 2 + (j - i))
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
