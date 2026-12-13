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

//! VOLE-ACT: An Anonymous Credit Token (ACT) from VOLE-in-the-Head and UOV.
//!
//! A Client obtains a token holding an initial number of credits that the Issuer knows. Spending
//! credits consumes the token and returns a change token with the updated balance. The Issuer
//! learns how many credits were spent, but not the balance, and can't link spends to each other or
//! to issuance. The Issuer can also refund credits into the change token.
//!
//! Tokens are bound to an issuance context `ctx_iss`, for example to limit the epoch in which they
//! were issued. Contexts are application-defined 16-byte values that the parties agree on out of
//! band. Each spend is also bound to a 32-byte `challenge_digest` (e.g., the hash of a request or
//! spend challenge) so a spend proof cannot be substituted against a different challenge.
//!
//! # Example
//!
//! ```
//! use std::collections::HashSet;
//! use getrandom::{SysRng, rand_core::UnwrapErr};
//! use vole_mole::act;
//!
//! let mut rng = UnwrapErr(SysRng);
//!
//! let ctx_iss: act::Context = *b"epoch 2026-10-06";
//!
//! // Setup: The Issuer generates a key pair and publishes its public key. It remembers the
//! // nullifier of every token that's spent, for as long as it accepts tokens for this key and
//! // issuance context.
//! let sk = act::SecretKey::generate(&mut rng);
//! // Clients expand the published public key.
//! let pk = &act::PublicKey::new(sk.public_key().as_bytes());
//! let mut spent = HashSet::new();
//!
//! // Issue.
//! //
//! // Client: Request a token with 100 credits.
//! let (pending, request) = act::issue_request(100, &ctx_iss, &mut rng).unwrap();
//! // Issuer: Check the initial balance and respond to a valid request.
//! let response = act::issue_response(&sk, &request, 100, &ctx_iss).expect("valid request");
//! // Client: Finalize the token.
//! let token = pending.finalize_issue(pk, &response).unwrap();
//!
//! // Spend.
//! //
//! // Client and Issuer agree on the digest of the challenge that triggered the spend.
//! let challenge_digest = [1; act::CHALLENGE_DIGEST_BYTES];
//! // Client: Request to spend 30 credits.
//! let (pending, request) = token.spend_request(pk, 30, &ctx_iss, &challenge_digest, &mut rng).unwrap();
//! // Issuer: Inspect the unverified nullifier and spend amount before verifying the proof, then
//! // accept a valid spend of the expected price, record the nullifier, and refund 5 credits.
//! let (nf, d) = act::parse_unverified_spend_request(&request).expect("valid request length");
//! assert_eq!(d, 30);
//! assert!(!spent.contains(&nf));
//! let result = act::spend_response(&sk, &request, &ctx_iss, &challenge_digest, 5).expect("valid request");
//! assert_eq!(result.d, 30);
//! assert!(spent.insert(result.nf));
//! // Client: Finalize the spend and keep the change token.
//! let token = pending.finalize_spend(pk, &result.response).unwrap();
//! assert_eq!(token.balance(), Some(75));
//!
//! // A replayed request has the same nullifier, so the Issuer rejects it before verifying.
//! let (nf, _) = act::parse_unverified_spend_request(&request).unwrap();
//! assert!(spent.contains(&nf));
//! ```

mod issue;
pub(crate) mod spend;

pub use issue::{ISSUE_REQUEST_BYTES, issue_request, issue_response};
pub use spend::{SPEND_REQUEST_BYTES, SPEND_RESPONSE_BYTES, parse_unverified_spend_request, spend_response};

use crate::circuit::keccak800::{
    self, InputMap, OUTPUT_DEGREE, OUTPUT_DEGREE_D32, State, input_map, qs_byte, qs_input, qs_keccak, qs_keccak_d32,
};
use crate::circuit::uov::{Combination, qs_eval_combined_public_map};
use crate::circuit::{add_bit_constraints, add_output_constraints};
use crate::suite::{
    DefaultV1, Hardened128f, Hardened128s, OvIp, OvIpPlus2, Suite, UovParams, V2Compact, V2Fast, V2Mole10, V2Ultra,
};
use crate::uov::{self, M, N};
use crate::voleith::block::Block;
use crate::voleith::hash::Shake128;
use crate::voleith::params::QS_CHALLENGE_BYTES;
use crate::voleith::qs::Qs;
use crate::voleith::{self, Dst, PROVE_SEED_BYTES, ProveSeed, Relation, make_dst};
use crate::{read_array, write_slice};
use core::marker::PhantomData;
use rand_core::CryptoRng;
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

/// The default VOLEitH parameter set for v1 proofs.
#[cfg(test)]
type VoleithParams = <DefaultV1 as Suite>::Params;

crate::keypair::define_keypair!("Issuer");

pub const VERSION: u8 = DefaultV1::ACT_VERSION;
pub type Credits = u64;
const CREDIT_BYTES: usize = 8;
const CREDIT_BITS: usize = 64;
pub const NF_BYTES: usize = 24;
pub const CTX_BYTES: usize = 16;
pub const CHALLENGE_DIGEST_BYTES: usize = 32;
const COMMITMENT_BYTES: usize = 32;
const SEED_BYTES: usize = 32;
const R_BYTES: usize = 16;

pub type Nullifier = [u8; NF_BYTES];
pub type Context = [u8; CTX_BYTES];
pub type ChallengeDigest = [u8; CHALLENGE_DIGEST_BYTES];
type Seed = [u8; SEED_BYTES];
type Commitment = [u8; COMMITMENT_BYTES];
/// Length of an issue response.
pub const ISSUE_RESPONSE_BYTES: usize = N;
pub type IssueResponse = [u8; ISSUE_RESPONSE_BYTES];
pub type SpendResponse = [u8; SPEND_RESPONSE_BYTES];
/// Length of a serialized [`Token`].
pub const TOKEN_BYTES: usize = NF_BYTES + CREDIT_BYTES + R_BYTES + CREDIT_BYTES + N;
/// Length of a serialized [`PendingToken`].
pub const PENDING_TOKEN_BYTES: usize = NF_BYTES + R_BYTES + CREDIT_BYTES;
/// Length of a serialized [`PendingSpend`].
pub const PENDING_SPEND_BYTES: usize = NF_BYTES + CREDIT_BYTES + R_BYTES;
type Opening = [u8; R_BYTES];

const fn com_dst<S: Suite>() -> Dst {
    make_dst(b"rata", S::ACT_VERSION, b'c', b'0')
}
const fn issue_proof_dst<S: Suite>() -> Dst {
    make_dst(b"rata", S::ACT_VERSION, b'i', b'0')
}
const fn issue_seed_dst<S: Suite>() -> Dst {
    make_dst(b"rata", S::ACT_VERSION, b's', b'0')
}
const fn spend_combine_dst<S: Suite>() -> Dst {
    make_dst(b"rata", S::ACT_VERSION, b'l', b'0')
}
const fn spend_proof_dst<S: Suite>() -> Dst {
    make_dst(b"rata", S::ACT_VERSION, b'p', b'0')
}
const fn spend_seed_dst<S: Suite>() -> Dst {
    make_dst(b"rata", S::ACT_VERSION, b's', b'1')
}
const fn tag_dst<S: Suite>() -> Dst {
    make_dst(b"rata", S::ACT_VERSION, b't', b'0')
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    ZeroInitialCredit,
    WrongIssuer,
    InsufficientBalance,
    ChangeOverflow,
    InvalidRequest,
    InvalidResponse,
    SigningFailed,
    InvalidEncoding,
    KeyGenFailed,
    InvalidKey,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::ZeroInitialCredit => "VOLE-ACT: initial credit must be positive",
            Error::WrongIssuer => "VOLE-ACT: token wasn't issued by this Issuer for this issuance context",
            Error::InsufficientBalance => "VOLE-ACT: insufficient balance",
            Error::ChangeOverflow => "VOLE-ACT: change exceeds the largest credit value",
            Error::InvalidRequest => "VOLE-ACT: invalid request",
            Error::InvalidResponse => "VOLE-ACT: invalid response",
            Error::SigningFailed => "VOLE-ACT: failed to derive signature",
            Error::InvalidEncoding => "VOLE-ACT: invalid serialized encoding",
            Error::KeyGenFailed => "VOLE-ACT: key generation failed",
            Error::InvalidKey => "VOLE-ACT: invalid key",
        })
    }
}

impl std::error::Error for Error {}

// Commitment and tag.

const COM_OFF_R: usize = 7;
const COM_OFF_CTX: usize = COM_OFF_R + 25;
const COM_OFF_T: usize = COM_OFF_CTX + CTX_BYTES;
const COM_OFF_NF: usize = COM_OFF_T + CREDIT_BYTES;
const TAG_OFF_C: usize = 7 + 25;
const TAG_OFF_X: usize = TAG_OFF_C + COMMITMENT_BYTES;

fn com_state_for<S: Suite>(nf: &Nullifier, ctx_iss: &Context, t: Credits, r: &Opening) -> State {
    let mut s = [0u8; 100];
    s[..7].copy_from_slice(&com_dst::<S>());
    s[COM_OFF_R..][..R_BYTES].copy_from_slice(r);
    s[COM_OFF_CTX..][..CTX_BYTES].copy_from_slice(ctx_iss);
    s[COM_OFF_T..][..CREDIT_BYTES].copy_from_slice(&t.to_le_bytes());
    s[COM_OFF_NF..][..NF_BYTES].copy_from_slice(nf);
    s
}

fn tag_state_for<S: Suite>(c: &Commitment, x: Credits) -> State {
    let mut s = [0u8; 100];
    s[..7].copy_from_slice(&tag_dst::<S>());
    s[TAG_OFF_C..][..COMMITMENT_BYTES].copy_from_slice(c);
    s[TAG_OFF_X..][..CREDIT_BYTES].copy_from_slice(&x.to_le_bytes());
    s
}

/// The commitment to a token's state: a prefix of Keccak-p[800, 12], the permutation of
/// [MiniSHAKE](https://eprint.iacr.org/2026/2363), applied to the encoded state.
fn commit_for<S: Suite>(nf: &Nullifier, ctx_iss: &Context, t: Credits, r: &Opening) -> Commitment {
    keccak800::keccak_p800(com_state_for::<S>(nf, ctx_iss, t, r))[..COMMITMENT_BYTES].try_into().unwrap()
}

/// The UOV target signed for a commitment and refund: a prefix of Keccak-p[800, 12] (the
/// MiniSHAKE permutation) applied to the encoded commitment and refund.
fn tag_for<S: Suite>(c: &Commitment, x: Credits) -> uov::Target {
    keccak800::keccak_p800(tag_state_for::<S>(c, x))[..M].try_into().unwrap()
}

#[cfg(test)]
fn commit(nf: &Nullifier, ctx_iss: &Context, t: Credits, r: &Opening) -> Commitment {
    commit_for::<DefaultV1>(nf, ctx_iss, t, r)
}

// Tokens.

/// Expand a seed into (nf, r, rho).
fn expand_seed(dst: &[u8], seed: &Seed) -> (Nullifier, Opening, ProveSeed) {
    let mut h = Shake128::new();
    h.update(dst).update(seed);
    let (mut nf, mut r, mut rho) = ([0u8; NF_BYTES], [0u8; R_BYTES], [0u8; PROVE_SEED_BYTES]);
    h.squeeze(&mut nf);
    h.squeeze(&mut r);
    h.squeeze(&mut rho);
    (nf, r, rho)
}

/// Default `ov-Ip` VOLE-ACT token.
pub type Token = GenericToken<OvIp>;

/// A VOLE-ACT token parameterized by UOV parameter set `U`. It holds [`credit`](GenericToken::credit)
/// credits and a refund of [`refund`](GenericToken::refund) credits, for a total balance of
/// `credit() + refund()`. (The sum may exceed `Credits::MAX`, in which case
/// [`GenericToken::balance`] returns `None` and the change of a spend must be at most
/// `Credits::MAX`.)
///
/// This type intentionally does not implement `Clone` because each token can only be spent once.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct GenericToken<U: UovParams> {
    nf: Nullifier,
    t: Credits,
    r: Opening,
    x: Credits,
    s: U::Preimage,
}

impl<U: UovParams> core::fmt::Debug for GenericToken<U> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Token").finish_non_exhaustive()
    }
}

/// Client state while awaiting the Issuer's issue response.
///
/// This type intentionally does not implement `Clone` to discourage finalizing the same pending
/// token more than once.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct PendingToken {
    nf: Nullifier,
    r: Opening,
    t_init: Credits,
    c: Commitment,
}

impl core::fmt::Debug for PendingToken {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingToken").finish_non_exhaustive()
    }
}

/// Client state while awaiting the Issuer's spend response.
///
/// This type intentionally does not implement `Clone` to discourage finalizing the same pending
/// spend more than once.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct PendingSpend {
    nf: Nullifier,
    t: Credits,
    r: Opening,
    c: Commitment,
}

impl core::fmt::Debug for PendingSpend {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingSpend").finish_non_exhaustive()
    }
}

/// Default `ov-Ip` result of [`spend_response`] for a valid spend request.
pub type SpendResponseResult = GenericSpendResponseResult<OvIp>;

/// The result of a spend response for a valid spend request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenericSpendResponseResult<U: UovParams> {
    /// The response to send to the Client.
    pub response: U::ActSpendResponse,
    /// The nullifier of the spent token.
    pub nf: Nullifier,
    /// The number of credits spent.
    pub d: Credits,
}

impl<U: UovParams> GenericToken<U> {
    /// The credits held by the token.
    pub fn credit(&self) -> Credits {
        self.t
    }

    /// The refund carried by the token.
    pub fn refund(&self) -> Credits {
        self.x
    }

    /// The total balance available to spend (`credit() + refund()`), or `None` if the sum
    /// overflows [`Credits`].
    ///
    /// When this returns `None`, a spend must spend enough credits that the remaining change fits
    /// in [`Credits`]; otherwise spending returns [`Error::ChangeOverflow`].
    pub fn balance(&self) -> Option<Credits> {
        self.t.checked_add(self.x)
    }

    /// Serialize the token into a fixed-size byte array for persistent client storage.
    ///
    /// The output contains secret token material and must be stored securely. When spending a
    /// persisted token, atomically delete or replace its stored bytes (for example, with the
    /// serialized [`PendingSpend`]) so a crash or retry cannot spend the same token twice.
    pub fn to_bytes(&self) -> U::ActTokenBytes {
        let mut out = U::zero_act_token_bytes();
        let mut dst = out.as_mut();
        write_slice(&mut dst, &self.nf);
        write_slice(&mut dst, &self.t.to_le_bytes());
        write_slice(&mut dst, &self.r);
        write_slice(&mut dst, &self.x.to_le_bytes());
        write_slice(&mut dst, self.s.as_ref());
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a token previously produced by [`GenericToken::to_bytes`].
    ///
    /// This does not verify the token's UOV signature against an Issuer public key; only
    /// deserialize bytes from trusted, authenticated local storage.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != U::ACT_TOKEN_BYTES`.
    pub fn from_bytes(mut bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != U::ACT_TOKEN_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf = read_array(&mut bytes);
        let t = u64::from_le_bytes(read_array(&mut bytes));
        let r = read_array(&mut bytes);
        let x = u64::from_le_bytes(read_array(&mut bytes));
        let s = U::preimage_from_slice(bytes).ok_or(Error::InvalidEncoding)?;
        Ok(Self { nf, t, r, x, s })
    }
}

impl PendingToken {
    /// Serialize the pending token into a fixed-size byte array for persistent client storage.
    ///
    /// The issuance context is not included in the serialized bytes and must be supplied by the
    /// application to [`PendingToken::from_bytes`].
    ///
    /// The output contains secret token material and must be stored securely. Do not deserialize
    /// and finalize the same bytes more than once, as that would produce duplicate copies of a
    /// one-shot [`Token`].
    pub fn to_bytes(&self) -> [u8; PENDING_TOKEN_BYTES] {
        let mut out = [0u8; PENDING_TOKEN_BYTES];
        let mut dst = out.as_mut_slice();
        write_slice(&mut dst, &self.nf);
        write_slice(&mut dst, &self.r);
        write_slice(&mut dst, &self.t_init.to_le_bytes());
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a pending token previously produced by [`PendingToken::to_bytes`] for the
    /// application-supplied issuance context `ctx_iss`, recomputing the commitment from the
    /// opening so inconsistent state is unrepresentable.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != PENDING_TOKEN_BYTES`, or
    /// [`Error::ZeroInitialCredit`] if the encoded initial credit is 0.
    pub fn from_bytes(bytes: &[u8], ctx_iss: &Context) -> Result<Self, Error> {
        suite::pending_token_from_bytes::<DefaultV1>(bytes, ctx_iss)
    }
}

impl PendingSpend {
    /// Serialize the pending spend into a fixed-size byte array for persistent client storage (for
    /// example, crash recovery while awaiting a spend response).
    ///
    /// The issuance context is not included in the serialized bytes and must be supplied by the
    /// application to [`PendingSpend::from_bytes`].
    ///
    /// The output contains secret token material and must be stored securely. Do not deserialize
    /// and finalize the same bytes more than once, as that would produce duplicate copies of a
    /// one-shot [`Token`].
    pub fn to_bytes(&self) -> [u8; PENDING_SPEND_BYTES] {
        let mut out = [0u8; PENDING_SPEND_BYTES];
        let mut dst = out.as_mut_slice();
        write_slice(&mut dst, &self.nf);
        write_slice(&mut dst, &self.t.to_le_bytes());
        write_slice(&mut dst, &self.r);
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a pending spend previously produced by [`PendingSpend::to_bytes`] for the
    /// application-supplied issuance context `ctx_iss`, recomputing the commitment from the
    /// opening so inconsistent state is unrepresentable.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != PENDING_SPEND_BYTES`.
    pub fn from_bytes(bytes: &[u8], ctx_iss: &Context) -> Result<Self, Error> {
        suite::pending_spend_from_bytes::<DefaultV1>(bytes, ctx_iss)
    }
}

/// Suite-parameterized VOLE-ACT operations (additive across all [`Suite`] implementations).
pub mod suite {
    use super::*;

    pub const fn issue_request_bytes<S: Suite>() -> usize {
        issue::issue_request_bytes::<S>()
    }

    pub const fn issue_response_bytes<S: Suite>() -> usize {
        S::Uov::N
    }

    pub const fn spend_request_bytes<S: Suite>() -> usize {
        spend::spend_request_bytes::<S>()
    }

    pub const fn spend_response_bytes<S: Suite>() -> usize {
        S::Uov::ACT_SPEND_RESPONSE_BYTES
    }

    pub const fn token_bytes<S: Suite>() -> usize {
        S::Uov::ACT_TOKEN_BYTES
    }

    pub fn issue_request<S: Suite>(
        t_init: Credits,
        ctx_iss: &Context,
        rng: &mut (impl CryptoRng + ?Sized),
    ) -> Result<(PendingToken, Vec<u8>), Error> {
        issue::issue_request_for::<S>(t_init, ctx_iss, rng)
    }

    pub fn issue_response<S: Suite>(
        sk: &GenericSecretKey<S::Uov>,
        request: &[u8],
        t_init: Credits,
        ctx_iss: &Context,
    ) -> Result<<S::Uov as UovParams>::Preimage, Error> {
        issue::issue_response_for::<S>(sk, request, t_init, ctx_iss)
    }

    pub fn finalize_issue<S: Suite>(
        pending: &PendingToken,
        pk: &GenericPublicKey<S::Uov>,
        response: &[u8],
    ) -> Result<GenericToken<S::Uov>, Error> {
        issue::finalize_issue_for::<S>(pending, pk, response)
    }

    pub fn spend_request<S: Suite>(
        token: &GenericToken<S::Uov>,
        pk: &GenericPublicKey<S::Uov>,
        d: Credits,
        ctx_iss: &Context,
        challenge_digest: &ChallengeDigest,
        rng: &mut (impl CryptoRng + ?Sized),
    ) -> Result<(PendingSpend, Vec<u8>), Error> {
        spend::spend_request_for::<S>(token, pk, d, ctx_iss, challenge_digest, rng)
    }

    pub fn parse_unverified_spend_request<S: Suite>(request: &[u8]) -> Result<(Nullifier, Credits), Error> {
        spend::parse_unverified_spend_request_for::<S>(request)
    }

    pub fn spend_response<S: Suite>(
        sk: &GenericSecretKey<S::Uov>,
        request: &[u8],
        ctx_iss: &Context,
        challenge_digest: &ChallengeDigest,
        refund: Credits,
    ) -> Result<GenericSpendResponseResult<S::Uov>, Error> {
        spend::spend_response_for::<S>(sk, request, ctx_iss, challenge_digest, refund)
    }

    pub fn finalize_spend<S: Suite>(
        pending: &PendingSpend,
        pk: &GenericPublicKey<S::Uov>,
        response: &[u8],
    ) -> Result<GenericToken<S::Uov>, Error> {
        spend::finalize_spend_for::<S>(pending, pk, response)
    }

    pub fn pending_token_from_bytes<S: Suite>(mut bytes: &[u8], ctx_iss: &Context) -> Result<PendingToken, Error> {
        if bytes.len() != PENDING_TOKEN_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf = read_array(&mut bytes);
        let r = read_array(&mut bytes);
        let t_init = u64::from_le_bytes(read_array(&mut bytes));
        debug_assert!(bytes.is_empty());
        if t_init == 0 {
            return Err(Error::ZeroInitialCredit);
        }
        let c = commit_for::<S>(&nf, ctx_iss, t_init, &r);
        Ok(PendingToken { nf, r, t_init, c })
    }

    pub fn pending_spend_from_bytes<S: Suite>(mut bytes: &[u8], ctx_iss: &Context) -> Result<PendingSpend, Error> {
        if bytes.len() != PENDING_SPEND_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf = read_array(&mut bytes);
        let t = u64::from_le_bytes(read_array(&mut bytes));
        let r = read_array(&mut bytes);
        debug_assert!(bytes.is_empty());
        let c = commit_for::<S>(&nf, ctx_iss, t, &r);
        Ok(PendingSpend { nf, t, r, c })
    }
}

/// Hardened 128f VOLE-ACT suite (`VERSION = 100`, 8-bit CLA adders, Rivain Configuration 2 CipherPoW).
pub mod hardened {
    use super::*;

    pub const VERSION: u8 = Hardened128f::ACT_VERSION;
    pub const ISSUE_REQUEST_BYTES: usize = suite::issue_request_bytes::<Hardened128f>();
    pub const SPEND_REQUEST_BYTES: usize = suite::spend_request_bytes::<Hardened128f>();

    pub fn issue_request(
        t_init: Credits,
        ctx_iss: &Context,
        rng: &mut (impl CryptoRng + ?Sized),
    ) -> Result<(PendingToken, Vec<u8>), Error> {
        suite::issue_request::<Hardened128f>(t_init, ctx_iss, rng)
    }

    pub fn issue_response(
        sk: &SecretKey,
        request: &[u8],
        t_init: Credits,
        ctx_iss: &Context,
    ) -> Result<IssueResponse, Error> {
        suite::issue_response::<Hardened128f>(sk, request, t_init, ctx_iss)
    }

    pub fn finalize_issue(pending: &PendingToken, pk: &PublicKey, response: &[u8]) -> Result<Token, Error> {
        suite::finalize_issue::<Hardened128f>(pending, pk, response)
    }

    pub fn spend_request(
        token: &Token,
        pk: &PublicKey,
        d: Credits,
        ctx_iss: &Context,
        challenge_digest: &ChallengeDigest,
        rng: &mut (impl CryptoRng + ?Sized),
    ) -> Result<(PendingSpend, Vec<u8>), Error> {
        suite::spend_request::<Hardened128f>(token, pk, d, ctx_iss, challenge_digest, rng)
    }

    pub fn parse_unverified_spend_request(request: &[u8]) -> Result<(Nullifier, Credits), Error> {
        suite::parse_unverified_spend_request::<Hardened128f>(request)
    }

    pub fn spend_response(
        sk: &SecretKey,
        request: &[u8],
        ctx_iss: &Context,
        challenge_digest: &ChallengeDigest,
        refund: Credits,
    ) -> Result<SpendResponseResult, Error> {
        suite::spend_response::<Hardened128f>(sk, request, ctx_iss, challenge_digest, refund)
    }

    pub fn finalize_spend(pending: &PendingSpend, pk: &PublicKey, response: &[u8]) -> Result<Token, Error> {
        suite::finalize_spend::<Hardened128f>(pending, pk, response)
    }

    pub fn pending_token_from_bytes(bytes: &[u8], ctx_iss: &Context) -> Result<PendingToken, Error> {
        suite::pending_token_from_bytes::<Hardened128f>(bytes, ctx_iss)
    }

    pub fn pending_spend_from_bytes(bytes: &[u8], ctx_iss: &Context) -> Result<PendingSpend, Error> {
        suite::pending_spend_from_bytes::<Hardened128f>(bytes, ctx_iss)
    }
}

macro_rules! define_act_ov_ip_plus_2_suite {
    ($(#[$meta:meta])* $mod_name:ident, $suite:ty) => {
        $(#[$meta])*
        pub mod $mod_name {
            use super::*;

            pub type SecretKey = GenericSecretKey<OvIpPlus2>;
            pub type PublicKey = GenericPublicKey<OvIpPlus2>;
            pub type BeullensKeyPair = GenericBeullensKeyPair<OvIpPlus2>;
            pub type Token = GenericToken<OvIpPlus2>;
            pub type IssueResponse = <OvIpPlus2 as UovParams>::Preimage;
            pub type SpendResponse = <OvIpPlus2 as UovParams>::ActSpendResponse;
            pub type SpendResponseResult = GenericSpendResponseResult<OvIpPlus2>;

            pub const VERSION: u8 = <$suite as Suite>::ACT_VERSION;
            pub const ISSUE_REQUEST_BYTES: usize = suite::issue_request_bytes::<$suite>();
            pub const ISSUE_RESPONSE_BYTES: usize = suite::issue_response_bytes::<$suite>();
            pub const SPEND_REQUEST_BYTES: usize = suite::spend_request_bytes::<$suite>();
            pub const SPEND_RESPONSE_BYTES: usize = suite::spend_response_bytes::<$suite>();
            pub const TOKEN_BYTES: usize = suite::token_bytes::<$suite>();
            pub const BEULLENS_PUBLIC_KEY_BYTES: usize = OvIpPlus2::BEULLENS_PUBLIC_KEY_BYTES;
            pub const BEULLENS_SECRET_KEY_BYTES: usize = OvIpPlus2::BEULLENS_SECRET_KEY_BYTES;

            pub fn issue_request(
                t_init: Credits,
                ctx_iss: &Context,
                rng: &mut (impl CryptoRng + ?Sized),
            ) -> Result<(PendingToken, Vec<u8>), Error> {
                suite::issue_request::<$suite>(t_init, ctx_iss, rng)
            }

            pub fn issue_response(
                sk: &SecretKey,
                request: &[u8],
                t_init: Credits,
                ctx_iss: &Context,
            ) -> Result<IssueResponse, Error> {
                suite::issue_response::<$suite>(sk, request, t_init, ctx_iss)
            }

            pub fn finalize_issue(pending: &PendingToken, pk: &PublicKey, response: &[u8]) -> Result<Token, Error> {
                suite::finalize_issue::<$suite>(pending, pk, response)
            }

            pub fn spend_request(
                token: &Token,
                pk: &PublicKey,
                d: Credits,
                ctx_iss: &Context,
                challenge_digest: &ChallengeDigest,
                rng: &mut (impl CryptoRng + ?Sized),
            ) -> Result<(PendingSpend, Vec<u8>), Error> {
                suite::spend_request::<$suite>(token, pk, d, ctx_iss, challenge_digest, rng)
            }

            pub fn parse_unverified_spend_request(request: &[u8]) -> Result<(Nullifier, Credits), Error> {
                suite::parse_unverified_spend_request::<$suite>(request)
            }

            pub fn spend_response(
                sk: &SecretKey,
                request: &[u8],
                ctx_iss: &Context,
                challenge_digest: &ChallengeDigest,
                refund: Credits,
            ) -> Result<SpendResponseResult, Error> {
                suite::spend_response::<$suite>(sk, request, ctx_iss, challenge_digest, refund)
            }

            pub fn finalize_spend(pending: &PendingSpend, pk: &PublicKey, response: &[u8]) -> Result<Token, Error> {
                suite::finalize_spend::<$suite>(pending, pk, response)
            }

            pub fn pending_token_from_bytes(bytes: &[u8], ctx_iss: &Context) -> Result<PendingToken, Error> {
                suite::pending_token_from_bytes::<$suite>(bytes, ctx_iss)
            }

            pub fn pending_spend_from_bytes(bytes: &[u8], ctx_iss: &Context) -> Result<PendingSpend, Error> {
                suite::pending_spend_from_bytes::<$suite>(bytes, ctx_iss)
            }
        }
    };
}

define_act_ov_ip_plus_2_suite!(
    /// Hardened 128s VOLE-ACT suite (`VERSION = 102`, `Em128s`, `ov-Ip+2`, 8-bit CLA adders, Rivain Configuration 2 CipherPoW).
    hardened_128s,
    Hardened128s
);
define_act_ov_ip_plus_2_suite!(
    /// Research v2 fast VOLE-ACT suite (`VERSION = 110`, `Em128f`, `ov-Ip+2`, single-state degree-32 Keccak, CipherPoW `w + 6`).
    v2_fast,
    V2Fast
);
define_act_ov_ip_plus_2_suite!(
    /// Research v2 compact VOLE-ACT suite (`VERSION = 112`, `Em128s`, `ov-Ip+2`, single-state degree-32 Keccak, CipherPoW `w + 6`).
    v2_compact,
    V2Compact
);
define_act_ov_ip_plus_2_suite!(
    /// Research v2 Mole10 VOLE-ACT suite (`VERSION = 114`, `Em128Mole10`, `ov-Ip+2`, single-state degree-32 Keccak, CipherPoW `w + 6`).
    v2_mole10,
    V2Mole10
);
define_act_ov_ip_plus_2_suite!(
    /// Research v2 ultra VOLE-ACT suite (`VERSION = 116`, `Em128Mole9`, `ov-Ip+2`, single-state degree-32 Keccak, CipherPoW `w + 6`).
    v2_ultra,
    V2Ultra
);

#[cfg(test)]
mod tests;
