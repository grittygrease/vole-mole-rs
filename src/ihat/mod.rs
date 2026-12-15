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

//! VOLE-IHAT: An Issuer-Hiding Anonymous Token (IHAT) from VOLE-in-the-Head and UOV.
//!
//! A Client obtains a token from an Anchor (the issuer), then redeems it with a Moderator (the
//! verifier). Redemption proves that one of the Anchors in an [`AnchorSet`] issued the token,
//! without revealing which one, and without linking the redemption to issuance.
//!
//! Tokens are bound to an issuance context `ctx_iss` at issuance, for example to limit the epoch in
//! which they were issued. The redemption context `ctx_red` is chosen at redemption, for example to
//! identify the Moderator. A token can be redeemed in any number of redemption contexts, and up to
//! `max_shows` times within each redemption context using a `show_index` in `0..max_shows`. Each
//! redemption yields a nullifier, which is the same for every redemption of a token with the same
//! issuance context, redemption context, and show index, and unlinkable across different redemption
//! contexts or show indices.
//!
//! # Privacy Considerations
//!
//! If a malicious Moderator can choose the [`AnchorSet`] or `max_shows` adaptively per Client, it
//! can probe private Client state: shrinking or varying the Anchor Set leaks which Anchor issued
//! the token, and varying `max_shows` leaks how many shows the Client has already used in
//! `ctx_red` (by observing whether the Client refuses to redeem). Higher-level protocols must
//! ensure that Clients and Moderators agree on a consistent [`RedeemConfig`] (`anchors`,
//! `ctx_iss`, `ctx_red`, and `max_shows`) across Clients rather than allowing per-Client probing.
//!
//! # Example
//!
//! ```
//! use std::collections::HashSet;
//! use getrandom::{SysRng, rand_core::UnwrapErr};
//! use vole_mole::ihat;
//!
//! let mut rng = UnwrapErr(SysRng);
//!
//! let ctx_iss: ihat::Context = *b"epoch 2026-10-06";
//! let ctx_red: ihat::Context = *b"moderator a.test";
//! let max_shows: ihat::ShowCount = 2;
//!
//! // Setup: Each Anchor generates a key pair and publishes its verification key.
//! let anchor_sks: Vec<ihat::IssueKey> = (0..3).map(|_| ihat::IssueKey::generate(&mut rng)).collect();
//! // Clients and Moderators expand the published verification keys. Moderators accept tokens from an
//! // Anchor Set, and remember the nullifier of every token they accept.
//! let anchor_vks: Vec<ihat::VerifyKey> =
//!     anchor_sks.iter().map(|sk| ihat::VerifyKey::new(sk.verify_key().as_bytes())).collect();
//! let anchors = ihat::AnchorSet::new(&anchor_vks).unwrap();
//! let config = ihat::RedeemConfig::new(&anchors, ctx_iss, ctx_red, max_shows).unwrap();
//! let mut redeemed = HashSet::new();
//!
//! // Issue.
//! //
//! // Client: Request a token from Anchor 1.
//! let (pending, request) = ihat::issue_request(&ctx_iss, &mut rng);
//! // Anchor: Respond to a valid request.
//! let response = ihat::issue_response(&anchor_sks[1], &request, &ctx_iss).expect("valid request");
//! // Client: Finalize the token.
//! let token = pending.finalize_issue(&anchor_vks[1], &response).unwrap();
//!
//! // Redeem.
//! //
//! // Client and Moderator agree on the digest of the challenge that triggered redemption.
//! let challenge_digest = [1; ihat::CHALLENGE_DIGEST_BYTES];
//! // Client: Request first redemption (show_index = 0) of up to max_shows = 2.
//! let request0 = token.redeem_request(&config, &challenge_digest, 0, &mut rng).unwrap();
//! // Moderator: Accept a valid token and record its nullifier.
//! let nf0 = ihat::finalize_redeem(&config, &request0, &challenge_digest).expect("valid request");
//! assert!(redeemed.insert(nf0));
//!
//! // Client: Request second redemption (show_index = 1) in the same context.
//! let request1 = token.redeem_request(&config, &challenge_digest, 1, &mut rng).unwrap();
//! let nf1 = ihat::finalize_redeem(&config, &request1, &challenge_digest).expect("valid request");
//! assert!(redeemed.insert(nf1));
//!
//! // A replayed request has the same nullifier, so the Moderator rejects it.
//! let nf = ihat::finalize_redeem(&config, &request0, &challenge_digest).expect("valid request");
//! assert!(!redeemed.insert(nf));
//! ```

mod issue;
mod redeem;

pub use issue::{ISSUE_REQUEST_BYTES, issue_request, issue_response};
pub use redeem::{finalize_redeem, redeem_request_bytes};

use std::sync::Arc;

use crate::circuit::keccak800::{
    self, COMMITTED_STATES_BYTES, InputMap, OUTPUT_DEGREE, State, input_map, qs_byte, qs_input, qs_keccak,
};
use crate::circuit::uov::{Combination, qs_eval_combined_p1p2, qs_eval_combined_p3, qs_eval_combined_public_map};
use crate::circuit::{add_bit_constraints, add_output_constraints};
use crate::uov::{self, M, N, Preimage};
use crate::voleith::block::Block;
use crate::voleith::hash::Shake128;
use crate::voleith::params::QS_CHALLENGE_BYTES;
use crate::voleith::qs::Qs;
use crate::voleith::{self, Dst, PROVE_SEED_BYTES, ProveSeed, Relation, make_dst};
use crate::{read_array, write_slice};
use rand_core::CryptoRng;
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};

/// The VOLEitH parameter set of the proofs. Changing it changes the proof sizes and the wire
/// format, and so requires a new [`VERSION`].
type VoleithParams = voleith::Em128f;

crate::keypair::define_keypair!("Anchor");

/// Length of the public seed that expands the `(P1, P2)` portion of an Anchor's verification key.
pub const PK_SEED_BYTES: usize = uov::PK_SEED_BYTES;
/// Length of the per-anchor `P3` block of a compressed Anchor verification key.
pub const P3_BYTES: usize = uov::P3_BYTES;

impl IssueKey {
    /// Generate an Anchor key pair under a shared epoch `pk_seed`.
    ///
    /// Anchors that share `pk_seed` (each with an independent `sk_seed`) can be combined into a
    /// shared-seed [`AnchorSet`] so clients and moderators store and evaluate `(P1, P2)` once.
    pub fn new_with_pk_seed(sk_seed: &[u8; ISSUE_KEY_BYTES], pk_seed: &[u8; PK_SEED_BYTES]) -> Self {
        let (sk, pk) = uov::key_pair_with_pk_seed(sk_seed, pk_seed);
        Self { sk, pk: VerifyKey(pk) }
    }
}

impl VerifyKey {
    /// The 16-byte public seed that generates the `(P1, P2)` block of this key.
    pub fn pk_seed(&self) -> &[u8; PK_SEED_BYTES] {
        self.0.pk_seed()
    }

    /// The per-anchor `P3` block of this compressed verification key.
    pub fn p3_bytes(&self) -> &[u8; P3_BYTES] {
        self.0.p3_bytes()
    }
}

pub const VERSION: u8 = 1;
pub type ShowCount = u16;
pub type ShowIndex = u16;
const SHOW_INDEX_BYTES: usize = 2;
const SHOW_INDEX_BITS: usize = 16;
pub const NF_BYTES: usize = 24;
pub const CTX_BYTES: usize = 16;
pub const CHALLENGE_DIGEST_BYTES: usize = 32;
const SEED_BYTES: usize = 32;
const R_BYTES: usize = 16;
const NF_KEY_BYTES: usize = 16;

pub type Nullifier = [u8; NF_BYTES];
pub type Context = [u8; CTX_BYTES];
pub type ChallengeDigest = [u8; CHALLENGE_DIGEST_BYTES];
type Seed = [u8; SEED_BYTES];
/// Length of an issue response.
pub const ISSUE_RESPONSE_BYTES: usize = N;
pub type IssueResponse = [u8; ISSUE_RESPONSE_BYTES];
/// Length of a serialized [`Token`].
pub const TOKEN_BYTES: usize = NF_KEY_BYTES + R_BYTES + N;
/// Length of a serialized [`PendingToken`].
pub const PENDING_TOKEN_BYTES: usize = NF_KEY_BYTES + R_BYTES;
type Commitment = uov::Target;
type Opening = [u8; R_BYTES];
type NfKey = [u8; NF_KEY_BYTES];

const COM_DST: Dst = make_dst(b"mous", VERSION, b'c', b'0');
const DERIVE_DST: Dst = make_dst(b"mous", VERSION, b'd', b'0');
const ISSUE_PROOF_DST: Dst = make_dst(b"mous", VERSION, b'i', b'0');
const ISSUE_SEED_DST: Dst = make_dst(b"mous", VERSION, b's', b'0');
const REDEEM_COMBINE_DST: Dst = make_dst(b"mous", VERSION, b'l', b'0');
const REDEEM_PROOF_DST: Dst = make_dst(b"mous", VERSION, b'r', b'0');
const REDEEM_SEED_DST: Dst = make_dst(b"mous", VERSION, b's', b'1');

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    InvalidAnchorSet,
    InvalidToken,
    InvalidRequest,
    InvalidResponse,
    SigningFailed,
    InvalidEncoding,
    ZeroMaxShows,
    ShowIndexOutOfRange,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Error::InvalidAnchorSet => "VOLE-IHAT: invalid Anchor Set",
            Error::InvalidToken => "VOLE-IHAT: invalid token",
            Error::InvalidRequest => "VOLE-IHAT: invalid request",
            Error::InvalidResponse => "VOLE-IHAT: invalid response",
            Error::SigningFailed => "VOLE-IHAT: failed to derive signature",
            Error::InvalidEncoding => "VOLE-IHAT: invalid serialized encoding",
            Error::ZeroMaxShows => "VOLE-IHAT: maximum shows must be positive",
            Error::ShowIndexOutOfRange => "VOLE-IHAT: show index must be less than maximum shows",
        })
    }
}

impl std::error::Error for Error {}

// Commitments.

const COM_OFF_R: usize = 7;
const COM_OFF_CTX_ISS: usize = COM_OFF_R + 25;
const COM_OFF_NF_KEY: usize = COM_OFF_CTX_ISS + CTX_BYTES;
const DERIVE_OFF_NF_KEY: usize = 7;
const DERIVE_OFF_CTX_RED: usize = DERIVE_OFF_NF_KEY + 25;
const DERIVE_OFF_SHOW_INDEX: usize = DERIVE_OFF_CTX_RED + CTX_BYTES;

fn put(state: &mut State, off: usize, b: &[u8]) {
    state[off..off + b.len()].copy_from_slice(b);
}

fn com_state(nf_key: &NfKey, ctx_iss: &Context, r: &Opening) -> State {
    let mut s = [0u8; 100];
    put(&mut s, 0, &COM_DST);
    put(&mut s, COM_OFF_R, r);
    put(&mut s, COM_OFF_CTX_ISS, ctx_iss);
    put(&mut s, COM_OFF_NF_KEY, nf_key);
    s
}

fn derive_state(nf_key: &NfKey, ctx_red: &Context, show_index: ShowIndex) -> State {
    let mut s = [0u8; 100];
    put(&mut s, 0, &DERIVE_DST);
    put(&mut s, DERIVE_OFF_NF_KEY, nf_key);
    put(&mut s, DERIVE_OFF_CTX_RED, ctx_red);
    put(&mut s, DERIVE_OFF_SHOW_INDEX, &show_index.to_le_bytes());
    s
}

fn prefix<const K: usize>(s: &State) -> [u8; K] {
    s[..K].try_into().unwrap()
}

fn commit(nf_key: &NfKey, ctx_iss: &Context, r: &Opening) -> Commitment {
    prefix(&keccak800::keccak_p800(com_state(nf_key, ctx_iss, r)))
}

fn derive(nf_key: &NfKey, ctx_red: &Context, show_index: ShowIndex) -> Nullifier {
    prefix(&keccak800::keccak_p800(derive_state(nf_key, ctx_red, show_index)))
}

// Shared constraints.

/// Length of the one-hot selector of the issuing Anchor among `num_anchors`. The bits at and beyond
/// `num_anchors` in the last byte are constrained to be zero.
const fn selector_bytes(num_anchors: usize) -> usize {
    num_anchors.div_ceil(8)
}

fn encode_selector(b: &mut [u8], num_anchors: usize, i: usize) {
    for u in 0..num_anchors {
        let eq = (u as u64).ct_eq(&(i as u64));
        b[u / 8] |= u8::conditional_select(&0, &(1 << (u % 8)), eq);
    }
}

/// Constrain the selector of the issuing Anchor among `num_anchors > 0` to be one-hot. Returns the
/// first `num_anchors` selector bits.
fn add_selector_constraints<Q: Qs>(q: &mut Q, num_anchors: usize, wit_off_b: usize) -> Vec<Q::Bit<1>> {
    let mut b: Vec<Q::Bit<1>> =
        (0..8 * selector_bytes(num_anchors)).map(|u| q.witness_bit(8 * wit_off_b + u)).collect();
    for (u, bu) in b.iter().enumerate() {
        if u < num_anchors {
            q.add_bit_constraint(bu);
        } else {
            let v = q.bit_to_val(bu);
            q.add_constraint::<1>(&v);
        }
    }
    b.truncate(num_anchors);
    let mut pre = b[0];
    for u in 0..num_anchors - 1 {
        let p = q.bit_mul::<1, 1, 2>(&pre, &b[u + 1]);
        let v = q.bit_to_val(&p);
        q.add_constraint::<2>(&v);
        pre = q.bit_add(&pre, &b[u + 1]);
    }
    let w = q.bit_add_one(&pre);
    let v = q.bit_to_val(&w);
    q.add_constraint::<1>(&v);
    b
}

/// l(Q(s)) = l(out[0..M]) for the selected Anchor's public map Q, with l derived from chal2.
#[allow(clippy::too_many_arguments)]
fn add_signature_constraint<Q: Qs>(
    q: &mut Q,
    anchors: &AnchorSet<'_>,
    b: &[Q::Bit<1>],
    wit_off_s: usize,
    out: &[Q::Bit<OUTPUT_DEGREE>],
    chal2: &[u8],
    dst: &[u8],
) {
    let l = Combination::new(chal2, dst);
    let s: [Q::Val<1>; N] = core::array::from_fn(|i| q.witness_byte(wit_off_s + i));
    let mut lq = q.val_const::<3>(Block::ZERO);
    match &anchors.keys {
        AnchorKeys::Full(keys) => {
            for (u, vk) in keys.iter().enumerate() {
                let lp = qs_eval_combined_public_map(q, vk, &s, &l);
                lq = q.val_add(&lq, &q.bit_val_mul::<1, 2, 3>(&b[u], &lp));
            }
        }
        AnchorKeys::Shared { p1p2, p3s, .. } => {
            // Factor the shared seed-derived (P1, P2) block out of the sum over anchors:
            //   sum_u b_u * (L(P_12(s)) + L(P_{3,u}(s))) = (sum_u b_u) * L(P_12(s)) + sum_u b_u * L(P_{3,u}(s)).
            let lp12 = qs_eval_combined_p1p2(q, p1p2, &s, &l);
            let mut sum_b = b[0];
            for bu in &b[1..] {
                sum_b = q.bit_add(&sum_b, bu);
            }
            lq = q.bit_val_mul::<1, 2, 3>(&sum_b, &lp12);
            for (u, p3) in p3s.iter().enumerate() {
                let lp3 = qs_eval_combined_p3(q, p3, &s, &l);
                lq = q.val_add(&lq, &q.bit_val_mul::<1, 2, 3>(&b[u], &lp3));
            }
        }
    }
    let mut lout = q.val_const::<OUTPUT_DEGREE>(Block::ZERO);
    for k in 0..M {
        let byte = qs_byte::<Q, OUTPUT_DEGREE>(q, out, k);
        lout = q.val_add(&lout, &q.val_scale(l.coeff(k), &byte));
    }
    let x = q.val_add(&lout, &q.val_lift::<3, OUTPUT_DEGREE>(&lq));
    q.add_constraint::<OUTPUT_DEGREE>(&x);
}

struct RedeemInstance<'a> {
    anchors: &'a AnchorSet<'a>,
    nf: Nullifier,
    ctx_iss: Context,
    ctx_red: Context,
    challenge_digest: ChallengeDigest,
    max_shows: ShowCount,
}

impl RedeemInstance<'_> {
    fn hash(&self, h: &mut Shake128) {
        h.update(&(self.anchors.len() as u32).to_le_bytes());
        self.anchors.for_each_digest(|digest| {
            h.update(digest);
        });
        h.update(&self.nf)
            .update(&self.ctx_iss)
            .update(&self.ctx_red)
            .update(&self.challenge_digest)
            .update(&self.max_shows.to_le_bytes());
    }
}

// Tokens and Anchor Sets.

fn xof(dst: &[u8], seed: &Seed) -> Shake128 {
    let mut h = Shake128::new();
    h.update(dst).update(seed);
    h
}

fn expand_redeem_seed(dst: &[u8], seed: &Seed) -> ProveSeed {
    let mut rho = [0u8; PROVE_SEED_BYTES];
    xof(dst, seed).squeeze(&mut rho);
    rho
}

#[derive(Clone)]
enum AnchorKeys<'a> {
    Full(Vec<&'a uov::PublicKey>),
    Shared { p1p2: Arc<[u8]>, p3s: Arc<[[u8; P3_BYTES]]>, digests: Arc<[[u8; uov::PUBLIC_KEY_DIGEST_BYTES]]> },
}

/// A non-empty, ordered set of distinct Anchor (issuer) verification keys.
///
/// Order is significant: the keys are hashed in order into the redemption proof transcript, so the
/// Client and Moderator must construct their [`AnchorSet`] with keys in the exact same order.
///
/// The redemption proof—and therefore the redemption request size (see [`redeem_request_bytes`])—depends
/// on the number of Anchors in the set.
#[derive(Clone)]
pub struct AnchorSet<'a> {
    keys: AnchorKeys<'a>,
}

impl<'a> AnchorSet<'a> {
    /// Construct an Anchor Set from an ordered sequence of distinct verification keys.
    ///
    /// Order is preserved and bound into redemption proofs; the Client and Moderator must pass the
    /// keys in the exact same order.
    ///
    /// Returns [`Error::InvalidAnchorSet`] if `keys` is empty, has more than `u32::MAX` keys, or
    /// has a repeated key.
    pub fn new(keys: impl IntoIterator<Item = &'a VerifyKey>) -> Result<Self, Error> {
        let keys: Vec<_> = keys.into_iter().map(VerifyKey::uov).collect();
        if keys.is_empty() || u32::try_from(keys.len()).is_err() {
            return Err(Error::InvalidAnchorSet);
        }
        let mut digests: Vec<_> = keys.iter().map(|vk| vk.digest()).collect();
        digests.sort_unstable();
        if digests.windows(2).any(|d| d[0] == d[1]) {
            return Err(Error::InvalidAnchorSet);
        }
        Ok(AnchorSet { keys: AnchorKeys::Full(keys) })
    }

    /// Construct a shared-seed Anchor Set from one epoch `pk_seed` and an ordered sequence of
    /// distinct per-anchor `P3` blocks.
    ///
    /// Expands `(P1, P2)` once instead of once per anchor and factors `(P1, P2)` out of the
    /// QuickSilver anchor sum, producing proofs byte-for-byte identical to [`AnchorSet::new`].
    pub fn from_shared_seed(
        pk_seed: &[u8; PK_SEED_BYTES],
        p3s: impl IntoIterator<Item = &'a [u8; P3_BYTES]>,
    ) -> Result<AnchorSet<'static>, Error> {
        let p3s: Vec<[u8; P3_BYTES]> = p3s.into_iter().copied().collect();
        if p3s.is_empty() || u32::try_from(p3s.len()).is_err() {
            return Err(Error::InvalidAnchorSet);
        }
        let digests: Vec<[u8; uov::PUBLIC_KEY_DIGEST_BYTES]> =
            p3s.iter().map(|p3| uov::public_key_digest(pk_seed, p3)).collect();
        let mut sorted = digests.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|d| d[0] == d[1]) {
            return Err(Error::InvalidAnchorSet);
        }
        let p1p2: Arc<[u8]> = uov::expand_shared_p1p2(pk_seed).into();
        Ok(AnchorSet { keys: AnchorKeys::Shared { p1p2, p3s: p3s.into(), digests: digests.into() } })
    }

    /// Construct a shared-seed Anchor Set from verification keys that all share the same `pk_seed`.
    ///
    /// Returns [`Error::InvalidAnchorSet`] if `keys` is empty, has duplicate keys, or contains
    /// keys with differing `pk_seed` values.
    pub fn from_shared_seed_keys(keys: impl IntoIterator<Item = &'a VerifyKey>) -> Result<AnchorSet<'static>, Error> {
        let keys: Vec<&VerifyKey> = keys.into_iter().collect();
        let Some(first) = keys.first() else {
            return Err(Error::InvalidAnchorSet);
        };
        let pk_seed = first.pk_seed();
        if keys.iter().any(|vk| vk.pk_seed() != pk_seed) {
            return Err(Error::InvalidAnchorSet);
        }
        Self::from_shared_seed(pk_seed, keys.iter().map(|vk| vk.p3_bytes()))
    }

    pub fn len(&self) -> usize {
        match &self.keys {
            AnchorKeys::Full(keys) => keys.len(),
            AnchorKeys::Shared { p3s, .. } => p3s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn for_each_digest(&self, mut f: impl FnMut(&[u8; uov::PUBLIC_KEY_DIGEST_BYTES])) {
        match &self.keys {
            AnchorKeys::Full(keys) => {
                for vk in keys {
                    f(vk.digest());
                }
            }
            AnchorKeys::Shared { digests, .. } => {
                for digest in digests.iter() {
                    f(digest);
                }
            }
        }
    }

    /// Index of the Anchor whose public map takes s to t, without branching on the index.
    fn find_issuer(&self, t: &Commitment, s: &Preimage) -> Result<usize, Error> {
        let mut i = 0u64;
        let mut found = Choice::from(0);
        match &self.keys {
            AnchorKeys::Full(keys) => {
                for (u, vk) in keys.iter().enumerate() {
                    let eq = t.ct_eq(&vk.eval(s));
                    i.conditional_assign(&(u as u64), eq);
                    found |= eq;
                }
            }
            AnchorKeys::Shared { p1p2, p3s, .. } => {
                let y12 = uov::eval_shared_p1p2(p1p2, s);
                for (u, p3) in p3s.iter().enumerate() {
                    let y3 = uov::eval_p3_block(p3, s);
                    let y: Commitment = core::array::from_fn(|k| y12[k] ^ y3[k]);
                    let eq = t.ct_eq(&y);
                    i.conditional_assign(&(u as u64), eq);
                    found |= eq;
                }
            }
        }
        if bool::from(found) { Ok(i as usize) } else { Err(Error::InvalidToken) }
    }
}

/// Parameters agreed upon out of band by the Client and Moderator for token redemption.
///
/// # Privacy Considerations
///
/// Allowing an untrusted Moderator to vary `anchors` or `max_shows` per Client creates a privacy
/// probing vector: shrinking or varying `anchors` can narrow down which Anchor issued the token,
/// and varying `max_shows` can reveal how many shows a Client has already used in `ctx_red` based
/// on whether the Client refuses to redeem. Higher-level protocols should ensure that `anchors`
/// and `max_shows` are fixed or authenticated across Clients rather than chosen adaptively per
/// request.
#[derive(Clone, Copy)]
pub struct RedeemConfig<'a> {
    anchors: &'a AnchorSet<'a>,
    ctx_iss: Context,
    ctx_red: Context,
    max_shows: ShowCount,
}

impl<'a> RedeemConfig<'a> {
    /// Construct a redemption configuration for `anchors`, `ctx_iss`, `ctx_red`, and per-context
    /// show limit `max_shows`.
    ///
    /// Returns [`Error::ZeroMaxShows`] if `max_shows` is 0.
    pub fn new(
        anchors: &'a AnchorSet<'a>,
        ctx_iss: Context,
        ctx_red: Context,
        max_shows: ShowCount,
    ) -> Result<Self, Error> {
        if max_shows == 0 {
            return Err(Error::ZeroMaxShows);
        }
        Ok(Self { anchors, ctx_iss, ctx_red, max_shows })
    }

    pub fn anchors(&self) -> &'a AnchorSet<'a> {
        self.anchors
    }

    pub fn ctx_iss(&self) -> &Context {
        &self.ctx_iss
    }

    pub fn ctx_red(&self) -> &Context {
        &self.ctx_red
    }

    pub fn max_shows(&self) -> ShowCount {
        self.max_shows
    }
}

/// Client state while awaiting the Anchor's issue response.
///
/// This type intentionally does not implement `Clone` to discourage finalizing the same pending
/// token more than once.
pub struct PendingToken {
    nf_key: NfKey,
    r: Opening,
    t: Commitment,
}

impl core::fmt::Debug for PendingToken {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PendingToken").finish_non_exhaustive()
    }
}

impl PendingToken {
    /// Serialize the pending token into a fixed-size byte array for persistent client storage.
    ///
    /// The issuance context is not included in the serialized bytes and must be supplied by the
    /// application to [`PendingToken::from_bytes`].
    ///
    /// The output contains secret token material and must be stored securely.
    pub fn to_bytes(&self) -> [u8; PENDING_TOKEN_BYTES] {
        let mut out = [0u8; PENDING_TOKEN_BYTES];
        let mut dst = out.as_mut_slice();
        write_slice(&mut dst, &self.nf_key);
        write_slice(&mut dst, &self.r);
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a pending token previously produced by [`PendingToken::to_bytes`] for the
    /// application-supplied issuance context `ctx_iss`, recomputing the commitment from the
    /// opening so inconsistent state is unrepresentable.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != PENDING_TOKEN_BYTES`.
    pub fn from_bytes(mut bytes: &[u8], ctx_iss: &Context) -> Result<Self, Error> {
        if bytes.len() != PENDING_TOKEN_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf_key = read_array(&mut bytes);
        let r = read_array(&mut bytes);
        debug_assert!(bytes.is_empty());
        let t = commit(&nf_key, ctx_iss, &r);
        Ok(Self { nf_key, r, t })
    }
}

/// A VOLE-IHAT token.
#[derive(Clone)]
pub struct Token {
    nf_key: NfKey,
    r: Opening,
    s: Preimage,
}

impl core::fmt::Debug for Token {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Token").finish_non_exhaustive()
    }
}

impl Token {
    /// Serialize the token into a fixed-size byte array for persistent client storage.
    ///
    /// The output contains secret token material and must be stored securely.
    pub fn to_bytes(&self) -> [u8; TOKEN_BYTES] {
        let mut out = [0u8; TOKEN_BYTES];
        let mut dst = out.as_mut_slice();
        write_slice(&mut dst, &self.nf_key);
        write_slice(&mut dst, &self.r);
        write_slice(&mut dst, &self.s);
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a token previously produced by [`Token::to_bytes`].
    ///
    /// This does not verify the token's UOV signature against an Anchor verification key; only
    /// deserialize bytes from trusted, authenticated local storage.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != TOKEN_BYTES`.
    pub fn from_bytes(mut bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != TOKEN_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf_key = read_array(&mut bytes);
        let r = read_array(&mut bytes);
        let s = read_array(&mut bytes);
        debug_assert!(bytes.is_empty());
        Ok(Self { nf_key, r, s })
    }
}

#[cfg(test)]
mod tests;
