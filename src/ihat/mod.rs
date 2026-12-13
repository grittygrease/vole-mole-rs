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
//! // Setup: Each Anchor generates a key pair and publishes its public key.
//! let anchor_sks: Vec<ihat::SecretKey> = (0..3).map(|_| ihat::SecretKey::generate(&mut rng)).collect();
//! // Clients and Moderators expand the published public keys. Moderators accept tokens from an
//! // Anchor Set, and remember the nullifier of every token they accept.
//! let anchor_pks: Vec<ihat::PublicKey> =
//!     anchor_sks.iter().map(|sk| ihat::PublicKey::new(sk.public_key().as_bytes())).collect();
//! let anchors = ihat::AnchorSet::new(&anchor_pks).unwrap();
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
//! let token = pending.finalize_issue(&anchor_pks[1], &response).unwrap();
//!
//! // Redeem.
//! //
//! // Client and Moderator agree on the digest of the challenge that triggered redemption.
//! let challenge_digest = [1; ihat::CHALLENGE_DIGEST_BYTES];
//! // Client: Request first redemption (show_index = 0) of up to max_shows = 2.
//! let request0 = token.redeem_request(&config, &challenge_digest, 0, &mut rng).unwrap();
//! // Moderator: Check the unverified nullifier before verifying the proof, then accept a valid
//! // token and record its nullifier.
//! let nf0 = ihat::parse_unverified_redeem_request(&config, &request0).expect("valid request length");
//! assert!(!redeemed.contains(&nf0));
//! let nf0 = ihat::finalize_redeem(&config, &request0, &challenge_digest).expect("valid request");
//! assert!(redeemed.insert(nf0));
//!
//! // Client: Request second redemption (show_index = 1) in the same context.
//! let request1 = token.redeem_request(&config, &challenge_digest, 1, &mut rng).unwrap();
//! let nf1 = ihat::finalize_redeem(&config, &request1, &challenge_digest).expect("valid request");
//! assert!(redeemed.insert(nf1));
//!
//! // A replayed request has the same nullifier, so the Moderator rejects it before verifying.
//! let nf = ihat::parse_unverified_redeem_request(&config, &request0).unwrap();
//! assert!(redeemed.contains(&nf));
//! ```

pub(crate) mod issue;
pub(crate) mod redeem;

pub use issue::{ISSUE_REQUEST_BYTES, issue_request, issue_response};
pub use redeem::{finalize_redeem, parse_unverified_redeem_request, redeem_request_bytes};

use crate::circuit::keccak800::{
    self, COMMITTED_STATES_BYTES, InputMap, OUTPUT_DEGREE, State, input_map, qs_byte, qs_input, qs_keccak,
};
use crate::circuit::uov::{
    Combination, qs_eval_combined_p1p2, qs_eval_combined_p3, qs_eval_combined_public_map_prepared,
};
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
#[cfg(all(not(feature = "em128s"), not(feature = "em128mole10"), not(feature = "em128mole9")))]
type VoleithParams = voleith::Em128f;
#[cfg(feature = "em128s")]
type VoleithParams = voleith::Em128s;
#[cfg(feature = "em128mole10")]
type VoleithParams = voleith::Em128Mole10;
#[cfg(feature = "em128mole9")]
type VoleithParams = voleith::Em128Mole9;

crate::keypair::define_keypair!("Anchor");

pub const VERSION: u8 = crate::wire_profile_version(1);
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

pub(crate) fn derive(nf_key: &NfKey, ctx_red: &Context, show_index: ShowIndex) -> Nullifier {
    prefix(&keccak800::keccak_p800(derive_state(nf_key, ctx_red, show_index)))
}

// Shared constraints.

/// Length of the anchor selector in witness bytes.
#[cfg(not(feature = "degree9-gadgets"))]
pub(super) const fn selector_bytes(num_anchors: usize) -> usize {
    num_anchors.div_ceil(8)
}

/// Degree-9 binary-tree anchor selector byte length:
/// - `N <= 1`: `0` bytes (single anchor needs no selector)
/// - `2 <= N <= 128`: `1` byte (6-bit tree for `N <= 64`, 7-bit tree for `65 <= N <= 128`)
/// - `N > 128`: `1 + ceil(ceil(N / 64) / 8)` bytes (two-layer: 6-bit inner tree + one-hot outer chunks)
#[cfg(feature = "degree9-gadgets")]
pub(super) const fn selector_bytes(num_anchors: usize) -> usize {
    if num_anchors <= 1 {
        0
    } else if num_anchors <= 128 {
        1
    } else {
        1 + num_anchors.div_ceil(64).div_ceil(8)
    }
}

#[cfg(not(feature = "degree9-gadgets"))]
fn encode_selector(b: &mut [u8], num_anchors: usize, i: usize) {
    for u in 0..num_anchors {
        let eq = (u as u64).ct_eq(&(i as u64));
        b[u / 8] |= u8::conditional_select(&0, &(1 << (u % 8)), eq);
    }
}

#[cfg(feature = "degree9-gadgets")]
fn encode_selector(b: &mut [u8], num_anchors: usize, i: usize) {
    if num_anchors <= 1 {
        return;
    }
    if num_anchors <= 128 {
        b[0] = i as u8;
    } else {
        b[0] = (i & 63) as u8;
        let chunk = i >> 6;
        let num_chunks = num_anchors.div_ceil(64);
        for c in 0..num_chunks {
            let eq = (c as u64).ct_eq(&(chunk as u64));
            b[1 + c / 8] |= u8::conditional_select(&0, &(1 << (c % 8)), eq);
        }
    }
}

#[cfg(not(feature = "degree9-gadgets"))]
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

#[cfg(feature = "degree9-gadgets")]
fn expand_level<Q: Qs, const D: usize, const E: usize>(q: &Q, level: &[Q::Bit<D>], xj: &Q::Bit<1>) -> Vec<Q::Bit<E>> {
    let mut nxt = Vec::with_capacity(level.len() * 2);
    for node in level {
        let br1 = q.bit_mul::<D, 1, E>(node, xj);
        let br0 = q.bit_add(&q.bit_lift::<D, E>(node), &br1);
        nxt.push(br0);
        nxt.push(br1);
    }
    nxt
}

/// Expand 6 witness bits into 64 degree-6 Lagrange indicator polynomials `chi_u(x)` (62 multiplications).
#[cfg(feature = "degree9-gadgets")]
fn expand_tree_6<Q: Qs>(q: &mut Q, wit_off_b: usize) -> Vec<Q::Bit<6>> {
    let x: [Q::Bit<1>; 6] = core::array::from_fn(|j| {
        let bit = q.witness_bit(8 * wit_off_b + j);
        q.add_bit_constraint(&bit);
        bit
    });
    // Zero-pad bits 6 and 7 to preserve witness non-malleability.
    for j in 6..8 {
        let z = q.witness_bit(8 * wit_off_b + j);
        let v = q.bit_to_val(&z);
        q.add_constraint::<1>(&v);
    }
    let l1 = vec![q.bit_add_one(&x[5]), x[5]];
    let l2 = expand_level::<Q, 1, 2>(q, &l1, &x[4]);
    let l3 = expand_level::<Q, 2, 3>(q, &l2, &x[3]);
    let l4 = expand_level::<Q, 3, 4>(q, &l3, &x[2]);
    let l5 = expand_level::<Q, 4, 5>(q, &l4, &x[1]);
    expand_level::<Q, 5, 6>(q, &l5, &x[0])
}

/// Expand 7 witness bits into 128 degree-7 Lagrange indicator polynomials `chi_u(x)` (126 multiplications).
#[cfg(feature = "degree9-gadgets")]
fn expand_tree_7<Q: Qs>(q: &mut Q, wit_off_b: usize) -> Vec<Q::Bit<7>> {
    let x: [Q::Bit<1>; 7] = core::array::from_fn(|j| {
        let bit = q.witness_bit(8 * wit_off_b + j);
        q.add_bit_constraint(&bit);
        bit
    });
    // Zero-pad bit 7 to preserve witness non-malleability.
    let z = q.witness_bit(8 * wit_off_b + 7);
    let v = q.bit_to_val(&z);
    q.add_constraint::<1>(&v);
    let l1 = vec![q.bit_add_one(&x[6]), x[6]];
    let l2 = expand_level::<Q, 1, 2>(q, &l1, &x[5]);
    let l3 = expand_level::<Q, 2, 3>(q, &l2, &x[4]);
    let l4 = expand_level::<Q, 3, 4>(q, &l3, &x[3]);
    let l5 = expand_level::<Q, 4, 5>(q, &l4, &x[2]);
    let l6 = expand_level::<Q, 5, 6>(q, &l5, &x[1]);
    expand_level::<Q, 6, 7>(q, &l6, &x[0])
}

#[cfg(feature = "degree9-gadgets")]
fn add_onehot_chunk_constraints<Q: Qs>(q: &mut Q, num_chunks: usize, wit_off_outer: usize) -> Vec<Q::Bit<1>> {
    let total_bits = 8 * num_chunks.div_ceil(8);
    let mut b: Vec<Q::Bit<1>> = (0..total_bits).map(|u| q.witness_bit(8 * wit_off_outer + u)).collect();
    for (u, bu) in b.iter().enumerate() {
        if u < num_chunks {
            q.add_bit_constraint(bu);
        } else {
            let v = q.bit_to_val(bu);
            q.add_constraint::<1>(&v);
        }
    }
    b.truncate(num_chunks);
    let mut pre = b[0];
    for u in 0..num_chunks - 1 {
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
#[cfg(not(feature = "degree9-gadgets"))]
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
    let prep = q.prepare_uov_macs(&s);
    let mut lq = q.val_const::<3>(Block::ZERO);
    if let Some(p1p2) = anchors.shared_p1p2() {
        let lp12 = qs_eval_combined_p1p2(q, p1p2, &s, wit_off_s, &prep, &l);
        let mut sum_b = b[0];
        for bu in &b[1..] {
            sum_b = q.bit_add(&sum_b, bu);
        }
        lq = q.bit_val_mul::<1, 2, 3>(&sum_b, &lp12);
        for u in 0..anchors.len() {
            let lp3 = qs_eval_combined_p3(q, anchors.p3_at(u), &s, wit_off_s, &prep, &l);
            lq = q.val_add(&lq, &q.bit_val_mul::<1, 2, 3>(&b[u], &lp3));
        }
    } else {
        for (u, pk) in anchors.full_keys().iter().enumerate() {
            let lp = qs_eval_combined_public_map_prepared(q, pk, &s, wit_off_s, &prep, &l);
            lq = q.val_add(&lq, &q.bit_val_mul::<1, 2, 3>(&b[u], &lp));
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

/// Degree-9 binary-tree selector + combined UOV signature constraint (`N = 1`, `N <= 64`, `N <= 128`, and `N > 128`).
#[cfg(feature = "degree9-gadgets")]
#[allow(clippy::too_many_arguments)]
fn add_selector_and_signature_constraints<Q: Qs>(
    q: &mut Q,
    anchors: &AnchorSet<'_>,
    wit_off_b: usize,
    wit_off_s: usize,
    out: &[Q::Bit<OUTPUT_DEGREE>],
    chal2: &[u8],
    dst: &[u8],
) {
    let num_anchors = anchors.len();
    let l = Combination::new(chal2, dst);
    let s: [Q::Val<1>; N] = core::array::from_fn(|i| q.witness_byte(wit_off_s + i));
    let prep = q.prepare_uov_macs(&s);
    let mut lout = q.val_const::<OUTPUT_DEGREE>(Block::ZERO);
    for k in 0..M {
        let byte = qs_byte::<Q, OUTPUT_DEGREE>(q, out, k);
        lout = q.val_add(&lout, &q.val_scale(l.coeff(k), &byte));
    }

    if num_anchors == 1 {
        let lp = if let Some(p1p2) = anchors.shared_p1p2() {
            let lp12 = qs_eval_combined_p1p2(q, p1p2, &s, wit_off_s, &prep, &l);
            let lp3 = qs_eval_combined_p3(q, anchors.p3_at(0), &s, wit_off_s, &prep, &l);
            q.val_add(&lp12, &lp3)
        } else {
            qs_eval_combined_public_map_prepared(q, anchors.full_keys()[0], &s, wit_off_s, &prep, &l)
        };
        let x = q.val_add(&lout, &q.val_lift::<2, OUTPUT_DEGREE>(&lp));
        q.add_constraint::<OUTPUT_DEGREE>(&x);
    } else if num_anchors <= 64 {
        let chi = expand_tree_6(q, wit_off_b);
        let sum_chi = if num_anchors < 64 {
            let mut sum = q.bit_const::<6>(false);
            for u in 0..num_anchors {
                sum = q.bit_add(&sum, &chi[u]);
            }
            let rng_err = q.bit_add_one(&sum);
            let v = q.bit_to_val(&rng_err);
            q.add_constraint::<6>(&v);
            Some(sum)
        } else {
            None
        };
        let mut lq = q.val_const::<8>(Block::ZERO);
        if let Some(p1p2) = anchors.shared_p1p2() {
            let lp12 = qs_eval_combined_p1p2(q, p1p2, &s, wit_off_s, &prep, &l);
            lq = match sum_chi {
                Some(sum) => q.bit_val_mul::<6, 2, 8>(&sum, &lp12),
                None => q.val_lift::<2, 8>(&lp12),
            };
            for u in 0..num_anchors {
                let lp3 = qs_eval_combined_p3(q, anchors.p3_at(u), &s, wit_off_s, &prep, &l);
                lq = q.val_add(&lq, &q.bit_val_mul::<6, 2, 8>(&chi[u], &lp3));
            }
        } else {
            for (u, pk) in anchors.full_keys().iter().enumerate() {
                let lp = qs_eval_combined_public_map_prepared(q, pk, &s, wit_off_s, &prep, &l);
                lq = q.val_add(&lq, &q.bit_val_mul::<6, 2, 8>(&chi[u], &lp));
            }
        }
        let x = q.val_add(&lout, &q.val_lift::<8, OUTPUT_DEGREE>(&lq));
        q.add_constraint::<OUTPUT_DEGREE>(&x);
    } else if num_anchors <= 128 {
        let chi = expand_tree_7(q, wit_off_b);
        let sum_chi = if num_anchors < 128 {
            let mut sum = q.bit_const::<7>(false);
            for u in 0..num_anchors {
                sum = q.bit_add(&sum, &chi[u]);
            }
            let rng_err = q.bit_add_one(&sum);
            let v = q.bit_to_val(&rng_err);
            q.add_constraint::<7>(&v);
            Some(sum)
        } else {
            None
        };
        let mut lq = q.val_const::<9>(Block::ZERO);
        if let Some(p1p2) = anchors.shared_p1p2() {
            let lp12 = qs_eval_combined_p1p2(q, p1p2, &s, wit_off_s, &prep, &l);
            lq = match sum_chi {
                Some(sum) => q.bit_val_mul::<7, 2, 9>(&sum, &lp12),
                None => q.val_lift::<2, 9>(&lp12),
            };
            for u in 0..num_anchors {
                let lp3 = qs_eval_combined_p3(q, anchors.p3_at(u), &s, wit_off_s, &prep, &l);
                lq = q.val_add(&lq, &q.bit_val_mul::<7, 2, 9>(&chi[u], &lp3));
            }
        } else {
            for (u, pk) in anchors.full_keys().iter().enumerate() {
                let lp = qs_eval_combined_public_map_prepared(q, pk, &s, wit_off_s, &prep, &l);
                lq = q.val_add(&lq, &q.bit_val_mul::<7, 2, 9>(&chi[u], &lp));
            }
        }
        const SIG_DEG: usize = if OUTPUT_DEGREE > 9 { OUTPUT_DEGREE } else { 9 };
        let x = q.val_add(&q.val_lift::<OUTPUT_DEGREE, SIG_DEG>(&lout), &q.val_lift::<9, SIG_DEG>(&lq));
        q.add_constraint::<SIG_DEG>(&x);
    } else {
        // Two-layer selector: 6-bit inner binary tree (deg 6) x one-hot outer chunk (deg 1) x UOV (deg 2) = deg 9.
        let chi = expand_tree_6(q, wit_off_b);
        let num_chunks = num_anchors.div_ceil(64);
        let outer = add_onehot_chunk_constraints(q, num_chunks, wit_off_b + 1);
        let rem = num_anchors - 64 * (num_chunks - 1);
        let rem_sum = if rem < 64 {
            let mut sum = q.bit_const::<6>(false);
            for v in 0..rem {
                sum = q.bit_add(&sum, &chi[v]);
            }
            let rng_err = q.bit_add_one(&sum);
            let masked = q.bit_mul::<1, 6, 7>(&outer[num_chunks - 1], &rng_err);
            let v = q.bit_to_val(&masked);
            q.add_constraint::<7>(&v);
            Some(sum)
        } else {
            None
        };
        let mut lq = q.val_const::<9>(Block::ZERO);
        if let Some(p1p2) = anchors.shared_p1p2() {
            let lp12 = qs_eval_combined_p1p2(q, p1p2, &s, wit_off_s, &prep, &l);
            let lp12_8 = q.val_lift::<2, 8>(&lp12);
            let full_chunks = if rem < 64 { num_chunks - 1 } else { num_chunks };
            let mut sum_full = q.bit_const::<1>(false);
            for c in 0..full_chunks {
                sum_full = q.bit_add(&sum_full, &outer[c]);
            }
            lq = q.bit_val_mul::<1, 8, 9>(&sum_full, &lp12_8);
            if let Some(rs) = rem_sum {
                let tail_12 = q.bit_val_mul::<6, 2, 8>(&rs, &lp12);
                lq = q.val_add(&lq, &q.bit_val_mul::<1, 8, 9>(&outer[num_chunks - 1], &tail_12));
            }
            for c in 0..num_chunks {
                let start = 64 * c;
                let end = (start + 64).min(num_anchors);
                let mut chunk_lq = q.val_const::<8>(Block::ZERO);
                for u in start..end {
                    let lp3 = qs_eval_combined_p3(q, anchors.p3_at(u), &s, wit_off_s, &prep, &l);
                    chunk_lq = q.val_add(&chunk_lq, &q.bit_val_mul::<6, 2, 8>(&chi[u - start], &lp3));
                }
                lq = q.val_add(&lq, &q.bit_val_mul::<1, 8, 9>(&outer[c], &chunk_lq));
            }
        } else {
            let fks = anchors.full_keys();
            for c in 0..num_chunks {
                let start = 64 * c;
                let end = (start + 64).min(num_anchors);
                let mut chunk_lq = q.val_const::<8>(Block::ZERO);
                for u in start..end {
                    let lp = qs_eval_combined_public_map_prepared(q, fks[u], &s, wit_off_s, &prep, &l);
                    chunk_lq = q.val_add(&chunk_lq, &q.bit_val_mul::<6, 2, 8>(&chi[u - start], &lp));
                }
                lq = q.val_add(&lq, &q.bit_val_mul::<1, 8, 9>(&outer[c], &chunk_lq));
            }
        }
        const SIG_DEG: usize = if OUTPUT_DEGREE > 9 { OUTPUT_DEGREE } else { 9 };
        let x = q.val_add(&q.val_lift::<OUTPUT_DEGREE, SIG_DEG>(&lout), &q.val_lift::<9, SIG_DEG>(&lq));
        q.add_constraint::<SIG_DEG>(&x);
    }
}

pub(crate) struct RedeemInstance<'a> {
    pub(crate) anchors: &'a AnchorSet<'a>,
    pub(crate) nf: Nullifier,
    pub(crate) ctx_iss: Context,
    pub(crate) ctx_red: Context,
    pub(crate) challenge_digest: ChallengeDigest,
    pub(crate) max_shows: ShowCount,
}

impl RedeemInstance<'_> {
    fn hash(&self, h: &mut Shake128) {
        h.update(&(self.anchors.len() as u32).to_le_bytes());
        for u in 0..self.anchors.len() {
            h.update(self.anchors.digest_at(u));
        }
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
enum AnchorStorage<'a> {
    /// Borrowed full expanded keys (with automatic detection when all keys share `pk_seed`).
    Full { keys: Vec<&'a uov::PublicKey>, all_same_seed: bool },
    /// Compact shared-seed storage: ONE expanded `(P1, P2)` (`274.7 KB`) + `N` compact `P3` blocks
    /// (`46.6 KB` each -> `3.25 MB` for `N=64` vs `20.5 MB` expanded).
    CompactShared {
        p1p2: Box<[u8]>,
        p3s: Vec<Box<[u8; uov::P3_BYTES]>>,
        digests: Vec<[u8; uov::PUBLIC_KEY_DIGEST_BYTES]>,
    },
}

/// A non-empty, ordered set of distinct Anchor (issuer) public keys.
///
/// Order is significant: the keys are hashed in order into the redemption proof transcript, so the
/// Client and Moderator must construct their [`AnchorSet`] with keys in the exact same order.
///
/// When all Anchors in an epoch share a CRS `pk_seed` (either via [`AnchorSet::new`] or compact
/// [`AnchorSet::from_shared_seed_p3s`]), `(P1, P2)` is evaluated once instead of `N` times,
/// producing bit-for-bit identical proofs with `~6.3x` fewer UOV monomials and `~6.3x` less RAM.
#[derive(Clone)]
pub struct AnchorSet<'a> {
    storage: AnchorStorage<'a>,
}

impl<'a> AnchorSet<'a> {
    /// Construct an Anchor Set from an ordered sequence of distinct public keys.
    ///
    /// Order is preserved and bound into redemption proofs; the Client and Moderator must pass the
    /// keys in the exact same order.
    ///
    /// Returns [`Error::InvalidAnchorSet`] if `keys` is empty, has more than `u32::MAX` keys, or
    /// has a repeated key.
    pub fn new(keys: impl IntoIterator<Item = &'a PublicKey>) -> Result<Self, Error> {
        let keys: Vec<_> = keys.into_iter().map(PublicKey::uov).collect();
        if keys.is_empty() || u32::try_from(keys.len()).is_err() {
            return Err(Error::InvalidAnchorSet);
        }
        let mut digests: Vec<_> = keys.iter().map(|pk| pk.digest()).collect();
        digests.sort_unstable();
        if digests.windows(2).any(|d| d[0] == d[1]) {
            return Err(Error::InvalidAnchorSet);
        }
        let first_seed = keys[0].pk_seed();
        let all_same_seed = keys.len() > 1 && keys.iter().all(|pk| pk.pk_seed() == first_seed);
        Ok(AnchorSet { storage: AnchorStorage::Full { keys, all_same_seed } })
    }

    /// Construct a compact shared-seed Anchor Set directly from one 16-byte `pk_seed` and an
    /// ordered sequence of per-anchor `P3` blocks (`46,575` B each). Expands `(P1, P2)` ONCE
    /// (`274.7 KB` total + `46.6 KB`/anchor = `3.25 MB` for `N=64` vs `20.5 MB`).
    pub fn from_shared_seed_p3s(
        pk_seed: &[u8; 16],
        p3_blocks: impl IntoIterator<Item = &'a [u8; 46575]>,
    ) -> Result<AnchorSet<'static>, Error> {
        let p3s: Vec<Box<[u8; uov::P3_BYTES]>> = p3_blocks.into_iter().map(|p| Box::new(*p)).collect();
        if p3s.is_empty() || u32::try_from(p3s.len()).is_err() {
            return Err(Error::InvalidAnchorSet);
        }
        let digests: Vec<[u8; uov::PUBLIC_KEY_DIGEST_BYTES]> =
            p3s.iter().map(|p3| uov::digest_from_parts(pk_seed, p3)).collect();
        let mut sorted = digests.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|d| d[0] == d[1]) {
            return Err(Error::InvalidAnchorSet);
        }
        let p1p2 = uov::expand_shared_p1p2(pk_seed);
        Ok(AnchorSet { storage: AnchorStorage::CompactShared { p1p2, p3s, digests } })
    }

    /// Construct a compact shared-seed Anchor Set from existing `PublicKey`s that share a `pk_seed`.
    /// Returns [`Error::InvalidAnchorSet`] if keys are empty, duplicate, or have differing `pk_seed`s.
    pub fn from_shared_seed_keys(keys: impl IntoIterator<Item = &'a PublicKey>) -> Result<AnchorSet<'static>, Error> {
        let keys: Vec<&PublicKey> = keys.into_iter().collect();
        if keys.is_empty() {
            return Err(Error::InvalidAnchorSet);
        }
        let seed = keys[0].pk_seed();
        if !keys.iter().all(|k| k.pk_seed() == seed) {
            return Err(Error::InvalidAnchorSet);
        }
        Self::from_shared_seed_p3s(seed, keys.iter().map(|k| k.p3_bytes()))
    }

    #[cfg(test)]
    pub(crate) fn new_unfactored_for_test(keys: impl IntoIterator<Item = &'a PublicKey>) -> Self {
        let keys: Vec<_> = keys.into_iter().map(PublicKey::uov).collect();
        AnchorSet { storage: AnchorStorage::Full { keys, all_same_seed: false } }
    }

    pub fn len(&self) -> usize {
        match &self.storage {
            AnchorStorage::Full { keys, .. } => keys.len(),
            AnchorStorage::CompactShared { p3s, .. } => p3s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True if all Anchors share a single `(P1, P2)` matrix.
    pub fn is_shared_seed(&self) -> bool {
        match &self.storage {
            AnchorStorage::Full { all_same_seed, .. } => *all_same_seed,
            AnchorStorage::CompactShared { .. } => true,
        }
    }

    /// Heap bytes of expanded UOV map data held by this AnchorSet.
    pub fn memory_bytes(&self) -> usize {
        match &self.storage {
            AnchorStorage::Full { keys, .. } => keys.len() * uov::EXPANDED_PUBLIC_KEY_BYTES,
            AnchorStorage::CompactShared { p1p2, p3s, .. } => p1p2.len() + p3s.len() * uov::P3_BYTES,
        }
    }

    pub(crate) fn shared_p1p2(&self) -> Option<&[u8]> {
        match &self.storage {
            AnchorStorage::Full { keys, all_same_seed } if *all_same_seed => Some(keys[0].expanded_p1p2()),
            AnchorStorage::Full { .. } => None,
            AnchorStorage::CompactShared { p1p2, .. } => Some(p1p2),
        }
    }

    pub(crate) fn p3_at(&self, u: usize) -> &[u8; uov::P3_BYTES] {
        match &self.storage {
            AnchorStorage::Full { keys, .. } => keys[u].p3_bytes(),
            AnchorStorage::CompactShared { p3s, .. } => &p3s[u],
        }
    }

    pub(crate) fn full_keys(&self) -> &[&'a uov::PublicKey] {
        match &self.storage {
            AnchorStorage::Full { keys, .. } => keys,
            AnchorStorage::CompactShared { .. } => unreachable!("CompactShared always uses shared_p1p2 path"),
        }
    }

    pub(crate) fn digest_at(&self, u: usize) -> &[u8; uov::PUBLIC_KEY_DIGEST_BYTES] {
        match &self.storage {
            AnchorStorage::Full { keys, .. } => keys[u].digest(),
            AnchorStorage::CompactShared { digests, .. } => &digests[u],
        }
    }

    /// Index of the Anchor whose public map takes s to t, without branching on the index.
    fn find_issuer(&self, t: &Commitment, s: &Preimage) -> Result<usize, Error> {
        let mut i = 0u64;
        let mut found = Choice::from(0);
        if let Some(p1p2) = self.shared_p1p2() {
            let base = uov::eval_p1p2(p1p2, s);
            for u in 0..self.len() {
                let mut val = uov::eval_p3(self.p3_at(u), s);
                for (v, &b) in val.iter_mut().zip(&base) {
                    *v ^= b;
                }
                let eq = t.ct_eq(&val);
                i.conditional_assign(&(u as u64), eq);
                found |= eq;
            }
        } else {
            for (u, pk) in self.full_keys().iter().enumerate() {
                let eq = t.ct_eq(&pk.eval(s));
                i.conditional_assign(&(u as u64), eq);
                found |= eq;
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
    /// This does not verify the token's UOV signature against an Anchor public key; only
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
