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

mod issue;
pub(crate) mod redeem;

pub use issue::{ISSUE_REQUEST_BYTES, issue_request, issue_response};
pub use redeem::{
    checked_redeem_request_bytes, finalize_redeem, parse_unverified_redeem_request, redeem_request_bytes,
};

use std::sync::Arc;

use crate::circuit::keccak800::{
    self, InputMap, OUTPUT_DEGREE, OUTPUT_DEGREE_D32, State, input_map, qs_byte, qs_input, qs_keccak, qs_keccak_d32,
};
use crate::circuit::uov::{
    Combination, prepare_uov_macs, qs_eval_combined_p1p2, qs_eval_combined_p3, qs_eval_combined_public_map_prepared,
};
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
use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

/// The default VOLEitH parameter set for v1 proofs.
#[cfg(test)]
type VoleithParams = <DefaultV1 as Suite>::Params;

crate::keypair::define_keypair!("Anchor");

pub const VERSION: u8 = DefaultV1::IHAT_VERSION;
/// Maximum number of Anchors permitted in an [`AnchorSet`] (guarantees overflow-free proof sizing
/// on both 32-bit and 64-bit targets).
pub const MAX_ANCHORS: usize = 1 << 20;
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

const fn com_dst<S: Suite>() -> Dst {
    make_dst(b"mous", S::IHAT_VERSION, b'c', b'0')
}
const fn derive_dst<S: Suite>() -> Dst {
    make_dst(b"mous", S::IHAT_VERSION, b'd', b'0')
}
const fn issue_proof_dst<S: Suite>() -> Dst {
    make_dst(b"mous", S::IHAT_VERSION, b'i', b'0')
}
const fn issue_seed_dst<S: Suite>() -> Dst {
    make_dst(b"mous", S::IHAT_VERSION, b's', b'0')
}
const fn redeem_combine_dst<S: Suite>() -> Dst {
    make_dst(b"mous", S::IHAT_VERSION, b'l', b'0')
}
const fn redeem_proof_dst<S: Suite>() -> Dst {
    make_dst(b"mous", S::IHAT_VERSION, b'r', b'0')
}
const fn redeem_seed_dst<S: Suite>() -> Dst {
    make_dst(b"mous", S::IHAT_VERSION, b's', b'1')
}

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
    KeyGenFailed,
    InvalidKey,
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
            Error::KeyGenFailed => "VOLE-IHAT: key generation failed",
            Error::InvalidKey => "VOLE-IHAT: invalid key",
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

fn com_state_for<S: Suite>(nf_key: &NfKey, ctx_iss: &Context, r: &Opening) -> State {
    let mut s = [0u8; 100];
    put(&mut s, 0, &com_dst::<S>());
    put(&mut s, COM_OFF_R, r);
    put(&mut s, COM_OFF_CTX_ISS, ctx_iss);
    put(&mut s, COM_OFF_NF_KEY, nf_key);
    s
}

fn derive_state_for<S: Suite>(nf_key: &NfKey, ctx_red: &Context, show_index: ShowIndex) -> State {
    let mut s = [0u8; 100];
    put(&mut s, 0, &derive_dst::<S>());
    put(&mut s, DERIVE_OFF_NF_KEY, nf_key);
    put(&mut s, DERIVE_OFF_CTX_RED, ctx_red);
    put(&mut s, DERIVE_OFF_SHOW_INDEX, &show_index.to_le_bytes());
    s
}

fn prefix<const K: usize>(s: &State) -> [u8; K] {
    s[..K].try_into().unwrap()
}

pub(crate) fn commit_for<S: Suite>(nf_key: &NfKey, ctx_iss: &Context, r: &Opening) -> Commitment {
    prefix(&keccak800::keccak_p800(com_state_for::<S>(nf_key, ctx_iss, r)))
}

pub(crate) fn derive_for<S: Suite>(nf_key: &NfKey, ctx_red: &Context, show_index: ShowIndex) -> Nullifier {
    prefix(&keccak800::keccak_p800(derive_state_for::<S>(nf_key, ctx_red, show_index)))
}

#[cfg(test)]
fn commit(nf_key: &NfKey, ctx_iss: &Context, r: &Opening) -> Commitment {
    commit_for::<DefaultV1>(nf_key, ctx_iss, r)
}

#[cfg(test)]
fn derive(nf_key: &NfKey, ctx_red: &Context, show_index: ShowIndex) -> Nullifier {
    derive_for::<DefaultV1>(nf_key, ctx_red, show_index)
}

// Shared constraints.

/// Length of the anchor selector witness bytes for `num_anchors` under suite `S`:
/// - Default v1 (`USE_DEGREE9_GADGETS == false`): one-hot `ceil(N / 8)` bytes.
/// - Degree-9 binary-tree selector (`USE_DEGREE9_GADGETS == true`):
///   - `N <= 1`: `0` bytes
///   - `2 <= N <= 128`: `1` byte (6-bit tree for `2 <= N <= 64`, 7-bit tree for `65 <= N <= 128`)
///   - `N > 128`: `1 + ceil(ceil(N / 64) / 8)` bytes (6-bit inner tree + one-hot outer chunks)
pub(crate) const fn selector_bytes_for<S: Suite>(num_anchors: usize) -> usize {
    if !S::USE_DEGREE9_GADGETS {
        num_anchors.div_ceil(8)
    } else if num_anchors <= 1 {
        0
    } else if num_anchors <= 128 {
        1
    } else {
        1 + num_anchors.div_ceil(64).div_ceil(8)
    }
}

pub(crate) fn encode_selector_for<S: Suite>(b: &mut [u8], num_anchors: usize, i: usize) {
    if !S::USE_DEGREE9_GADGETS {
        for u in 0..num_anchors {
            let eq = (u as u64).ct_eq(&(i as u64));
            b[u / 8] |= u8::conditional_select(&0, &(1 << (u % 8)), eq);
        }
    } else if num_anchors <= 1 {
        // 0 selector bytes
    } else if num_anchors <= 128 {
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

/// Constrain the one-hot selector of the issuing Anchor among `num_anchors > 0`.
fn add_onehot_selector_constraints<Q: Qs>(q: &mut Q, num_anchors: usize, wit_off_b: usize) -> Vec<Q::Bit<1>> {
    let mut b: Vec<Q::Bit<1>> = (0..8 * num_anchors.div_ceil(8)).map(|u| q.witness_bit(8 * wit_off_b + u)).collect();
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
    for bu in &b[1..] {
        let p = q.bit_mul::<1, 1, 2>(&pre, bu);
        let v = q.bit_to_val(&p);
        q.add_constraint::<2>(&v);
        pre = q.bit_add(&pre, bu);
    }
    let w = q.bit_add_one(&pre);
    let v = q.bit_to_val(&w);
    q.add_constraint::<1>(&v);
    b
}

/// Expand one LSB-first binary-tree selector layer (matching C++23 `selector_expand_layer`).
fn expand_layer_lsb<Q: Qs, const D: usize, const E: usize>(
    q: &Q,
    prev: &[Q::Bit<D>],
    xk: &Q::Bit<1>,
) -> Vec<Q::Bit<E>> {
    let m = prev.len();
    let mut next = vec![q.bit_const::<E>(false); 2 * m];
    for (u, node) in prev.iter().enumerate() {
        let p1 = q.bit_mul::<D, 1, E>(node, xk);
        let p0 = q.bit_add(&q.bit_lift::<D, E>(node), &p1);
        next[u] = p0;
        next[u | m] = p1;
    }
    next
}

/// Expand 6 witness bits `x[0..6]` into 64 degree-6 Lagrange indicators `L_u(x)` (62 muls),
/// adding 6 bit constraints and 2 zero-pad constraints on `x[6..8]`.
fn expand_tree_6<Q: Qs>(q: &mut Q, wit_off_b: usize) -> Vec<Q::Bit<6>> {
    let x: [Q::Bit<1>; 6] = core::array::from_fn(|j| {
        let bit = q.witness_bit(8 * wit_off_b + j);
        q.add_bit_constraint(&bit);
        bit
    });
    for j in 6..8 {
        let z = q.witness_bit(8 * wit_off_b + j);
        let v = q.bit_to_val(&z);
        q.add_constraint::<1>(&v);
    }
    let l1 = vec![q.bit_add_one(&x[0]), x[0]];
    let l2 = expand_layer_lsb::<Q, 1, 2>(q, &l1, &x[1]);
    let l3 = expand_layer_lsb::<Q, 2, 3>(q, &l2, &x[2]);
    let l4 = expand_layer_lsb::<Q, 3, 4>(q, &l3, &x[3]);
    let l5 = expand_layer_lsb::<Q, 4, 5>(q, &l4, &x[4]);
    expand_layer_lsb::<Q, 5, 6>(q, &l5, &x[5])
}

/// Expand 7 witness bits `x[0..7]` into 128 degree-7 Lagrange indicators `L_u(x)` (126 muls),
/// adding 7 bit constraints and 1 zero-pad constraint on `x[7]`.
fn expand_tree_7<Q: Qs>(q: &mut Q, wit_off_b: usize) -> Vec<Q::Bit<7>> {
    let x: [Q::Bit<1>; 7] = core::array::from_fn(|j| {
        let bit = q.witness_bit(8 * wit_off_b + j);
        q.add_bit_constraint(&bit);
        bit
    });
    let z = q.witness_bit(8 * wit_off_b + 7);
    let v = q.bit_to_val(&z);
    q.add_constraint::<1>(&v);
    let l1 = vec![q.bit_add_one(&x[0]), x[0]];
    let l2 = expand_layer_lsb::<Q, 1, 2>(q, &l1, &x[1]);
    let l3 = expand_layer_lsb::<Q, 2, 3>(q, &l2, &x[2]);
    let l4 = expand_layer_lsb::<Q, 3, 4>(q, &l3, &x[3]);
    let l5 = expand_layer_lsb::<Q, 4, 5>(q, &l4, &x[4]);
    let l6 = expand_layer_lsb::<Q, 5, 6>(q, &l5, &x[5]);
    expand_layer_lsb::<Q, 6, 7>(q, &l6, &x[6])
}

pub(crate) enum AnchorSelector<Q: Qs> {
    OneHot(Vec<Q::Bit<1>>),
    Single,
    Tree6 { chi: Vec<Q::Bit<6>>, sum_chi: Q::Bit<6> },
    Tree7 { chi: Vec<Q::Bit<7>>, sum_chi: Q::Bit<7> },
    TwoLayer { chi: Vec<Q::Bit<6>>, outer: Vec<Q::Bit<1>>, rem_sum: Option<Q::Bit<6>> },
}

/// Emit anchor selector constraints (before Keccak, matching upstream v1 and C++23).
///
/// For `USE_DEGREE9_GADGETS == true` and `2 <= num_anchors <= 64`, this emits exactly 9
/// constraints: 6 bit constraints on `x[0..6]`, 2 zero-pad constraints on `x[6..8]`, and the
/// degree-6 range constraint `1 + sum_{u=0}^{N-1} L_u(x) == 0` (always emitted, including at
/// `N = 64`, matching C++23's constant `SELECTOR_NUM_CONSTRAINTS = 9`).
pub(crate) fn add_selector_constraints_for<S: Suite, Q: Qs>(
    q: &mut Q,
    num_anchors: usize,
    wit_off_b: usize,
) -> AnchorSelector<Q> {
    if !S::USE_DEGREE9_GADGETS {
        return AnchorSelector::OneHot(add_onehot_selector_constraints(q, num_anchors, wit_off_b));
    }
    if num_anchors == 1 {
        AnchorSelector::Single
    } else if num_anchors <= 64 {
        let chi = expand_tree_6(q, wit_off_b);
        let mut sum_chi = q.bit_const::<6>(false);
        for c in &chi[..num_anchors] {
            sum_chi = q.bit_add(&sum_chi, c);
        }
        let rng_err = q.bit_add_one(&sum_chi);
        let v = q.bit_to_val(&rng_err);
        q.add_constraint::<6>(&v);
        AnchorSelector::Tree6 { chi, sum_chi }
    } else if num_anchors <= 128 {
        let chi = expand_tree_7(q, wit_off_b);
        let mut sum_chi = q.bit_const::<7>(false);
        for c in &chi[..num_anchors] {
            sum_chi = q.bit_add(&sum_chi, c);
        }
        let rng_err = q.bit_add_one(&sum_chi);
        let v = q.bit_to_val(&rng_err);
        q.add_constraint::<7>(&v);
        AnchorSelector::Tree7 { chi, sum_chi }
    } else {
        let chi = expand_tree_6(q, wit_off_b);
        let num_chunks = num_anchors.div_ceil(64);
        let outer = add_onehot_selector_constraints(q, num_chunks, wit_off_b + 1);
        let rem = num_anchors - 64 * (num_chunks - 1);
        let rem_sum = if rem < 64 {
            let mut sum = q.bit_const::<6>(false);
            for c in &chi[..rem] {
                sum = q.bit_add(&sum, c);
            }
            let rng_err = q.bit_add_one(&sum);
            let masked = q.bit_mul::<1, 6, 7>(&outer[num_chunks - 1], &rng_err);
            let v = q.bit_to_val(&masked);
            q.add_constraint::<7>(&v);
            Some(sum)
        } else {
            None
        };
        AnchorSelector::TwoLayer { chi, outer, rem_sum }
    }
}

/// l(Q(s)) = l(out[0..M]) for the selected Anchor's public map Q, with l derived from chal2.
/// `OUT_D` is the Keccak output degree (`8` for `d = 9`, `16` for `d = 32`), and
/// `SIG_D = max(OUT_D, 9)` (`9` for `d = 9`, `16` for `d = 32`).
#[allow(clippy::too_many_arguments)]
fn add_signature_constraint<Q: Qs, U: UovParams, const OUT_D: usize, const SIG_D: usize>(
    q: &mut Q,
    anchors: &GenericAnchorSet<'_, U>,
    selector: &AnchorSelector<Q>,
    wit_off_s: usize,
    out: &[Q::Bit<OUT_D>],
    chal2: &[u8],
    dst: &[u8],
) {
    let l = Combination::new(chal2, dst);
    let s_buf: [Q::Val<1>; uov::MAX_N] =
        core::array::from_fn(|i| if i < U::N { q.witness_byte(wit_off_s + i) } else { q.val_const::<1>(Block::ZERO) });
    let s = &s_buf[..U::N];
    let prep = prepare_uov_macs::<Q, U>(q, s);
    let mut lout = q.val_const::<OUT_D>(Block::ZERO);
    for k in 0..M {
        let byte = qs_byte::<Q, OUT_D>(q, out, k);
        lout = q.val_add(&lout, &q.val_scale(l.coeff(k), &byte));
    }
    match selector {
        AnchorSelector::OneHot(b) => {
            let mut lq = q.val_const::<3>(Block::ZERO);
            if let Some(p1p2) = anchors.shared_p1p2() {
                let lp12 = qs_eval_combined_p1p2::<Q, U>(q, p1p2, s, wit_off_s, &prep, &l);
                let mut sum_b = b[0];
                for bu in &b[1..] {
                    sum_b = q.bit_add(&sum_b, bu);
                }
                lq = q.bit_val_mul::<1, 2, 3>(&sum_b, &lp12);
                for (u, bu) in b.iter().enumerate() {
                    let lp3 = qs_eval_combined_p3::<Q, U>(q, anchors.p3_at(u), s, wit_off_s, &prep, &l);
                    lq = q.val_add(&lq, &q.bit_val_mul::<1, 2, 3>(bu, &lp3));
                }
            } else {
                for (u, pk) in anchors.full_keys().iter().enumerate() {
                    let lp = qs_eval_combined_public_map_prepared::<Q, U>(q, pk, s, wit_off_s, &prep, &l);
                    lq = q.val_add(&lq, &q.bit_val_mul::<1, 2, 3>(&b[u], &lp));
                }
            }
            let x = q.val_add(&lout, &q.val_lift::<3, OUT_D>(&lq));
            q.add_constraint::<OUT_D>(&x);
        }
        AnchorSelector::Single => {
            let lp = if let Some(p1p2) = anchors.shared_p1p2() {
                let lp12 = qs_eval_combined_p1p2::<Q, U>(q, p1p2, s, wit_off_s, &prep, &l);
                let lp3 = qs_eval_combined_p3::<Q, U>(q, anchors.p3_at(0), s, wit_off_s, &prep, &l);
                q.val_add(&lp12, &lp3)
            } else {
                qs_eval_combined_public_map_prepared::<Q, U>(q, anchors.full_keys()[0], s, wit_off_s, &prep, &l)
            };
            let x = q.val_add(&lout, &q.val_lift::<2, OUT_D>(&lp));
            q.add_constraint::<OUT_D>(&x);
        }
        AnchorSelector::Tree6 { chi, sum_chi } => {
            let mut lq = q.val_const::<8>(Block::ZERO);
            if let Some(p1p2) = anchors.shared_p1p2() {
                let lp12 = qs_eval_combined_p1p2::<Q, U>(q, p1p2, s, wit_off_s, &prep, &l);
                lq = q.bit_val_mul::<6, 2, 8>(sum_chi, &lp12);
                for (u, cu) in chi.iter().enumerate().take(anchors.len()) {
                    let lp3 = qs_eval_combined_p3::<Q, U>(q, anchors.p3_at(u), s, wit_off_s, &prep, &l);
                    lq = q.val_add(&lq, &q.bit_val_mul::<6, 2, 8>(cu, &lp3));
                }
            } else {
                for (u, pk) in anchors.full_keys().iter().enumerate() {
                    let lp = qs_eval_combined_public_map_prepared::<Q, U>(q, pk, s, wit_off_s, &prep, &l);
                    lq = q.val_add(&lq, &q.bit_val_mul::<6, 2, 8>(&chi[u], &lp));
                }
            }
            let x = q.val_add(&lout, &q.val_lift::<8, OUT_D>(&lq));
            q.add_constraint::<OUT_D>(&x);
        }
        AnchorSelector::Tree7 { chi, sum_chi } => {
            let mut lq = q.val_const::<9>(Block::ZERO);
            if let Some(p1p2) = anchors.shared_p1p2() {
                let lp12 = qs_eval_combined_p1p2::<Q, U>(q, p1p2, s, wit_off_s, &prep, &l);
                lq = q.bit_val_mul::<7, 2, 9>(sum_chi, &lp12);
                for (u, cu) in chi.iter().enumerate().take(anchors.len()) {
                    let lp3 = qs_eval_combined_p3::<Q, U>(q, anchors.p3_at(u), s, wit_off_s, &prep, &l);
                    lq = q.val_add(&lq, &q.bit_val_mul::<7, 2, 9>(cu, &lp3));
                }
            } else {
                for (u, pk) in anchors.full_keys().iter().enumerate() {
                    let lp = qs_eval_combined_public_map_prepared::<Q, U>(q, pk, s, wit_off_s, &prep, &l);
                    lq = q.val_add(&lq, &q.bit_val_mul::<7, 2, 9>(&chi[u], &lp));
                }
            }
            let x = q.val_add(&q.val_lift::<OUT_D, SIG_D>(&lout), &q.val_lift::<9, SIG_D>(&lq));
            q.add_constraint::<SIG_D>(&x);
        }
        AnchorSelector::TwoLayer { chi, outer, rem_sum } => {
            let num_anchors = anchors.len();
            let num_chunks = outer.len();
            let mut lq = q.val_const::<9>(Block::ZERO);
            if let Some(p1p2) = anchors.shared_p1p2() {
                let lp12 = qs_eval_combined_p1p2::<Q, U>(q, p1p2, s, wit_off_s, &prep, &l);
                let lp12_8 = q.val_lift::<2, 8>(&lp12);
                let full_chunks = if rem_sum.is_some() { num_chunks - 1 } else { num_chunks };
                let mut sum_full = q.bit_const::<1>(false);
                for oc in &outer[..full_chunks] {
                    sum_full = q.bit_add(&sum_full, oc);
                }
                lq = q.bit_val_mul::<1, 8, 9>(&sum_full, &lp12_8);
                if let Some(rs) = rem_sum {
                    let tail_12 = q.bit_val_mul::<6, 2, 8>(rs, &lp12);
                    lq = q.val_add(&lq, &q.bit_val_mul::<1, 8, 9>(&outer[num_chunks - 1], &tail_12));
                }
                for (c, oc) in outer.iter().enumerate() {
                    let start = 64 * c;
                    let end = (start + 64).min(num_anchors);
                    let mut chunk_lq = q.val_const::<8>(Block::ZERO);
                    for u in start..end {
                        let lp3 = qs_eval_combined_p3::<Q, U>(q, anchors.p3_at(u), s, wit_off_s, &prep, &l);
                        chunk_lq = q.val_add(&chunk_lq, &q.bit_val_mul::<6, 2, 8>(&chi[u - start], &lp3));
                    }
                    lq = q.val_add(&lq, &q.bit_val_mul::<1, 8, 9>(oc, &chunk_lq));
                }
            } else {
                let fks = anchors.full_keys();
                for (c, oc) in outer.iter().enumerate() {
                    let start = 64 * c;
                    let end = (start + 64).min(num_anchors);
                    let mut chunk_lq = q.val_const::<8>(Block::ZERO);
                    for u in start..end {
                        let lp = qs_eval_combined_public_map_prepared::<Q, U>(q, fks[u], s, wit_off_s, &prep, &l);
                        chunk_lq = q.val_add(&chunk_lq, &q.bit_val_mul::<6, 2, 8>(&chi[u - start], &lp));
                    }
                    lq = q.val_add(&lq, &q.bit_val_mul::<1, 8, 9>(oc, &chunk_lq));
                }
            }
            let x = q.val_add(&q.val_lift::<OUT_D, SIG_D>(&lout), &q.val_lift::<9, SIG_D>(&lq));
            q.add_constraint::<SIG_D>(&x);
        }
    }
}

pub(crate) struct RedeemInstance<'a, U: UovParams = OvIp> {
    pub(crate) anchors: &'a GenericAnchorSet<'a, U>,
    pub(crate) nf: Nullifier,
    pub(crate) ctx_iss: Context,
    pub(crate) ctx_red: Context,
    pub(crate) challenge_digest: ChallengeDigest,
    pub(crate) max_shows: ShowCount,
}

impl<U: UovParams> RedeemInstance<'_, U> {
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

enum AnchorStorage<'a, U: UovParams> {
    /// Borrowed full expanded keys (with automatic detection when all keys share `pk_seed`).
    Full { keys: Vec<&'a uov::PublicKey<U>>, all_same_seed: bool },
    /// Compact shared-seed storage: ONE expanded `(P1, P2)` + flat `N * P3_BYTES` buffer in `Arc<[u8]>`.
    CompactShared {
        p1p2: Arc<[u8]>,
        p3s: Arc<[u8]>,
        digests: Arc<[[u8; uov::PUBLIC_KEY_DIGEST_BYTES]]>,
        _uov: PhantomData<U>,
    },
}

impl<U: UovParams> Clone for AnchorStorage<'_, U> {
    fn clone(&self) -> Self {
        match self {
            AnchorStorage::Full { keys, all_same_seed } => {
                AnchorStorage::Full { keys: keys.clone(), all_same_seed: *all_same_seed }
            }
            AnchorStorage::CompactShared { p1p2, p3s, digests, .. } => AnchorStorage::CompactShared {
                p1p2: Arc::clone(p1p2),
                p3s: Arc::clone(p3s),
                digests: Arc::clone(digests),
                _uov: PhantomData,
            },
        }
    }
}

/// Default `ov-Ip` Anchor Set.
pub type AnchorSet<'a> = GenericAnchorSet<'a, OvIp>;

/// A non-empty, ordered set of distinct Anchor (issuer) public keys.
///
/// Order is significant: the keys are hashed in order into the redemption proof transcript, so the
/// Client and Moderator must construct their [`GenericAnchorSet`] with keys in the exact same order.
///
/// When all Anchors share a `pk_seed` (via [`GenericAnchorSet::new`],
/// [`GenericAnchorSet::from_shared_seed_keys`], or [`GenericAnchorSet::from_shared_seed_p3s`]),
/// `(P1, P2)` is evaluated once instead of `N` times, producing byte-identical proofs with lower
/// memory and UOV evaluation cost.
pub struct GenericAnchorSet<'a, U: UovParams> {
    storage: AnchorStorage<'a, U>,
}

impl<U: UovParams> Clone for GenericAnchorSet<'_, U> {
    fn clone(&self) -> Self {
        Self { storage: self.storage.clone() }
    }
}

impl<'a, U: UovParams> GenericAnchorSet<'a, U> {
    /// Construct an Anchor Set from an ordered sequence of distinct public keys.
    ///
    /// Order is preserved and bound into redemption proofs; the Client and Moderator must pass the
    /// keys in the exact same order.
    ///
    /// Returns [`Error::InvalidAnchorSet`] if `keys` is empty, has more than [`MAX_ANCHORS`] keys,
    /// or has a repeated key.
    pub fn new(keys: impl IntoIterator<Item = &'a GenericPublicKey<U>>) -> Result<Self, Error> {
        let mut vec = Vec::new();
        for pk in keys {
            if vec.len() >= MAX_ANCHORS {
                return Err(Error::InvalidAnchorSet);
            }
            vec.push(pk.uov());
        }
        if vec.is_empty() {
            return Err(Error::InvalidAnchorSet);
        }
        let mut digests: Vec<_> = vec.iter().map(|pk| pk.digest()).collect();
        digests.sort_unstable();
        if digests.windows(2).any(|d| d[0] == d[1]) {
            return Err(Error::InvalidAnchorSet);
        }
        let first_seed = vec[0].pk_seed();
        let all_same_seed = vec.iter().all(|pk| pk.pk_seed() == first_seed);
        Ok(Self { storage: AnchorStorage::Full { keys: vec, all_same_seed } })
    }

    #[cfg(test)]
    pub(crate) fn new_unfactored_for_test(keys: impl IntoIterator<Item = &'a GenericPublicKey<U>>) -> Self {
        let keys: Vec<_> = keys.into_iter().map(GenericPublicKey::uov).collect();
        Self { storage: AnchorStorage::Full { keys, all_same_seed: false } }
    }

    pub fn len(&self) -> usize {
        match &self.storage {
            AnchorStorage::Full { keys, .. } => keys.len(),
            AnchorStorage::CompactShared { digests, .. } => digests.len(),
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
            AnchorStorage::Full { keys, .. } => keys.len() * U::EXPANDED_PUBLIC_KEY_BYTES,
            AnchorStorage::CompactShared { p1p2, p3s, .. } => p1p2.len() + p3s.len(),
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
            AnchorStorage::CompactShared { p3s, .. } => {
                p3s[u * uov::P3_BYTES..(u + 1) * uov::P3_BYTES].try_into().unwrap()
            }
        }
    }

    pub(crate) fn full_keys(&self) -> &[&'a uov::PublicKey<U>] {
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
    fn find_issuer(&self, t: &Commitment, s: &U::Preimage) -> Result<usize, Error> {
        let mut i = 0u64;
        let mut found = Choice::from(0);
        if let Some(p1p2) = self.shared_p1p2() {
            let base = uov::eval_p1p2_for::<U>(p1p2, s);
            for u in 0..self.len() {
                let mut val = uov::eval_p3_for::<U>(self.p3_at(u), s);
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

impl<U: UovParams> GenericAnchorSet<'static, U> {
    /// Construct a compact shared-seed Anchor Set directly from one 16-byte `pk_seed` and an
    /// ordered sequence of per-anchor `P3` blocks (each of length [`P3_BYTES`]).
    ///
    /// Expands `(P1, P2)` once and stores all `P3` blocks contiguously in an `Arc<[u8]>` so
    /// cloning is O(1) and no 46.6 KiB arrays are copied on the stack.
    ///
    /// Returns [`Error::InvalidAnchorSet`] if `p3_blocks` is empty, exceeds [`MAX_ANCHORS`],
    /// contains a slice whose length is not [`P3_BYTES`], or has duplicate keys.
    pub fn from_shared_seed_p3s<I>(pk_seed: &[u8; PK_SEED_BYTES], p3_blocks: I) -> Result<Self, Error>
    where
        I: IntoIterator,
        I::Item: AsRef<[u8]>,
    {
        let mut flat_p3s = Vec::new();
        let mut digests = Vec::new();
        for item in p3_blocks {
            if digests.len() >= MAX_ANCHORS {
                return Err(Error::InvalidAnchorSet);
            }
            let slice = item.as_ref();
            let Ok(p3_arr): Result<&[u8; uov::P3_BYTES], _> = slice.try_into() else {
                return Err(Error::InvalidAnchorSet);
            };
            digests.push(uov::digest_from_parts(pk_seed, p3_arr));
            flat_p3s.extend_from_slice(slice);
        }
        if digests.is_empty() {
            return Err(Error::InvalidAnchorSet);
        }
        let mut sorted = digests.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|d| d[0] == d[1]) {
            return Err(Error::InvalidAnchorSet);
        }
        let p1p2: Arc<[u8]> = Arc::from(uov::expand_shared_p1p2_for::<U>(pk_seed));
        Ok(Self {
            storage: AnchorStorage::CompactShared {
                p1p2,
                p3s: Arc::from(flat_p3s),
                digests: Arc::from(digests),
                _uov: PhantomData,
            },
        })
    }

    /// Construct a compact shared-seed Anchor Set from existing [`GenericPublicKey`]s that share a
    /// `pk_seed`, reusing their already-expanded `(P1, P2)` matrix and cached digests.
    ///
    /// Returns [`Error::InvalidAnchorSet`] if keys are empty, exceed [`MAX_ANCHORS`], contain
    /// duplicates, or have differing `pk_seed`s.
    pub fn from_shared_seed_keys<'a>(keys: impl IntoIterator<Item = &'a GenericPublicKey<U>>) -> Result<Self, Error> {
        let mut vec = Vec::new();
        for pk in keys {
            if vec.len() >= MAX_ANCHORS {
                return Err(Error::InvalidAnchorSet);
            }
            vec.push(pk.uov());
        }
        if vec.is_empty() {
            return Err(Error::InvalidAnchorSet);
        }
        let seed = vec[0].pk_seed();
        if !vec.iter().all(|k| k.pk_seed() == seed) {
            return Err(Error::InvalidAnchorSet);
        }
        let digests: Vec<[u8; uov::PUBLIC_KEY_DIGEST_BYTES]> = vec.iter().map(|k| *k.digest()).collect();
        let mut sorted = digests.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|d| d[0] == d[1]) {
            return Err(Error::InvalidAnchorSet);
        }
        let p1p2: Arc<[u8]> = Arc::from(vec[0].expanded_p1p2());
        let mut flat_p3s = Vec::with_capacity(vec.len() * uov::P3_BYTES);
        for k in &vec {
            flat_p3s.extend_from_slice(k.p3_bytes());
        }
        Ok(Self {
            storage: AnchorStorage::CompactShared {
                p1p2,
                p3s: Arc::from(flat_p3s),
                digests: Arc::from(digests),
                _uov: PhantomData,
            },
        })
    }
}

/// Default `ov-Ip` redemption configuration.
pub type RedeemConfig<'a> = GenericRedeemConfig<'a, OvIp>;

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
pub struct GenericRedeemConfig<'a, U: UovParams> {
    anchors: &'a GenericAnchorSet<'a, U>,
    ctx_iss: Context,
    ctx_red: Context,
    max_shows: ShowCount,
}

impl<U: UovParams> Clone for GenericRedeemConfig<'_, U> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<U: UovParams> Copy for GenericRedeemConfig<'_, U> {}

impl<'a, U: UovParams> GenericRedeemConfig<'a, U> {
    /// Construct a redemption configuration for `anchors`, `ctx_iss`, `ctx_red`, and per-context
    /// show limit `max_shows`.
    ///
    /// Returns [`Error::ZeroMaxShows`] if `max_shows` is 0.
    pub fn new(
        anchors: &'a GenericAnchorSet<'a, U>,
        ctx_iss: Context,
        ctx_red: Context,
        max_shows: ShowCount,
    ) -> Result<Self, Error> {
        if max_shows == 0 {
            return Err(Error::ZeroMaxShows);
        }
        Ok(Self { anchors, ctx_iss, ctx_red, max_shows })
    }

    pub fn anchors(&self) -> &'a GenericAnchorSet<'a, U> {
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
#[derive(Zeroize, ZeroizeOnDrop)]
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
    pub fn from_bytes(bytes: &[u8], ctx_iss: &Context) -> Result<Self, Error> {
        suite::pending_token_from_bytes::<DefaultV1>(bytes, ctx_iss)
    }
}

/// Default `ov-Ip` VOLE-IHAT token.
pub type Token = GenericToken<OvIp>;

/// A VOLE-IHAT token parameterized by UOV parameter set `U`.
#[derive(Zeroize, ZeroizeOnDrop)]
pub struct GenericToken<U: UovParams> {
    nf_key: NfKey,
    r: Opening,
    s: U::Preimage,
}

impl<U: UovParams> Clone for GenericToken<U> {
    fn clone(&self) -> Self {
        Self { nf_key: self.nf_key, r: self.r, s: self.s }
    }
}

impl<U: UovParams> core::fmt::Debug for GenericToken<U> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Token").finish_non_exhaustive()
    }
}

impl<U: UovParams> GenericToken<U> {
    /// Serialize the token into a fixed-size byte array for persistent client storage.
    ///
    /// The output contains secret token material and must be stored securely.
    pub fn to_bytes(&self) -> U::IhatTokenBytes {
        let mut out = U::zero_ihat_token_bytes();
        let mut dst = out.as_mut();
        write_slice(&mut dst, &self.nf_key);
        write_slice(&mut dst, &self.r);
        write_slice(&mut dst, self.s.as_ref());
        debug_assert!(dst.is_empty());
        out
    }

    /// Deserialize a token previously produced by [`GenericToken::to_bytes`].
    ///
    /// This does not verify the token's UOV signature against an Anchor public key; only
    /// deserialize bytes from trusted, authenticated local storage.
    ///
    /// Returns [`Error::InvalidEncoding`] if `bytes.len() != U::IHAT_TOKEN_BYTES`.
    pub fn from_bytes(mut bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != U::IHAT_TOKEN_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf_key = read_array(&mut bytes);
        let r = read_array(&mut bytes);
        let s = U::preimage_from_slice(bytes).ok_or(Error::InvalidEncoding)?;
        Ok(Self { nf_key, r, s })
    }
}

/// Suite-parameterized VOLE-IHAT operations (additive across all [`Suite`] implementations).
pub mod suite {
    use super::*;

    pub const fn issue_request_bytes<S: Suite>() -> usize {
        issue::issue_request_bytes::<S>()
    }

    pub const fn issue_response_bytes<S: Suite>() -> usize {
        S::Uov::N
    }

    pub const fn token_bytes<S: Suite>() -> usize {
        S::Uov::IHAT_TOKEN_BYTES
    }

    pub const fn checked_redeem_request_bytes<S: Suite>(num_anchors: usize) -> Option<usize> {
        redeem::checked_redeem_request_bytes_for::<S>(num_anchors)
    }

    pub const fn redeem_request_bytes<S: Suite>(num_anchors: usize) -> usize {
        redeem::redeem_request_bytes_for::<S>(num_anchors)
    }

    pub fn issue_request<S: Suite>(ctx_iss: &Context, rng: &mut (impl CryptoRng + ?Sized)) -> (PendingToken, Vec<u8>) {
        issue::issue_request_for::<S>(ctx_iss, rng)
    }

    pub fn issue_response<S: Suite>(
        sk: &GenericSecretKey<S::Uov>,
        request: &[u8],
        ctx_iss: &Context,
    ) -> Result<<S::Uov as UovParams>::Preimage, Error> {
        issue::issue_response_for::<S>(sk, request, ctx_iss)
    }

    pub fn finalize_issue<S: Suite>(
        pending: &PendingToken,
        pk: &GenericPublicKey<S::Uov>,
        response: &[u8],
    ) -> Result<GenericToken<S::Uov>, Error> {
        issue::finalize_issue_for::<S>(pending, pk, response)
    }

    pub fn redeem_request<S: Suite>(
        token: &GenericToken<S::Uov>,
        config: &GenericRedeemConfig<'_, S::Uov>,
        challenge_digest: &ChallengeDigest,
        show_index: ShowIndex,
        rng: &mut (impl CryptoRng + ?Sized),
    ) -> Result<Vec<u8>, Error> {
        redeem::redeem_request_for::<S>(token, config, challenge_digest, show_index, rng)
    }

    pub fn parse_unverified_redeem_request<S: Suite>(
        config: &GenericRedeemConfig<'_, S::Uov>,
        request: &[u8],
    ) -> Result<Nullifier, Error> {
        redeem::parse_unverified_redeem_request_for::<S>(config, request)
    }

    pub fn finalize_redeem<S: Suite>(
        config: &GenericRedeemConfig<'_, S::Uov>,
        request: &[u8],
        challenge_digest: &ChallengeDigest,
    ) -> Result<Nullifier, Error> {
        redeem::finalize_redeem_for::<S>(config, request, challenge_digest)
    }

    pub fn pending_token_from_bytes<S: Suite>(mut bytes: &[u8], ctx_iss: &Context) -> Result<PendingToken, Error> {
        if bytes.len() != PENDING_TOKEN_BYTES {
            return Err(Error::InvalidEncoding);
        }
        let nf_key = read_array(&mut bytes);
        let r = read_array(&mut bytes);
        debug_assert!(bytes.is_empty());
        let t = commit_for::<S>(&nf_key, ctx_iss, &r);
        Ok(PendingToken { nf_key, r, t })
    }
}

/// Hardened 128f VOLE-IHAT suite (`VERSION = 101`, binary-tree anchor selector, Rivain Configuration 2 CipherPoW).
pub mod hardened {
    use super::*;

    pub const VERSION: u8 = Hardened128f::IHAT_VERSION;
    pub const ISSUE_REQUEST_BYTES: usize = suite::issue_request_bytes::<Hardened128f>();

    pub const fn checked_redeem_request_bytes(num_anchors: usize) -> Option<usize> {
        suite::checked_redeem_request_bytes::<Hardened128f>(num_anchors)
    }

    pub const fn redeem_request_bytes(num_anchors: usize) -> usize {
        suite::redeem_request_bytes::<Hardened128f>(num_anchors)
    }

    pub fn issue_request(ctx_iss: &Context, rng: &mut (impl CryptoRng + ?Sized)) -> (PendingToken, Vec<u8>) {
        suite::issue_request::<Hardened128f>(ctx_iss, rng)
    }

    pub fn issue_response(sk: &SecretKey, request: &[u8], ctx_iss: &Context) -> Result<IssueResponse, Error> {
        suite::issue_response::<Hardened128f>(sk, request, ctx_iss)
    }

    pub fn finalize_issue(pending: &PendingToken, pk: &PublicKey, response: &[u8]) -> Result<Token, Error> {
        suite::finalize_issue::<Hardened128f>(pending, pk, response)
    }

    pub fn redeem_request(
        token: &Token,
        config: &RedeemConfig,
        challenge_digest: &ChallengeDigest,
        show_index: ShowIndex,
        rng: &mut (impl CryptoRng + ?Sized),
    ) -> Result<Vec<u8>, Error> {
        suite::redeem_request::<Hardened128f>(token, config, challenge_digest, show_index, rng)
    }

    pub fn parse_unverified_redeem_request(config: &RedeemConfig, request: &[u8]) -> Result<Nullifier, Error> {
        suite::parse_unverified_redeem_request::<Hardened128f>(config, request)
    }

    pub fn finalize_redeem(
        config: &RedeemConfig,
        request: &[u8],
        challenge_digest: &ChallengeDigest,
    ) -> Result<Nullifier, Error> {
        suite::finalize_redeem::<Hardened128f>(config, request, challenge_digest)
    }

    pub fn pending_token_from_bytes(bytes: &[u8], ctx_iss: &Context) -> Result<PendingToken, Error> {
        suite::pending_token_from_bytes::<Hardened128f>(bytes, ctx_iss)
    }
}

macro_rules! define_ihat_ov_ip_plus_2_suite {
    ($(#[$meta:meta])* $mod_name:ident, $suite:ty) => {
        $(#[$meta])*
        pub mod $mod_name {
            use super::*;

            pub type SecretKey = GenericSecretKey<OvIpPlus2>;
            pub type PublicKey = GenericPublicKey<OvIpPlus2>;
            pub type BeullensKeyPair = GenericBeullensKeyPair<OvIpPlus2>;
            pub type AnchorSet<'a> = GenericAnchorSet<'a, OvIpPlus2>;
            pub type RedeemConfig<'a> = GenericRedeemConfig<'a, OvIpPlus2>;
            pub type Token = GenericToken<OvIpPlus2>;
            pub type IssueResponse = <OvIpPlus2 as UovParams>::Preimage;

            pub const VERSION: u8 = <$suite as Suite>::IHAT_VERSION;
            pub const ISSUE_REQUEST_BYTES: usize = suite::issue_request_bytes::<$suite>();
            pub const ISSUE_RESPONSE_BYTES: usize = suite::issue_response_bytes::<$suite>();
            pub const TOKEN_BYTES: usize = suite::token_bytes::<$suite>();
            pub const BEULLENS_PUBLIC_KEY_BYTES: usize = OvIpPlus2::BEULLENS_PUBLIC_KEY_BYTES;
            pub const BEULLENS_SECRET_KEY_BYTES: usize = OvIpPlus2::BEULLENS_SECRET_KEY_BYTES;

            pub const fn checked_redeem_request_bytes(num_anchors: usize) -> Option<usize> {
                suite::checked_redeem_request_bytes::<$suite>(num_anchors)
            }

            pub const fn redeem_request_bytes(num_anchors: usize) -> usize {
                suite::redeem_request_bytes::<$suite>(num_anchors)
            }

            pub fn issue_request(ctx_iss: &Context, rng: &mut (impl CryptoRng + ?Sized)) -> (PendingToken, Vec<u8>) {
                suite::issue_request::<$suite>(ctx_iss, rng)
            }

            pub fn issue_response(sk: &SecretKey, request: &[u8], ctx_iss: &Context) -> Result<IssueResponse, Error> {
                suite::issue_response::<$suite>(sk, request, ctx_iss)
            }

            pub fn finalize_issue(pending: &PendingToken, pk: &PublicKey, response: &[u8]) -> Result<Token, Error> {
                suite::finalize_issue::<$suite>(pending, pk, response)
            }

            pub fn redeem_request(
                token: &Token,
                config: &RedeemConfig,
                challenge_digest: &ChallengeDigest,
                show_index: ShowIndex,
                rng: &mut (impl CryptoRng + ?Sized),
            ) -> Result<Vec<u8>, Error> {
                suite::redeem_request::<$suite>(token, config, challenge_digest, show_index, rng)
            }

            pub fn parse_unverified_redeem_request(config: &RedeemConfig, request: &[u8]) -> Result<Nullifier, Error> {
                suite::parse_unverified_redeem_request::<$suite>(config, request)
            }

            pub fn finalize_redeem(
                config: &RedeemConfig,
                request: &[u8],
                challenge_digest: &ChallengeDigest,
            ) -> Result<Nullifier, Error> {
                suite::finalize_redeem::<$suite>(config, request, challenge_digest)
            }

            pub fn pending_token_from_bytes(bytes: &[u8], ctx_iss: &Context) -> Result<PendingToken, Error> {
                suite::pending_token_from_bytes::<$suite>(bytes, ctx_iss)
            }
        }
    };
}

define_ihat_ov_ip_plus_2_suite!(
    /// Hardened 128s VOLE-IHAT suite (`VERSION = 103`, `Em128s`, `ov-Ip+2`, binary-tree anchor selector, Rivain Configuration 2 CipherPoW).
    hardened_128s,
    Hardened128s
);
define_ihat_ov_ip_plus_2_suite!(
    /// Research v2 fast VOLE-IHAT suite (`VERSION = 111`, `Em128f`, `ov-Ip+2`, single-state degree-32 Keccak, CipherPoW `w + 6`).
    v2_fast,
    V2Fast
);
define_ihat_ov_ip_plus_2_suite!(
    /// Research v2 compact VOLE-IHAT suite (`VERSION = 113`, `Em128s`, `ov-Ip+2`, single-state degree-32 Keccak, CipherPoW `w + 6`).
    v2_compact,
    V2Compact
);
define_ihat_ov_ip_plus_2_suite!(
    /// Research v2 Mole10 VOLE-IHAT suite (`VERSION = 115`, `Em128Mole10`, `ov-Ip+2`, single-state degree-32 Keccak, CipherPoW `w + 6`).
    v2_mole10,
    V2Mole10
);
define_ihat_ov_ip_plus_2_suite!(
    /// Research v2 ultra VOLE-IHAT suite (`VERSION = 117`, `Em128Mole9`, `ov-Ip+2`, single-state degree-32 Keccak, CipherPoW `w + 6`).
    v2_ultra,
    V2Ultra
);

#[cfg(test)]
mod tests;
