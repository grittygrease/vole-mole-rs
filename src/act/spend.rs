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

//! Spending credit from a token, and issuance of the token for the change.

use subtle::ConstantTimeEq;

use super::*;
use subtle::Choice;

const SPEND_WIT_OFF_R: usize = 0;
const SPEND_WIT_OFF_T: usize = SPEND_WIT_OFF_R + R_BYTES;
const SPEND_WIT_OFF_X: usize = SPEND_WIT_OFF_T + CREDIT_BYTES;
const SPEND_WIT_OFF_C: usize = SPEND_WIT_OFF_X + CREDIT_BYTES;
const SPEND_WIT_OFF_NF_NEXT: usize = SPEND_WIT_OFF_C + COMMITMENT_BYTES;
const SPEND_WIT_OFF_T_NEXT: usize = SPEND_WIT_OFF_NF_NEXT + NF_BYTES;
const SPEND_WIT_OFF_R_NEXT: usize = SPEND_WIT_OFF_T_NEXT + CREDIT_BYTES;
const SPEND_WIT_OFF_S: usize = SPEND_WIT_OFF_R_NEXT + R_BYTES;
pub(crate) const fn spend_wit_off_k1<S: Suite>() -> usize {
    SPEND_WIT_OFF_S + S::Uov::N
}

pub(crate) const fn carry_bytes<S: Suite>() -> usize {
    if S::USE_DEGREE9_GADGETS { 1 } else { CREDIT_BYTES }
}
pub(crate) const fn spend_wit_off_k2<S: Suite>() -> usize {
    spend_wit_off_k1::<S>() + carry_bytes::<S>()
}
const fn spend_wit_off_com_states<S: Suite>() -> usize {
    spend_wit_off_k2::<S>() + carry_bytes::<S>()
}
const fn spend_wit_off_tag_states<S: Suite>() -> usize {
    spend_wit_off_com_states::<S>() + S::KECCAK_COMMITTED_BYTES
}
const fn spend_wit_off_com_next_states<S: Suite>() -> usize {
    spend_wit_off_tag_states::<S>() + S::KECCAK_COMMITTED_BYTES
}
pub(crate) const fn spend_witness_bytes<S: Suite>() -> usize {
    spend_wit_off_com_next_states::<S>() + S::KECCAK_COMMITTED_BYTES
}
#[cfg(test)]
pub(super) const SPEND_WITNESS_BYTES: usize = spend_witness_bytes::<DefaultV1>();

const SPEND_COM_TO_WIT: InputMap =
    input_map(&[(COM_OFF_R, SPEND_WIT_OFF_R, R_BYTES), (COM_OFF_T, SPEND_WIT_OFF_T, CREDIT_BYTES)]);
const SPEND_TAG_TO_WIT: InputMap =
    input_map(&[(TAG_OFF_C, SPEND_WIT_OFF_C, COMMITMENT_BYTES), (TAG_OFF_X, SPEND_WIT_OFF_X, CREDIT_BYTES)]);
const SPEND_COM_NEXT_TO_WIT: InputMap = input_map(&[
    (COM_OFF_NF, SPEND_WIT_OFF_NF_NEXT, NF_BYTES),
    (COM_OFF_T, SPEND_WIT_OFF_T_NEXT, CREDIT_BYTES),
    (COM_OFF_R, SPEND_WIT_OFF_R_NEXT, R_BYTES),
]);

/// The carries k_1..k_64 of a + b, with k_(i+1) at bit i.
fn carries(a: u64, b: u64) -> u64 {
    let (mut k, mut out) = (0u64, 0u64);
    for i in 0..CREDIT_BITS {
        let (ai, bi) = ((a >> i) & 1, (b >> i) & 1);
        k = (ai & bi) | (ai & k) | (bi & k);
        out |= k << i;
    }
    out
}

/// Ripple-carry adder over committed bits, with carries from the witness. Returns 65 sum bits.
fn add_credits<Q: Qs>(
    q: &mut Q,
    a: impl Fn(&Q, usize) -> Q::Bit<1>,
    b: impl Fn(&Q, usize) -> Q::Bit<1>,
    wit_off_carries: usize,
) -> Vec<Q::Bit<1>> {
    let mut sum = Vec::with_capacity(CREDIT_BITS + 1);
    let mut k = q.bit_const::<1>(false);
    for i in 0..CREDIT_BITS {
        let (ai, bi) = (a(q, i), b(q, i));
        sum.push(q.bit_add(&q.bit_add(&ai, &bi), &k));
        let next = q.witness_bit(8 * wit_off_carries + i);
        let ab = q.bit_mul::<1, 1, 2>(&ai, &bi);
        let ak = q.bit_mul::<1, 1, 2>(&ai, &k);
        let bk = q.bit_mul::<1, 1, 2>(&bi, &k);
        let maj = q.bit_add(&q.bit_add(&ab, &ak), &bk);
        let x = q.bit_add(&maj, &q.bit_lift::<1, 2>(&next));
        let v = q.bit_to_val(&x);
        q.add_constraint::<2>(&v);
        k = next;
    }
    sum.push(k);
    sum
}

/// Byte-boundary carries (k_8, k_16, ..., k_64) packed into 1 byte for the 8-bit CLA gadget.
pub(crate) fn block_carries(a: u64, b: u64) -> u8 {
    let all = carries(a, b);
    let mut out = 0u8;
    for blk in 0..8 {
        out |= (((all >> (8 * blk + 7)) & 1) as u8) << blk;
    }
    out
}

/// One step of an 8-bit carry-lookahead block: `sum = p ^ c`, `c_next = g ^ (p * c)`.
#[inline(always)]
fn cla_step<Q: Qs, const D: usize, const E: usize>(
    q: &Q,
    ai: &Q::Bit<1>,
    bi: &Q::Bit<1>,
    c: &Q::Bit<D>,
) -> (Q::Bit<8>, Q::Bit<E>) {
    let p = q.bit_add(ai, bi);
    let g = q.bit_mul::<1, 1, 2>(ai, bi);
    let s_d = q.bit_add(&q.bit_lift::<1, D>(&p), c);
    let s8 = q.bit_lift::<D, 8>(&s_d);
    let pc = q.bit_mul::<1, D, E>(&p, c);
    let c_next = q.bit_add(&q.bit_lift::<2, E>(&g), &pc);
    (s8, c_next)
}

/// 8-bit carry-lookahead adder (1 carry byte instead of 8, exact QuickSilver degree <= 9).
/// Commits `(k_8, k_16, ..., k_64)` in 1 witness byte and returns all 65 sum bits (including `k_64`).
pub(crate) fn add_credits_cla<Q: Qs>(
    q: &mut Q,
    a: impl Fn(&Q, usize) -> Q::Bit<1>,
    b: impl Fn(&Q, usize) -> Q::Bit<1>,
    wit_off_carries: usize,
) -> Vec<Q::Bit<8>> {
    let mut sum = Vec::with_capacity(CREDIT_BITS + 1);
    let mut cin = q.bit_const::<1>(false);
    for blk in 0..8 {
        let base = 8 * blk;
        let (s0, c1) = cla_step::<Q, 1, 2>(q, &a(q, base), &b(q, base), &cin);
        let (s1, c2) = cla_step::<Q, 2, 3>(q, &a(q, base + 1), &b(q, base + 1), &c1);
        let (s2, c3) = cla_step::<Q, 3, 4>(q, &a(q, base + 2), &b(q, base + 2), &c2);
        let (s3, c4) = cla_step::<Q, 4, 5>(q, &a(q, base + 3), &b(q, base + 3), &c3);
        let (s4, c5) = cla_step::<Q, 5, 6>(q, &a(q, base + 4), &b(q, base + 4), &c4);
        let (s5, c6) = cla_step::<Q, 6, 7>(q, &a(q, base + 5), &b(q, base + 5), &c5);
        let (s6, c7) = cla_step::<Q, 7, 8>(q, &a(q, base + 6), &b(q, base + 6), &c6);
        let (s7, c8) = cla_step::<Q, 8, 9>(q, &a(q, base + 7), &b(q, base + 7), &c7);
        sum.extend_from_slice(&[s0, s1, s2, s3, s4, s5, s6, s7]);
        let k_out = q.witness_bit(8 * wit_off_carries + blk);
        let diff = q.bit_add(&c8, &q.bit_lift::<1, 9>(&k_out));
        let v = q.bit_to_val(&diff);
        q.add_constraint::<9>(&v);
        cin = k_out;
    }
    sum.push(q.bit_lift::<1, 8>(&cin));
    sum
}

pub(crate) struct SpendRelation<'a, S: Suite = DefaultV1> {
    pub(crate) pk: &'a uov::PublicKey<S::Uov>,
    pub(crate) nf: Nullifier,
    pub(crate) d: Credits,
    pub(crate) c_next: Commitment,
    pub(crate) ctx_iss: Context,
    pub(crate) challenge_digest: ChallengeDigest,
    pub(crate) _suite: PhantomData<S>,
}

impl<S: Suite> Relation for SpendRelation<'_, S> {
    type Params = S::Params;
    const DST: Dst = spend_proof_dst::<S>();
    // The witness starts with the 16-byte uniform commitment opening `r` that is never revealed
    // and is thus safe to reuse for this purpose.
    const REUSE_CRT_WITNESS: bool = true;
    const QS_DEGREE: usize = S::QS_DEGREE;
    const USE_CIPHERPOW: bool = S::USE_CIPHERPOW;
    const CIPHERPOW_EXTRA_Z: usize = S::CIPHERPOW_EXTRA_Z;

    fn witness_bytes(&self) -> usize {
        spend_witness_bytes::<S>()
    }

    fn hash_instance(&self, h: &mut Shake128) {
        h.update(self.pk.digest())
            .update(&self.nf)
            .update(&self.d.to_le_bytes())
            .update(&self.c_next)
            .update(&self.ctx_iss)
            .update(&self.challenge_digest);
    }

    fn constraints<Q: Qs>(&self, q: &mut Q, chal2: &[u8; QS_CHALLENGE_BYTES]) {
        add_bit_constraints(q, 8 * spend_witness_bytes::<S>());

        let wit = |off: usize| move |q: &Q, i: usize| q.witness_bit(8 * off + i);
        let d = self.d;
        if S::USE_DEGREE9_GADGETS {
            let sum1 = add_credits_cla(q, wit(SPEND_WIT_OFF_T), wit(SPEND_WIT_OFF_X), spend_wit_off_k1::<S>());
            let sum2 = add_credits_cla(
                q,
                wit(SPEND_WIT_OFF_T_NEXT),
                move |q: &Q, i| q.bit_const::<1>((d >> i) & 1 == 1),
                spend_wit_off_k2::<S>(),
            );
            for (a, b) in sum1.iter().zip(&sum2) {
                let v = q.bit_to_val(&q.bit_add(a, b));
                q.add_constraint::<8>(&v);
            }
        } else {
            let sum1 = add_credits(q, wit(SPEND_WIT_OFF_T), wit(SPEND_WIT_OFF_X), spend_wit_off_k1::<S>());
            let sum2 = add_credits(
                q,
                wit(SPEND_WIT_OFF_T_NEXT),
                move |q: &Q, i| q.bit_const::<1>((d >> i) & 1 == 1),
                spend_wit_off_k2::<S>(),
            );
            for (a, b) in sum1.iter().zip(&sum2) {
                let v = q.bit_to_val(&q.bit_add(a, b));
                q.add_constraint::<1>(&v);
            }
        }

        if S::QS_DEGREE == 32 {
            constrain_spend_circuit::<S, Q, OUTPUT_DEGREE_D32>(self, q, chal2, qs_keccak_d32);
        } else {
            constrain_spend_circuit::<S, Q, OUTPUT_DEGREE>(self, q, chal2, qs_keccak);
        }
    }
}

fn constrain_spend_circuit<S: Suite, Q: Qs, const OUT_D: usize>(
    rel: &SpendRelation<'_, S>,
    q: &mut Q,
    chal2: &[u8; QS_CHALLENGE_BYTES],
    run_keccak: impl Fn(&mut Q, &[Q::Bit<1>], usize, usize) -> Vec<Q::Bit<OUT_D>>,
) {
    // V1: Com() and Tag().
    let public = com_state_for::<S>(&rel.nf, &rel.ctx_iss, 0, &[0; R_BYTES]);
    let input = qs_input(q, &public, &SPEND_COM_TO_WIT);
    let com_out = run_keccak(q, &input, spend_wit_off_com_states::<S>(), 8 * COMMITMENT_BYTES);
    for (i, o) in com_out.iter().enumerate() {
        let ci = q.witness_bit(8 * SPEND_WIT_OFF_C + i);
        let x = q.bit_add(o, &q.bit_lift::<1, OUT_D>(&ci));
        let v = q.bit_to_val(&x);
        q.add_constraint::<OUT_D>(&v);
    }

    let input = qs_input(q, &tag_state_for::<S>(&[0; COMMITMENT_BYTES], 0), &SPEND_TAG_TO_WIT);
    let tag_out = run_keccak(q, &input, spend_wit_off_tag_states::<S>(), 8 * M);

    let l = Combination::new(chal2, &spend_combine_dst::<S>());
    let s: [Q::Val<1>; uov::MAX_N] = core::array::from_fn(|i| {
        if i < S::Uov::N { q.witness_byte(SPEND_WIT_OFF_S + i) } else { q.val_const::<1>(Block::ZERO) }
    });
    let lp = qs_eval_combined_public_map::<Q, S::Uov>(q, rel.pk, &s[..S::Uov::N], SPEND_WIT_OFF_S, &l);
    let mut ly = q.val_const::<OUT_D>(Block::ZERO);
    for k in 0..M {
        let byte = qs_byte::<Q, OUT_D>(q, &tag_out, k);
        ly = q.val_add(&ly, &q.val_scale(l.coeff(k), &byte));
    }
    let x = q.val_add(&ly, &q.val_lift::<2, OUT_D>(&lp));
    q.add_constraint::<OUT_D>(&x);

    // V2: Com() of the updated state.
    let public = com_state_for::<S>(&[0; NF_BYTES], &rel.ctx_iss, 0, &[0; R_BYTES]);
    let input = qs_input(q, &public, &SPEND_COM_NEXT_TO_WIT);
    let out = run_keccak(q, &input, spend_wit_off_com_next_states::<S>(), 8 * COMMITMENT_BYTES);
    add_output_constraints::<Q, OUT_D>(q, &out, &rel.c_next);
}

#[derive(Zeroize, ZeroizeOnDrop)]
pub(crate) struct SpendState<U: UovParams = OvIp> {
    pub(crate) nf: Nullifier,
    pub(crate) t: Credits,
    pub(crate) r: Opening,
    pub(crate) x: Credits,
    pub(crate) s: U::Preimage,
    pub(crate) nf_next: Nullifier,
    pub(crate) t_next: Credits,
    pub(crate) r_next: Opening,
}

pub(crate) fn encode_spend_witness_for<S: Suite>(
    st: &SpendState<S::Uov>,
    d: Credits,
    ctx_iss: &Context,
) -> Zeroizing<Vec<u8>> {
    let mut w = Zeroizing::new(vec![0u8; spend_witness_bytes::<S>()]);
    let mut put = |off: usize, b: &[u8]| w[off..off + b.len()].copy_from_slice(b);
    let com_in = com_state_for::<S>(&st.nf, ctx_iss, st.t, &st.r);
    let c: Commitment = keccak800::keccak_p800(com_in)[..COMMITMENT_BYTES].try_into().unwrap();
    put(SPEND_WIT_OFF_R, &st.r);
    put(SPEND_WIT_OFF_T, &st.t.to_le_bytes());
    put(SPEND_WIT_OFF_X, &st.x.to_le_bytes());
    put(SPEND_WIT_OFF_C, &c);
    put(SPEND_WIT_OFF_NF_NEXT, &st.nf_next);
    put(SPEND_WIT_OFF_T_NEXT, &st.t_next.to_le_bytes());
    put(SPEND_WIT_OFF_R_NEXT, &st.r_next);
    put(SPEND_WIT_OFF_S, st.s.as_ref());
    if S::USE_DEGREE9_GADGETS {
        put(spend_wit_off_k1::<S>(), &[block_carries(st.t, st.x)]);
        put(spend_wit_off_k2::<S>(), &[block_carries(st.t_next, d)]);
    } else {
        put(spend_wit_off_k1::<S>(), &carries(st.t, st.x).to_le_bytes());
        put(spend_wit_off_k2::<S>(), &carries(st.t_next, d).to_le_bytes());
    }
    let tag_in = tag_state_for::<S>(&c, st.x);
    let next_in = com_state_for::<S>(&st.nf_next, ctx_iss, st.t_next, &st.r_next);
    if S::QS_DEGREE == 32 {
        keccak800::encode_committed_states_d32(&mut w[spend_wit_off_com_states::<S>()..], com_in);
        keccak800::encode_committed_states_d32(&mut w[spend_wit_off_tag_states::<S>()..], tag_in);
        keccak800::encode_committed_states_d32(&mut w[spend_wit_off_com_next_states::<S>()..], next_in);
    } else {
        keccak800::encode_committed_states(&mut w[spend_wit_off_com_states::<S>()..], com_in);
        keccak800::encode_committed_states(&mut w[spend_wit_off_tag_states::<S>()..], tag_in);
        keccak800::encode_committed_states(&mut w[spend_wit_off_com_next_states::<S>()..], next_in);
    }
    w
}

#[cfg(test)]
pub(super) fn encode_spend_witness(st: &SpendState, d: Credits, ctx_iss: &Context) -> Zeroizing<Vec<u8>> {
    encode_spend_witness_for::<DefaultV1>(st, d, ctx_iss)
}

pub(super) const fn spend_proof_bytes<S: Suite>() -> usize {
    voleith::proof_bytes::<SpendRelation<S>>(spend_witness_bytes::<S>())
}

pub(super) const fn spend_request_bytes<S: Suite>() -> usize {
    NF_BYTES + CREDIT_BYTES + COMMITMENT_BYTES + spend_proof_bytes::<S>()
}

pub(super) const SPEND_PROOF_BYTES: usize = spend_proof_bytes::<DefaultV1>();
pub const SPEND_REQUEST_BYTES: usize = spend_request_bytes::<DefaultV1>();
pub const SPEND_RESPONSE_BYTES: usize = CREDIT_BYTES + N;
const _: () = assert!(SPEND_PROOF_BYTES == 17319);
const _: () = assert!(spend_proof_bytes::<Hardened128f>() == 17319 - 238);

const REQ_OFF_D: usize = NF_BYTES;
const REQ_OFF_C_NEXT: usize = REQ_OFF_D + CREDIT_BYTES;
const REQ_OFF_PROOF: usize = REQ_OFF_C_NEXT + COMMITMENT_BYTES;

impl Token {
    /// Generate a request to spend `d` of the token's credits, where the token was issued by the
    /// Issuer with public key `pk` for the issuance context. `challenge_digest` binds the
    /// challenge that triggered the spend to the proof; [`spend_response`] must be called with
    /// the same digest. Returns the pending spend and the request to send to the Issuer.
    ///
    /// The request reveals the token's nullifier, so once a request has been sent the token must
    /// not be used for another spend request; doing so links the requests and will be rejected
    /// by the Issuer as a double spend. Keep the token only as long as needed to retry sending
    /// the same request.
    ///
    /// Note that `d == 0` is permitted by the spend circuit (a zero-credit spend refreshes the
    /// token and folds any pending refund into its credit balance); Issuers that do not wish to
    /// allow zero-credit spends must reject `d == 0`.
    ///
    /// Returns:
    /// - [`Error::WrongIssuer`] if the token wasn't issued by `pk` for `ctx_iss`,
    /// - [`Error::InsufficientBalance`] if `d` exceeds `credit() + refund()`,
    /// - [`Error::ChangeOverflow`] if `credit() + refund() - d` exceeds [`Credits::MAX`].
    pub fn spend_request(
        &self,
        pk: &PublicKey,
        d: Credits,
        ctx_iss: &Context,
        challenge_digest: &ChallengeDigest,
        rng: &mut (impl CryptoRng + ?Sized),
    ) -> Result<(PendingSpend, Vec<u8>), Error> {
        spend_request_for::<DefaultV1>(self, pk, d, ctx_iss, challenge_digest, rng)
    }

    #[cfg(test)]
    pub(super) fn spend_request_with_seed(
        &self,
        pk: &PublicKey,
        d: Credits,
        ctx_iss: &Context,
        challenge_digest: &ChallengeDigest,
        seed: &Seed,
    ) -> Result<(PendingSpend, Vec<u8>), Error> {
        spend_request_with_seed_for::<DefaultV1>(self, pk, d, ctx_iss, challenge_digest, seed)
    }
}

pub(super) fn spend_request_for<S: Suite>(
    token: &GenericToken<S::Uov>,
    pk: &GenericPublicKey<S::Uov>,
    d: Credits,
    ctx_iss: &Context,
    challenge_digest: &ChallengeDigest,
    rng: &mut (impl CryptoRng + ?Sized),
) -> Result<(PendingSpend, Vec<u8>), Error> {
    let mut seed = Zeroizing::new([0u8; SEED_BYTES]);
    rng.fill_bytes(&mut seed[..]);
    spend_request_with_seed_for::<S>(token, pk, d, ctx_iss, challenge_digest, &seed)
}

pub(super) fn spend_request_with_seed_for<S: Suite>(
    token: &GenericToken<S::Uov>,
    pk: &GenericPublicKey<S::Uov>,
    d: Credits,
    ctx_iss: &Context,
    challenge_digest: &ChallengeDigest,
    seed: &Seed,
) -> Result<(PendingSpend, Vec<u8>), Error> {
    if !bool::from(
        pk.uov().eval(&token.s).ct_eq(&tag_for::<S>(&commit_for::<S>(&token.nf, ctx_iss, token.t, &token.r), token.x)),
    ) {
        return Err(Error::WrongIssuer);
    }
    let (lo, carry) = token.t.overflowing_add(token.x);
    let (t_next, borrow) = lo.overflowing_sub(d);
    let carry = Choice::from(u8::from(carry));
    let borrow = Choice::from(u8::from(borrow));
    if bool::from(carry ^ borrow) {
        return Err(if bool::from(carry) { Error::ChangeOverflow } else { Error::InsufficientBalance });
    }

    let (nf_next, r_next, rho) = expand_seed(&spend_seed_dst::<S>(), seed);
    let c_next = commit_for::<S>(&nf_next, ctx_iss, t_next, &r_next);
    let st =
        SpendState::<S::Uov> { nf: token.nf, t: token.t, r: token.r, x: token.x, s: token.s, nf_next, t_next, r_next };
    let w = encode_spend_witness_for::<S>(&st, d, ctx_iss);
    let rel = SpendRelation::<S> {
        pk: pk.uov(),
        nf: token.nf,
        d,
        c_next,
        ctx_iss: *ctx_iss,
        challenge_digest: *challenge_digest,
        _suite: PhantomData,
    };
    let proof = voleith::prove(&rel, &w, &rho);

    let mut req = Vec::with_capacity(spend_request_bytes::<S>());
    req.extend_from_slice(&token.nf);
    req.extend_from_slice(&d.to_le_bytes());
    req.extend_from_slice(&c_next);
    req.extend_from_slice(&proof);
    Ok((PendingSpend { nf: nf_next, t: t_next, r: r_next, c: c_next }, req))
}

/// Parse the unverified nullifier and spend amount `(nf, d)` from a spend request without running
/// proof verification.
///
/// This lets an Issuer check that `d` matches the expected price (including rejecting `d == 0`,
/// which otherwise satisfies the spend circuit) and do a read-only lookup in its spent-nullifier
/// store before paying for VOLEitH verification and UOV signing in [`spend_response`].
///
/// **Warning:** This function does not verify the spend proof. Reading the spent-nullifier store
/// before verification is OK, but wait to write/record the nullifier until [`spend_response`]
/// succeeds. Writing before verification lets unauthenticated requests DoS the double-spend store
/// or poison valid nullifiers.
///
/// Returns [`Error::InvalidRequest`] if `request.len() != SPEND_REQUEST_BYTES`.
pub fn parse_unverified_spend_request(request: &[u8]) -> Result<(Nullifier, Credits), Error> {
    parse_unverified_spend_request_for::<DefaultV1>(request)
}

pub(super) fn parse_unverified_spend_request_for<S: Suite>(request: &[u8]) -> Result<(Nullifier, Credits), Error> {
    if request.len() != spend_request_bytes::<S>() {
        return Err(Error::InvalidRequest);
    }
    let nf: Nullifier = request[..NF_BYTES].try_into().unwrap();
    let d = u64::from_le_bytes(request[REQ_OFF_D..REQ_OFF_C_NEXT].try_into().unwrap());
    Ok((nf, d))
}

/// Respond to a spend request with the Issuer's secret key: verify the spend proof for the
/// corresponding public key, issuance context, and challenge digest, and sign the updated state
/// with the given refund. Returns the response, the nullifier of the spent token, and the number
/// of credits spent.
///
/// Returns [`Error::InvalidRequest`] if the request has the wrong length or its proof doesn't
/// verify (including if `ctx_iss` or `challenge_digest` doesn't match), and
/// [`Error::SigningFailed`] if signature derivation fails.
///
/// Note that `d == 0` satisfies the spend circuit; callers must enforce `d > 0` or
/// `d == expected_price` as required by the application. Call [`parse_unverified_spend_request`]
/// beforehand to check `d` and reject already-spent nullifiers before verifying the proof.
///
/// It's the caller's responsibility to check that the number of credits spent is what it expects,
/// to record the nullifier of every token spent under this key and issuance context, and to reject
/// a request whose nullifier it has already recorded. Records must be kept for as long as tokens
/// for this key and issuance context are accepted.
pub fn spend_response(
    sk: &SecretKey,
    request: &[u8],
    ctx_iss: &Context,
    challenge_digest: &ChallengeDigest,
    refund: Credits,
) -> Result<SpendResponseResult, Error> {
    spend_response_for::<DefaultV1>(sk, request, ctx_iss, challenge_digest, refund)
}

pub(super) fn spend_response_for<S: Suite>(
    sk: &GenericSecretKey<S::Uov>,
    request: &[u8],
    ctx_iss: &Context,
    challenge_digest: &ChallengeDigest,
    refund: Credits,
) -> Result<GenericSpendResponseResult<S::Uov>, Error> {
    let (nf, d) = parse_unverified_spend_request_for::<S>(request)?;
    let c_next: Commitment = request[REQ_OFF_C_NEXT..REQ_OFF_PROOF].try_into().unwrap();
    let rel = SpendRelation::<S> {
        pk: sk.public_key().uov(),
        nf,
        d,
        c_next,
        ctx_iss: *ctx_iss,
        challenge_digest: *challenge_digest,
        _suite: PhantomData,
    };
    if !voleith::verify(&rel, &request[REQ_OFF_PROOF..]) {
        return Err(Error::InvalidRequest);
    }
    let s = sk.derive_preimage(&tag_for::<S>(&c_next, refund)).map_err(|_| Error::SigningFailed)?;
    let mut response = S::Uov::zero_act_spend_response();
    let dst = response.as_mut();
    dst[..CREDIT_BYTES].copy_from_slice(&refund.to_le_bytes());
    dst[CREDIT_BYTES..].copy_from_slice(s.as_ref());
    Ok(GenericSpendResponseResult { response, nf, d })
}

pub(super) fn finalize_spend_for<S: Suite>(
    pending: &PendingSpend,
    pk: &GenericPublicKey<S::Uov>,
    response: &[u8],
) -> Result<GenericToken<S::Uov>, Error> {
    if response.len() != S::Uov::ACT_SPEND_RESPONSE_BYTES {
        return Err(Error::InvalidResponse);
    }
    let x = u64::from_le_bytes(response[..CREDIT_BYTES].try_into().unwrap());
    let s = S::Uov::preimage_from_slice(&response[CREDIT_BYTES..]).ok_or(Error::InvalidResponse)?;
    if pk.uov().eval(&s) != tag_for::<S>(&pending.c, x) {
        return Err(Error::InvalidResponse);
    }
    Ok(GenericToken { nf: pending.nf, t: pending.t, r: pending.r, x, s })
}

impl PendingSpend {
    /// Finalize the spend with the Issuer's public key.
    ///
    /// Returns [`Error::InvalidResponse`] if `response` has the wrong length or isn't a valid
    /// signature of the updated state and the refund under `pk`. The pending spend is left intact
    /// so the caller can retry with a valid response.
    pub fn finalize_spend(&self, pk: &PublicKey, response: &[u8]) -> Result<Token, Error> {
        finalize_spend_for::<DefaultV1>(self, pk, response)
    }
}
