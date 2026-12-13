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

//! Issuance of tokens with an initial credit.

use super::*;

const ISSUE_WIT_OFF_R: usize = 0;
const ISSUE_WIT_OFF_NF: usize = ISSUE_WIT_OFF_R + R_BYTES;
const ISSUE_WIT_OFF_STATES: usize = ISSUE_WIT_OFF_NF + NF_BYTES;
pub(super) const fn issue_witness_bytes<S: Suite>() -> usize {
    ISSUE_WIT_OFF_STATES + S::KECCAK_COMMITTED_BYTES
}
#[cfg(test)]
pub(super) const ISSUE_WITNESS_BYTES: usize = issue_witness_bytes::<DefaultV1>();
const ISSUE_COM_TO_WIT: InputMap =
    input_map(&[(COM_OFF_R, ISSUE_WIT_OFF_R, R_BYTES), (COM_OFF_NF, ISSUE_WIT_OFF_NF, NF_BYTES)]);

pub(super) struct IssueRelation<S: Suite = DefaultV1> {
    c: Commitment,
    t_init: Credits,
    ctx_iss: Context,
    _suite: PhantomData<S>,
}

impl<S: Suite> IssueRelation<S> {
    fn new(c: Commitment, t_init: Credits, ctx_iss: Context) -> Self {
        Self { c, t_init, ctx_iss, _suite: PhantomData }
    }
}

impl<S: Suite> Relation for IssueRelation<S> {
    type Params = S::Params;
    const DST: Dst = issue_proof_dst::<S>();
    // The witness starts with the 16-byte uniform commitment opening `r` that is never revealed
    // and is thus safe to reuse for this purpose.
    const REUSE_CRT_WITNESS: bool = true;
    const QS_DEGREE: usize = S::QS_DEGREE;
    const USE_CIPHERPOW: bool = S::USE_CIPHERPOW;
    const CIPHERPOW_EXTRA_Z: usize = S::CIPHERPOW_EXTRA_Z;

    fn witness_bytes(&self) -> usize {
        issue_witness_bytes::<S>()
    }

    fn hash_instance(&self, h: &mut Shake128) {
        h.update(&self.c).update(&self.t_init.to_le_bytes()).update(&self.ctx_iss);
    }

    fn constraints<Q: Qs>(&self, q: &mut Q, _chal2: &[u8; QS_CHALLENGE_BYTES]) {
        add_bit_constraints(q, 8 * issue_witness_bytes::<S>());
        let public = com_state_for::<S>(&[0; NF_BYTES], &self.ctx_iss, self.t_init, &[0; R_BYTES]);
        let input = qs_input(q, &public, &ISSUE_COM_TO_WIT);
        if S::QS_DEGREE == 32 {
            let out = qs_keccak_d32(q, &input, ISSUE_WIT_OFF_STATES, 8 * COMMITMENT_BYTES);
            add_output_constraints::<Q, OUTPUT_DEGREE_D32>(q, &out, &self.c);
        } else {
            let out = qs_keccak(q, &input, ISSUE_WIT_OFF_STATES, 8 * COMMITMENT_BYTES);
            add_output_constraints::<Q, OUTPUT_DEGREE>(q, &out, &self.c);
        }
    }
}

pub(super) fn encode_issue_witness_for<S: Suite>(
    nf: &Nullifier,
    ctx_iss: &Context,
    t_init: Credits,
    r: &Opening,
) -> Zeroizing<Vec<u8>> {
    let mut w = Zeroizing::new(vec![0u8; issue_witness_bytes::<S>()]);
    w[ISSUE_WIT_OFF_R..][..R_BYTES].copy_from_slice(r);
    w[ISSUE_WIT_OFF_NF..][..NF_BYTES].copy_from_slice(nf);
    let state = com_state_for::<S>(nf, ctx_iss, t_init, r);
    if S::QS_DEGREE == 32 {
        keccak800::encode_committed_states_d32(&mut w[ISSUE_WIT_OFF_STATES..], state);
    } else {
        keccak800::encode_committed_states(&mut w[ISSUE_WIT_OFF_STATES..], state);
    }
    w
}

#[cfg(test)]
pub(super) fn encode_issue_witness(
    nf: &Nullifier,
    ctx_iss: &Context,
    t_init: Credits,
    r: &Opening,
) -> Zeroizing<Vec<u8>> {
    encode_issue_witness_for::<DefaultV1>(nf, ctx_iss, t_init, r)
}

pub(super) const fn issue_proof_bytes<S: Suite>() -> usize {
    voleith::proof_bytes::<IssueRelation<S>>(issue_witness_bytes::<S>())
}

pub(super) const fn issue_request_bytes<S: Suite>() -> usize {
    COMMITMENT_BYTES + issue_proof_bytes::<S>()
}

pub(super) const ISSUE_PROOF_BYTES: usize = issue_proof_bytes::<DefaultV1>();
pub const ISSUE_REQUEST_BYTES: usize = issue_request_bytes::<DefaultV1>();
const _: () = assert!(ISSUE_PROOF_BYTES == 7000);

/// Generate an issue request for `t_init` credits and the issuance context. Returns the Client's
/// pending token and the request to send to the Issuer.
///
/// Returns [`Error::ZeroInitialCredit`] if `t_init` is 0.
pub fn issue_request(
    t_init: Credits,
    ctx_iss: &Context,
    rng: &mut (impl CryptoRng + ?Sized),
) -> Result<(PendingToken, Vec<u8>), Error> {
    issue_request_for::<DefaultV1>(t_init, ctx_iss, rng)
}

pub(super) fn issue_request_for<S: Suite>(
    t_init: Credits,
    ctx_iss: &Context,
    rng: &mut (impl CryptoRng + ?Sized),
) -> Result<(PendingToken, Vec<u8>), Error> {
    let mut seed = Zeroizing::new([0u8; SEED_BYTES]);
    rng.fill_bytes(&mut seed[..]);
    issue_request_with_seed_for::<S>(t_init, ctx_iss, &seed)
}

#[cfg(test)]
pub(super) fn issue_request_with_seed(
    t_init: Credits,
    ctx_iss: &Context,
    seed: &Seed,
) -> Result<(PendingToken, Vec<u8>), Error> {
    issue_request_with_seed_for::<DefaultV1>(t_init, ctx_iss, seed)
}

pub(super) fn issue_request_with_seed_for<S: Suite>(
    t_init: Credits,
    ctx_iss: &Context,
    seed: &Seed,
) -> Result<(PendingToken, Vec<u8>), Error> {
    if t_init == 0 {
        return Err(Error::ZeroInitialCredit);
    }
    let (nf, r, rho) = expand_seed(&issue_seed_dst::<S>(), seed);
    let c = commit_for::<S>(&nf, ctx_iss, t_init, &r);
    let w = encode_issue_witness_for::<S>(&nf, ctx_iss, t_init, &r);
    let proof = voleith::prove(&IssueRelation::<S>::new(c, t_init, *ctx_iss), &w, &rho);
    let mut req = Vec::with_capacity(issue_request_bytes::<S>());
    req.extend_from_slice(&c);
    req.extend_from_slice(&proof);
    Ok((PendingToken { nf, r, t_init, c }, req))
}

/// Respond to an issue request for `t_init` credits and the issuance context with the Issuer's
/// secret key.
///
/// Returns [`Error::ZeroInitialCredit`] if `t_init` is 0, [`Error::InvalidRequest`] if the request
/// has the wrong length or its proof doesn't verify for `t_init` and `ctx_iss`, and
/// [`Error::SigningFailed`] if signature derivation fails.
pub fn issue_response(
    sk: &SecretKey,
    request: &[u8],
    t_init: Credits,
    ctx_iss: &Context,
) -> Result<IssueResponse, Error> {
    issue_response_for::<DefaultV1>(sk, request, t_init, ctx_iss)
}

pub(super) fn issue_response_for<S: Suite>(
    sk: &GenericSecretKey<S::Uov>,
    request: &[u8],
    t_init: Credits,
    ctx_iss: &Context,
) -> Result<<S::Uov as UovParams>::Preimage, Error> {
    if t_init == 0 {
        return Err(Error::ZeroInitialCredit);
    }
    if request.len() != issue_request_bytes::<S>() {
        return Err(Error::InvalidRequest);
    }
    let c: Commitment = request[..COMMITMENT_BYTES].try_into().unwrap();
    if !voleith::verify(&IssueRelation::<S>::new(c, t_init, *ctx_iss), &request[COMMITMENT_BYTES..]) {
        return Err(Error::InvalidRequest);
    }
    sk.derive_preimage(&tag_for::<S>(&c, 0)).map_err(|_| Error::SigningFailed)
}

pub(super) fn finalize_issue_for<S: Suite>(
    pending: &PendingToken,
    pk: &GenericPublicKey<S::Uov>,
    response: &[u8],
) -> Result<GenericToken<S::Uov>, Error> {
    let Some(s) = S::Uov::preimage_from_slice(response) else {
        return Err(Error::InvalidResponse);
    };
    if pk.uov().eval(&s) != tag_for::<S>(&pending.c, 0) {
        return Err(Error::InvalidResponse);
    }
    Ok(GenericToken { nf: pending.nf, t: pending.t_init, r: pending.r, x: 0, s })
}

impl PendingToken {
    /// Finalize issuance with the Issuer's public key.
    ///
    /// Returns [`Error::InvalidResponse`] if `response` has the wrong length or isn't a valid
    /// signature of the Client's commitment under `pk`. The pending token is left intact so the
    /// caller can retry with a valid response.
    pub fn finalize_issue(&self, pk: &PublicKey, response: &[u8]) -> Result<Token, Error> {
        finalize_issue_for::<DefaultV1>(self, pk, response)
    }
}
