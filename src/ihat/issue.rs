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

//! Token issuance.

use super::*;

const ISSUE_WIT_OFF_R: usize = 0;
const ISSUE_WIT_OFF_NF_KEY: usize = ISSUE_WIT_OFF_R + R_BYTES;
const ISSUE_WIT_OFF_STATES: usize = ISSUE_WIT_OFF_NF_KEY + NF_KEY_BYTES;
pub(super) const fn issue_witness_bytes<S: Suite>() -> usize {
    ISSUE_WIT_OFF_STATES + S::KECCAK_COMMITTED_BYTES
}
#[cfg(test)]
pub(super) const ISSUE_WITNESS_BYTES: usize = issue_witness_bytes::<DefaultV1>();
const COM_TO_WIT: InputMap =
    input_map(&[(COM_OFF_R, ISSUE_WIT_OFF_R, R_BYTES), (COM_OFF_NF_KEY, ISSUE_WIT_OFF_NF_KEY, NF_KEY_BYTES)]);

pub(super) struct IssueRelation<S: Suite = DefaultV1> {
    t: Commitment,
    ctx_iss: Context,
    _suite: PhantomData<S>,
}

impl<S: Suite> IssueRelation<S> {
    fn new(t: Commitment, ctx_iss: Context) -> Self {
        Self { t, ctx_iss, _suite: PhantomData }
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
        h.update(&self.t).update(&self.ctx_iss);
    }

    fn constraints<Q: Qs>(&self, q: &mut Q, _chal2: &[u8; QS_CHALLENGE_BYTES]) {
        add_bit_constraints(q, 8 * issue_witness_bytes::<S>());
        let public = com_state_for::<S>(&[0; NF_KEY_BYTES], &self.ctx_iss, &[0; R_BYTES]);
        let input = qs_input(q, &public, &COM_TO_WIT);
        if S::QS_DEGREE == 32 {
            let out = qs_keccak_d32(q, &input, ISSUE_WIT_OFF_STATES, 8 * M);
            add_output_constraints::<Q, OUTPUT_DEGREE_D32>(q, &out, &self.t);
        } else {
            let out = qs_keccak(q, &input, ISSUE_WIT_OFF_STATES, 8 * M);
            add_output_constraints::<Q, OUTPUT_DEGREE>(q, &out, &self.t);
        }
    }
}

pub(super) fn encode_issue_witness_for<S: Suite>(nf_key: &NfKey, ctx_iss: &Context, r: &Opening) -> Zeroizing<Vec<u8>> {
    let mut w = Zeroizing::new(vec![0u8; issue_witness_bytes::<S>()]);
    w[ISSUE_WIT_OFF_R..][..R_BYTES].copy_from_slice(r);
    w[ISSUE_WIT_OFF_NF_KEY..][..NF_KEY_BYTES].copy_from_slice(nf_key);
    let state = com_state_for::<S>(nf_key, ctx_iss, r);
    if S::QS_DEGREE == 32 {
        keccak800::encode_committed_states_d32(&mut w[ISSUE_WIT_OFF_STATES..], state);
    } else {
        keccak800::encode_committed_states(&mut w[ISSUE_WIT_OFF_STATES..], state);
    }
    w
}

#[cfg(test)]
pub(super) fn encode_issue_witness(nf_key: &NfKey, ctx_iss: &Context, r: &Opening) -> Zeroizing<Vec<u8>> {
    encode_issue_witness_for::<DefaultV1>(nf_key, ctx_iss, r)
}

pub(super) const fn issue_proof_bytes<S: Suite>() -> usize {
    voleith::proof_bytes::<IssueRelation<S>>(issue_witness_bytes::<S>())
}

pub(super) const fn issue_request_bytes<S: Suite>() -> usize {
    M + issue_proof_bytes::<S>()
}

pub(super) const ISSUE_PROOF_BYTES: usize = issue_proof_bytes::<DefaultV1>();
pub const ISSUE_REQUEST_BYTES: usize = issue_request_bytes::<DefaultV1>();
const _: () = assert!(ISSUE_PROOF_BYTES == 6864);

/// Generate an issue request for the issuance context. Returns the Client's pending token and the
/// request to send to the Anchor.
pub fn issue_request(ctx_iss: &Context, rng: &mut (impl CryptoRng + ?Sized)) -> (PendingToken, Vec<u8>) {
    issue_request_for::<DefaultV1>(ctx_iss, rng)
}

pub(super) fn issue_request_for<S: Suite>(
    ctx_iss: &Context,
    rng: &mut (impl CryptoRng + ?Sized),
) -> (PendingToken, Vec<u8>) {
    let mut seed = Zeroizing::new([0u8; SEED_BYTES]);
    rng.fill_bytes(&mut seed[..]);
    issue_request_with_seed_for::<S>(ctx_iss, &seed)
}

#[cfg(test)]
pub(super) fn issue_request_with_seed(ctx_iss: &Context, seed: &Seed) -> (PendingToken, Vec<u8>) {
    issue_request_with_seed_for::<DefaultV1>(ctx_iss, seed)
}

pub(super) fn issue_request_with_seed_for<S: Suite>(ctx_iss: &Context, seed: &Seed) -> (PendingToken, Vec<u8>) {
    let mut x = xof(&issue_seed_dst::<S>(), seed);
    let mut nf_key = [0u8; NF_KEY_BYTES];
    let mut r = [0u8; R_BYTES];
    let mut rho = [0u8; PROVE_SEED_BYTES];
    x.squeeze(&mut nf_key);
    x.squeeze(&mut r);
    x.squeeze(&mut rho);

    let t = commit_for::<S>(&nf_key, ctx_iss, &r);
    let w = encode_issue_witness_for::<S>(&nf_key, ctx_iss, &r);
    let proof = voleith::prove(&IssueRelation::<S>::new(t, *ctx_iss), &w, &rho);
    let mut req = Vec::with_capacity(issue_request_bytes::<S>());
    req.extend_from_slice(&t);
    req.extend_from_slice(&proof);
    (PendingToken { nf_key, r, t }, req)
}

/// Respond to an issue request for the issuance context with the Anchor's secret key.
///
/// Returns [`Error::InvalidRequest`] if the request has the wrong length or its proof doesn't
/// verify for `ctx_iss`, and [`Error::SigningFailed`] if signature derivation fails.
pub fn issue_response(sk: &SecretKey, request: &[u8], ctx_iss: &Context) -> Result<IssueResponse, Error> {
    issue_response_for::<DefaultV1>(sk, request, ctx_iss)
}

pub(super) fn issue_response_for<S: Suite>(
    sk: &GenericSecretKey<S::Uov>,
    request: &[u8],
    ctx_iss: &Context,
) -> Result<<S::Uov as UovParams>::Preimage, Error> {
    if request.len() != issue_request_bytes::<S>() {
        return Err(Error::InvalidRequest);
    }
    let t: Commitment = request[..M].try_into().unwrap();
    if !voleith::verify(&IssueRelation::<S>::new(t, *ctx_iss), &request[M..]) {
        return Err(Error::InvalidRequest);
    }
    sk.derive_preimage(&t).map_err(|_| Error::SigningFailed)
}

pub(super) fn finalize_issue_for<S: Suite>(
    pending: &PendingToken,
    pk: &GenericPublicKey<S::Uov>,
    response: &[u8],
) -> Result<GenericToken<S::Uov>, Error> {
    let Some(s) = S::Uov::preimage_from_slice(response) else {
        return Err(Error::InvalidResponse);
    };
    if pk.uov().eval(&s) != pending.t {
        return Err(Error::InvalidResponse);
    }
    Ok(GenericToken { nf_key: pending.nf_key, r: pending.r, s })
}

impl PendingToken {
    /// Finalize issuance with the issuing Anchor's public key.
    ///
    /// Returns [`Error::InvalidResponse`] if `response` has the wrong length or isn't a valid
    /// signature of the Client's commitment under `pk`. The pending token is left intact so the
    /// caller can retry with a valid response.
    pub fn finalize_issue(&self, pk: &PublicKey, response: &[u8]) -> Result<Token, Error> {
        finalize_issue_for::<DefaultV1>(self, pk, response)
    }
}
