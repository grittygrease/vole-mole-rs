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

//! Comprehensive adversarial security test suite for MOLE (`VOLE-IHAT`, `VOLE-ACT`,
//! Rivain Configuration 2 CipherPoW, degree-9 gadgets, `ov-Ip/+2/+4`, and Beullens `ePrint 2026/3081`
//! free UOV public-key compression).
//!
//! Designed to execute identically under native Rust (`cargo test`) and compiled
//! `wasm32-unknown-unknown` inside Node.js V8.

use crate::act;
use crate::ihat;
use crate::uov;
use crate::voleith;

/// Deterministic ChaCha-free counter CSPRNG shim for reproducible tests and wasm32 (no OS entropy needed).
pub struct DetRng {
    counter: u64,
    seed: [u8; 32],
}

impl DetRng {
    pub fn new(seed: u64) -> Self {
        let mut s = [0u8; 32];
        s[..8].copy_from_slice(&seed.to_le_bytes());
        s[8..16].copy_from_slice(&0x9e37_79b9_7f4a_7c15u64.to_le_bytes());
        Self { counter: 0, seed: s }
    }
}

impl rand_core::TryRng for DetRng {
    type Error = core::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        let mut b = [0u8; 4];
        self.try_fill_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        let mut b = [0u8; 8];
        self.try_fill_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Self::Error> {
        let mut h = voleith::hash::Shake128::new();
        h.update(b"mole-det-rng").update(&self.seed).update(&self.counter.to_le_bytes());
        self.counter += 1;
        h.squeeze(dest);
        Ok(())
    }
}

impl rand_core::TryCryptoRng for DetRng {}

#[derive(Clone, Copy, Debug, Default)]
pub struct SuiteCounts {
    pub beullens_keys_checked: u32,
    pub beullens_restarts: u32,
    pub beullens_tampers_rejected: u32,
    pub act_honest_passed: u32,
    pub act_forgeries_rejected: u32,
    pub ihat_honest_passed: u32,
    pub ihat_forgeries_rejected: u32,
    pub cipherpow_prg_calls_audited: u64,
    pub cipherpow_grind_calls_audited: u64,
    pub cipherpow_h1_binding_checks: u32,
    pub cipherpow_attacks_rejected: u32,
    pub wire_mutations_rejected: u32,
}

/// Unpack fields from `act::Token::to_bytes()`.
fn unpack_act_token(tok: &act::Token) -> (act::Nullifier, act::Credits, [u8; 16], act::Credits, uov::Preimage) {
    let b = tok.to_bytes();
    let nf: act::Nullifier = b[0..24].try_into().unwrap();
    let t = u64::from_le_bytes(b[24..32].try_into().unwrap());
    let r: [u8; 16] = b[32..48].try_into().unwrap();
    let x = u64::from_le_bytes(b[48..56].try_into().unwrap());
    let s: uov::Preimage = b[56..56 + uov::N].try_into().unwrap();
    (nf, t, r, x, s)
}

/// Unpack fields from `ihat::Token::to_bytes()`.
fn unpack_ihat_token(tok: &ihat::Token) -> ([u8; 16], [u8; 16], uov::Preimage) {
    let b = tok.to_bytes();
    let nf_key: [u8; 16] = b[0..16].try_into().unwrap();
    let r: [u8; 16] = b[16..32].try_into().unwrap();
    let s: uov::Preimage = b[32..32 + uov::N].try_into().unwrap();
    (nf_key, r, s)
}

/// Forge a complete wire-format `VOLE-ACT` spend request from an arbitrary (possibly invalid) witness
/// using the malicious prover, bypassing all client balance checks.
fn forge_act_spend_request(
    pk: &act::PublicKey,
    nf: act::Nullifier,
    d: act::Credits,
    c_next: [u8; 32],
    ctx_iss: act::Context,
    cd: act::ChallengeDigest,
    witness: &[u8],
    rho: &[u8; 16],
) -> (Vec<u8>, usize) {
    let rel = act::spend::SpendRelation { pk: pk.uov(), nf, d, c_next, ctx_iss, challenge_digest: cd };
    let (proof, unsat) = voleith::prove_malicious(&rel, witness, rho);
    let mut req = Vec::with_capacity(act::SPEND_REQUEST_BYTES);
    req.extend_from_slice(&nf);
    req.extend_from_slice(&d.to_le_bytes());
    req.extend_from_slice(&c_next);
    req.extend_from_slice(&proof);
    (req, unsat)
}

/// Forge a complete wire-format `VOLE-IHAT` redeem request from an arbitrary (possibly invalid) witness
/// using the malicious prover, bypassing all client anchor/range checks.
fn forge_ihat_redeem_request(
    anchors: &ihat::AnchorSet<'_>,
    nf: ihat::Nullifier,
    ctx_iss: ihat::Context,
    ctx_red: ihat::Context,
    cd: ihat::ChallengeDigest,
    max_shows: ihat::ShowCount,
    witness: &[u8],
    rho: &[u8; 16],
) -> (Vec<u8>, usize) {
    let inst = ihat::RedeemInstance { anchors, nf, ctx_iss, ctx_red, challenge_digest: cd, max_shows };
    let rel = ihat::redeem::RedeemRelation(inst);
    let (proof, unsat) = voleith::prove_malicious(&rel, witness, rho);
    let mut req = Vec::with_capacity(ihat::redeem_request_bytes(anchors.len()));
    req.extend_from_slice(&nf);
    req.extend_from_slice(&proof);
    (req, unsat)
}

/// Attack Family 1: Beullens (`ePrint 2026/3081`) free UOV public-key compression, oil isotropy,
/// full protocol interoperability (`VOLE-IHAT` + `VOLE-ACT`), and key-tampering attacks.
pub fn run_beullens_compression_suite(num_keys: u32, counts: &mut SuiteCounts) {
    let mut rng = DetRng::new(0xB301_1E11);
    // 0. Injected rank-deficiency rejection & structured retry-exhaustion error handling.
    counts.beullens_tampers_rejected += uov::beullens::check_rank_deficiency_and_retry_exhaustion();

    // 0b. Ordinary non-Beullens UOV public keys MUST be rejected by to_beullens_compressed().
    let (_, ordinary_pk) = uov::key_pair(&[0x44u8; uov::SECRET_KEY_BYTES]);
    assert!(
        ordinary_pk.to_beullens_compressed().is_err(),
        "ordinary UOV key without prescribed P3 bytes MUST reject Beullens packing"
    );
    counts.beullens_tampers_rejected += 1;

    for k in 0..num_keys {
        let mut seed = [0u8; uov::SECRET_KEY_BYTES];
        rand_core::Rng::fill_bytes(&mut rng, &mut seed);
        let (sk, pk_direct, cpk, attempts) = uov::key_pair_beullens(&seed).expect("beullens keygen");
        counts.beullens_keys_checked += 1;
        counts.beullens_restarts += attempts.saturating_sub(1);

        // 1. Exact size match, bit-for-bit expansion parity, and secret-key round-trip without re-solving.
        assert_eq!(cpk.len(), uov::BEULLENS_PUBLIC_KEY_BYTES);
        let sk_bytes = sk.to_beullens_secret_bytes();
        assert_eq!(sk_bytes.len(), uov::BEULLENS_SECRET_KEY_BYTES);
        let pk_expanded = uov::PublicKey::from_beullens_compressed(&cpk);
        assert_eq!(pk_expanded.expanded(), pk_direct.expanded(), "expanded map mismatch key {k}");
        assert_eq!(pk_expanded.bytes(), pk_direct.bytes(), "standard pkc bytes mismatch key {k}");
        assert_eq!(pk_expanded.digest(), pk_direct.digest(), "pk digest mismatch key {k}");
        assert_eq!(pk_expanded.to_beullens_compressed().expect("valid repack"), cpk, "re-pack mismatch key {k}");
        let sk_reloaded = uov::SecretKey::from_beullens_secret_bytes(&sk_bytes, &pk_expanded)
            .expect("valid Beullens secret key reload");

        // 2. Verify oil-subspace isotropy P(O x) == 0 on random oil vectors.
        for t in 0..4u8 {
            let mut oil_vec = [0u8; uov::M];
            for (idx, b) in oil_vec.iter_mut().enumerate() {
                *b = (idx as u8).wrapping_mul(29).wrapping_add(t.wrapping_mul(73) ^ (k as u8));
            }
            assert!(uov::beullens::verify_oil_isotropy(&sk_reloaded, &pk_expanded, &oil_vec), "oil isotropy failed");
        }

        // 3. Verify preimage derivation + constant-time eval on reloaded Beullens key.
        for t in 0..4u8 {
            let mut target = [0u8; uov::M];
            for (idx, b) in target.iter_mut().enumerate() {
                *b = (idx as u8).wrapping_mul(17).wrapping_add(t ^ (k as u8));
            }
            let pre = sk_reloaded.derive_preimage(&pk_expanded, &target).expect("beullens preimage");
            assert_eq!(pk_expanded.eval(&pre), target);
        }

        // 4. Adversarial key tampering: mutating pk_seed, stored P3, or secret O bytes must reject.
        if k == 0 {
            let mut bad_sk = *sk_bytes;
            bad_sk[uov::SECRET_KEY_BYTES + 17] ^= 0x01;
            assert!(
                uov::SecretKey::from_beullens_secret_bytes(&bad_sk, &pk_expanded).is_err(),
                "tampered Beullens secret O bytes MUST reject reload"
            );
            counts.beullens_tampers_rejected += 1;

            let target = [0x5Au8; uov::M];
            let valid_pre = sk_reloaded.derive_preimage(&pk_expanded, &target).unwrap();
            let tamper_positions = [0, 7, 15, 16, 17, 1024, 10_000, 25_000, cpk.len() - 1];
            for pos in tamper_positions {
                let mut bad_cpk = *cpk;
                bad_cpk[pos] ^= 0x01;
                let bad_pk = uov::PublicKey::from_beullens_compressed(&bad_cpk);
                assert_ne!(bad_pk.digest(), pk_expanded.digest(), "digest collision at pos {pos}");
                assert_ne!(bad_pk.eval(&valid_pre), target, "tampered Beullens key verified at pos {pos}");
                counts.beullens_tampers_rejected += 1;
            }
        }
    }

    // 5. End-to-end VOLE-ACT and VOLE-IHAT protocol interoperability using reloaded Beullens secret keys!
    let (act_sk_orig, act_cpk, _) = act::SecretKey::generate_beullens_compressed(&mut rng).expect("act beullens");
    let act_sk_bytes = act_sk_orig.to_beullens_secret_bytes();
    let act_sk = act::SecretKey::from_beullens_secret_bytes(&act_sk_bytes, &act_cpk).expect("act sk reload");
    let act_pk = act::PublicKey::from_beullens_compressed(&act_cpk);
    assert_eq!(&act_pk, act_sk.public_key());
    let ctx_iss: act::Context = *b"beullens-act-iss";
    let cd: act::ChallengeDigest = [0x33; act::CHALLENGE_DIGEST_BYTES];
    let (pend_i, req_i) = act::issue_request(100, &ctx_iss, &mut rng).unwrap();
    let resp_i = act::issue_response(&act_sk, &req_i, 100, &ctx_iss).unwrap();
    let tok = pend_i.finalize_issue(&act_pk, &resp_i).unwrap();
    let (pend_s, req_s) = tok.spend_request(&act_pk, 37, &ctx_iss, &cd, &mut rng).unwrap();
    let resp_s = act::spend_response(&act_sk, &req_s, &ctx_iss, &cd, 11).unwrap();
    let tok2 = pend_s.finalize_spend(&act_pk, &resp_s.response).unwrap();
    assert_eq!(tok2.balance(), Some(74));

    let mut ihat_sks = Vec::with_capacity(8);
    let mut ihat_pks = Vec::with_capacity(8);
    for _ in 0..8 {
        let (sk_orig, cpk, _) = ihat::SecretKey::generate_beullens_compressed(&mut rng).expect("ihat beullens");
        let sk_b = sk_orig.to_beullens_secret_bytes();
        let sk = ihat::SecretKey::from_beullens_secret_bytes(&sk_b, &cpk).expect("ihat sk reload");
        ihat_pks.push(ihat::PublicKey::from_beullens_compressed(&cpk));
        ihat_sks.push(sk);
    }
    let anchors = ihat::AnchorSet::new(ihat_pks.iter()).unwrap();
    let ctx_red: ihat::Context = *b"beullens-ihat-rd";
    let cfg = ihat::RedeemConfig::new(&anchors, ctx_iss, ctx_red, 4).unwrap();
    let (pi, ri) = ihat::issue_request(&ctx_iss, &mut rng);
    let respi = ihat::issue_response(&ihat_sks[5], &ri, &ctx_iss).unwrap();
    let itok = pi.finalize_issue(&ihat_pks[5], &respi).unwrap();
    let rreq = itok.redeem_request(&cfg, &cd, 2, &mut rng).unwrap();
    assert!(ihat::finalize_redeem(&cfg, &rreq, &cd).is_ok());

    // Tampered Beullens pk inside AnchorSet must reject the valid redemption proof.
    let mut bad_cpk = *ihat_pks[5].to_beullens_compressed().expect("valid beullens repack");
    bad_cpk[500] ^= 1;
    let mut bad_pks = ihat_pks;
    bad_pks[5] = ihat::PublicKey::from_beullens_compressed(&bad_cpk);
    let bad_anchors = ihat::AnchorSet::new(bad_pks.iter()).unwrap();
    let bad_cfg = ihat::RedeemConfig::new(&bad_anchors, ctx_iss, ctx_red, 4).unwrap();
    assert_eq!(ihat::finalize_redeem(&bad_cfg, &rreq, &cd), Err(ihat::Error::InvalidRequest));
    counts.beullens_tampers_rejected += 1;
}

/// Attack Family 2: Malicious-prover `VOLE-ACT` 65-bit wraparound credit inflation,
/// carry-bit corruption, honest 65-bit overflow boundaries, and replay/context-swap attacks.
pub fn run_act_adversarial_suite(counts: &mut SuiteCounts) {
    let mut rng = DetRng::new(0xAC70_0001);
    let sk = act::SecretKey::generate(&mut rng);
    let other_sk = act::SecretKey::generate(&mut rng);
    let pk = sk.public_key();
    let ctx: act::Context = *b"adv-act-ctx-0001";
    let wrong_ctx: act::Context = *b"adv-act-ctx-0002";
    let cd: act::ChallengeDigest = [0xA1; act::CHALLENGE_DIGEST_BYTES];
    let wrong_cd: act::ChallengeDigest = [0xA2; act::CHALLENGE_DIGEST_BYTES];

    // Helper: obtain a real issued/refunded token with exact (t, x).
    let make_token_with_tx = |t_init: u64, d_setup: u64, refund_x: u64, rng: &mut DetRng| -> act::Token {
        let (pi, ri) = act::issue_request(t_init, &ctx, rng).unwrap();
        let respi = act::issue_response(&sk, &ri, t_init, &ctx).unwrap();
        let tok0 = pi.finalize_issue(pk, &respi).unwrap();
        let (ps, rs) = tok0.spend_request(pk, d_setup, &ctx, &cd, rng).unwrap();
        let resps = act::spend_response(&sk, &rs, &ctx, &cd, refund_x).unwrap();
        ps.finalize_spend(pk, &resps.response).unwrap()
    };

    // 1. Genuine honest 65-bit carry overflow transitions (k_64 = k'_64 = 1) MUST PASS!
    let honest_overflow_cases = [
        // (t, x, d, expected_t_next): all have t + x >= 2^64 AND t' + d >= 2^64
        (u64::MAX, 1u64, 10u64, u64::MAX - 9),
        (u64::MAX, 10u64, 20u64, u64::MAX - 10),
        (u64::MAX, u64::MAX, u64::MAX, u64::MAX),
        ((1u64 << 63) + 7, (1u64 << 63) + 9, (1u64 << 63) + 17, (1u64 << 63) - 1),
    ];
    for (idx, (t_val, x_val, d_val, exp_t_next)) in honest_overflow_cases.iter().enumerate() {
        let tok = make_token_with_tx(*t_val, 0, *x_val, &mut rng);
        assert_eq!(tok.credit(), *t_val);
        assert_eq!(tok.refund(), *x_val);
        let (pend, req) = tok.spend_request(pk, *d_val, &ctx, &cd, &mut rng).unwrap();
        let resp = act::spend_response(&sk, &req, &ctx, &cd, 0).expect("honest 65-bit overflow must verify");
        let tok_next = pend.finalize_spend(pk, &resp.response).unwrap();
        assert_eq!(tok_next.credit(), *exp_t_next, "case {idx} change mismatch");
        counts.act_honest_passed += 1;
    }

    // 2. Malicious prover: mod-2^64 credit inflation (k_64 = 0, k'_64 = 1)!
    //    Token has t = 5, x = 5 (sum = 10, k_64 = 0). Attacker spends d = 20 and claims
    //    t_next = u64::MAX - 9 (so t_next + d = 2^64 + 10 == 10 mod 2^64, k'_64 = 1!).
    {
        let tok = make_token_with_tx(5, 0, 5, &mut rng);
        let (nf, t, r, x, s) = unpack_act_token(&tok);
        let d_forge = 20u64;
        let t_next_forge = u64::MAX - 9;
        assert_eq!(t.wrapping_add(x), t_next_forge.wrapping_add(d_forge));
        assert_ne!((t as u128) + (x as u128), (t_next_forge as u128) + (d_forge as u128));
        let nf_next = [0x11; 24];
        let r_next = [0x22; 16];
        let c_next = act::commit(&nf_next, &ctx, t_next_forge, &r_next);
        let st = act::spend::SpendState { nf, t, r, x, s, nf_next, t_next: t_next_forge, r_next };
        let wit = act::spend::encode_spend_witness(&st, d_forge, &ctx);
        let (req, unsat) = forge_act_spend_request(pk, nf, d_forge, c_next, ctx, cd, &wit, &[0x91; 16]);
        assert!(unsat > 0, "mod-2^64 wrap forgery MUST fail QuickSilver constraints");
        assert_eq!(
            act::spend_response(&sk, &req, &ctx, &cd, 0),
            Err(act::Error::InvalidRequest),
            "mod-2^64 credit inflation MUST be rejected by honest verifier"
        );
        counts.act_forgeries_rejected += 1;
    }

    // 3. Malicious prover: reverse wraparound forgery (k_64 = 1, k'_64 = 0)!
    //    Token has t = u64::MAX, x = 10 (sum = 2^64 + 9, k_64 = 1). Attacker spends d = 5, t_next = 4 (sum = 9, k'_64 = 0).
    {
        let tok = make_token_with_tx(u64::MAX, 0, 10, &mut rng);
        let (nf, t, r, x, s) = unpack_act_token(&tok);
        let d_forge = 5u64;
        let t_next_forge = 4u64;
        assert_eq!(t.wrapping_add(x), t_next_forge.wrapping_add(d_forge));
        let nf_next = [0x33; 24];
        let r_next = [0x44; 16];
        let c_next = act::commit(&nf_next, &ctx, t_next_forge, &r_next);
        let st = act::spend::SpendState { nf, t, r, x, s, nf_next, t_next: t_next_forge, r_next };
        let wit = act::spend::encode_spend_witness(&st, d_forge, &ctx);
        let (req, unsat) = forge_act_spend_request(pk, nf, d_forge, c_next, ctx, cd, &wit, &[0x92; 16]);
        assert!(unsat > 0);
        assert_eq!(act::spend_response(&sk, &req, &ctx, &cd, 0), Err(act::Error::InvalidRequest));
        counts.act_forgeries_rejected += 1;
    }

    // 4. Malicious prover: +1 / -1 credit inflation & EVERY single carry-bit flip in K1 and K2!
    {
        let tok = make_token_with_tx(0x0102_0304_0506_07FF, 0, 0x00FF_00FF_00FF_0001, &mut rng);
        let (nf, t, r, x, s) = unpack_act_token(&tok);
        let d_honest = 0x0000_0000_0000_0100u64;
        let t_next_honest = t + x - d_honest;
        let nf_next = [0x55; 24];
        let r_next = [0x66; 16];
        let c_next = act::commit(&nf_next, &ctx, t_next_honest, &r_next);
        let st = act::spend::SpendState { nf, t, r, x, s, nf_next, t_next: t_next_honest, r_next };
        let honest_wit = act::spend::encode_spend_witness(&st, d_honest, &ctx);

        // Sanity: honest forged-path build passes with 0 unsatisfied constraints.
        let (ok_req, ok_unsat) = forge_act_spend_request(pk, nf, d_honest, c_next, ctx, cd, &honest_wit, &[0x93; 16]);
        assert_eq!(ok_unsat, 0);
        assert!(act::spend_response(&sk, &ok_req, &ctx, &cd, 0).is_ok());
        counts.act_honest_passed += 1;

        // Cross-context / wrong-issuer / wrong-challenge replay attacks on honest proof.
        assert_eq!(act::spend_response(&other_sk, &ok_req, &ctx, &cd, 0), Err(act::Error::InvalidRequest));
        assert_eq!(act::spend_response(&sk, &ok_req, &wrong_ctx, &cd, 0), Err(act::Error::InvalidRequest));
        assert_eq!(act::spend_response(&sk, &ok_req, &ctx, &wrong_cd, 0), Err(act::Error::InvalidRequest));
        counts.act_forgeries_rejected += 3;

        // +1 and -1 credit inflation forgeries.
        for delta_t in [t_next_honest + 1, t_next_honest - 1, u64::MAX] {
            let c_bad = act::commit(&nf_next, &ctx, delta_t, &r_next);
            let st_bad = act::spend::SpendState { nf, t, r, x, s, nf_next, t_next: delta_t, r_next };
            let wit_bad = act::spend::encode_spend_witness(&st_bad, d_honest, &ctx);
            let (req_bad, unsat) = forge_act_spend_request(pk, nf, d_honest, c_bad, ctx, cd, &wit_bad, &[0x94; 16]);
            assert!(unsat > 0);
            assert_eq!(act::spend_response(&sk, &req_bad, &ctx, &cd, 0), Err(act::Error::InvalidRequest));
            counts.act_forgeries_rejected += 1;
        }

        // Flip EVERY carry bit in K1 and K2 individually (8 + 8 = 16 attacks on degree-9 CLA; sampled on 64-bit ripple).
        let carry_bits = 8 * act::spend::CARRY_BYTES;
        let step = if carry_bits <= 16 { 1 } else { 8 };
        for bit in (0..carry_bits).step_by(step) {
            for off in [act::spend::SPEND_WIT_OFF_K1, act::spend::SPEND_WIT_OFF_K2] {
                let mut bad_wit = honest_wit.clone();
                bad_wit[off + bit / 8] ^= 1u8 << (bit % 8);
                let (req_bad, unsat) =
                    forge_act_spend_request(pk, nf, d_honest, c_next, ctx, cd, &bad_wit, &[0x95; 16]);
                assert!(unsat > 0, "corrupted carry bit {bit} at off {off} must violate constraints");
                assert_eq!(act::spend_response(&sk, &req_bad, &ctx, &cd, 0), Err(act::Error::InvalidRequest));
                counts.act_forgeries_rejected += 1;
            }
        }
    }
}

/// Attack Family 3: Malicious-prover `VOLE-IHAT` selector zero-padding malleability, out-of-range
/// indices, multi-hot / zero-hot outer chunks (`N > 128`), rogue-anchor forgeries, and multishow
/// `show_index >= max_shows` / `eq`-byte forgeries across all selector regimes (`N = 1, 50, 64, 100, 128, 150`).
pub fn run_ihat_adversarial_suite(counts: &mut SuiteCounts) {
    let mut rng = DetRng::new(0x14A7_0002);
    let ctx_iss: ihat::Context = *b"adv-ihat-iss-001";
    let ctx_red: ihat::Context = *b"adv-ihat-red-001";
    let wrong_ctx: ihat::Context = *b"adv-ihat-red-002";
    let cd: ihat::ChallengeDigest = [0xB1; ihat::CHALLENGE_DIGEST_BYTES];
    let wrong_cd: ihat::ChallengeDigest = [0xB2; ihat::CHALLENGE_DIGEST_BYTES];

    // Generate 151 distinct anchor keys once (first 150 used in AnchorSets, index 150 is the rogue anchor).
    let sks: Vec<ihat::SecretKey> = (0..151).map(|_| ihat::SecretKey::generate(&mut rng)).collect();
    let pks: Vec<&ihat::PublicKey> = sks.iter().map(|s| s.public_key()).collect();

    let issue_from = |idx: usize, rng: &mut DetRng| -> ihat::Token {
        let (pi, ri) = ihat::issue_request(&ctx_iss, rng);
        let resp = ihat::issue_response(&sks[idx], &ri, &ctx_iss).unwrap();
        pi.finalize_issue(pks[idx], &resp).unwrap()
    };

    // 1. Test ALL selector regimes: N = 1 (0 B), 50 (6-bit partial), 64 (6-bit full),
    //    65 & 100 (7-bit partial), 128 (7-bit full), 150 (two-layer hybrid, chunks = 3).
    let regimes = [(1usize, 0usize), (50, 49), (64, 63), (65, 64), (100, 99), (128, 127), (150, 149)];
    for &(n, issuer) in &regimes {
        let anchors = ihat::AnchorSet::new(pks[..n].iter().copied()).unwrap();
        let max_shows: ihat::ShowCount = 260; // exercises hi-byte > 0 in multishow comparator!
        let cfg = ihat::RedeemConfig::new(&anchors, ctx_iss, ctx_red, max_shows).unwrap();
        let tok = issue_from(issuer, &mut rng);
        let (nf_key, r, s) = unpack_ihat_token(&tok);

        // Honest redemption at boundary show_index = max_shows - 1.
        let show_ok = max_shows - 1;
        let nf_ok = ihat::derive(&nf_key, &ctx_red, show_ok);
        let req_ok = tok.redeem_request(&cfg, &cd, show_ok, &mut rng).unwrap();
        assert_eq!(ihat::finalize_redeem(&cfg, &req_ok, &cd), Ok(nf_ok));
        counts.ihat_honest_passed += 1;

        // Cross-context / wrong-challenge / wrong-max_shows / permuted-AnchorSet replay attacks.
        let cfg_wrong_red = ihat::RedeemConfig::new(&anchors, ctx_iss, wrong_ctx, max_shows).unwrap();
        let cfg_wrong_ms = ihat::RedeemConfig::new(&anchors, ctx_iss, ctx_red, max_shows + 1).unwrap();
        assert_eq!(ihat::finalize_redeem(&cfg_wrong_red, &req_ok, &cd), Err(ihat::Error::InvalidRequest));
        assert_eq!(ihat::finalize_redeem(&cfg_wrong_ms, &req_ok, &cd), Err(ihat::Error::InvalidRequest));
        assert_eq!(ihat::finalize_redeem(&cfg, &req_ok, &wrong_cd), Err(ihat::Error::InvalidRequest));
        counts.ihat_forgeries_rejected += 3;
        if n >= 2 {
            let mut perm = pks[..n].to_vec();
            perm.swap(0, n - 1);
            let perm_anchors = ihat::AnchorSet::new(perm).unwrap();
            let cfg_perm = ihat::RedeemConfig::new(&perm_anchors, ctx_iss, ctx_red, max_shows).unwrap();
            assert_eq!(ihat::finalize_redeem(&cfg_perm, &req_ok, &cd), Err(ihat::Error::InvalidRequest));
            counts.ihat_forgeries_rejected += 1;
        }

        let honest_wit =
            ihat::redeem::encode_redeem_witness(&nf_key, &ctx_iss, &ctx_red, &r, &s, issuer, n, show_ok, max_shows);
        let off_b = ihat::redeem::REDEEM_WIT_OFF_B;
        let off_eq = ihat::redeem::redeem_wit_off_eq(n);

        // 2. Zero-padding malleability attacks on selector byte(s) via malicious prover!
        #[cfg(feature = "degree9-gadgets")]
        {
            if n >= 2 && n <= 64 {
                for mask in [0x40u8, 0x80u8, 0xC0u8] {
                    let mut bad_wit = honest_wit.clone();
                    bad_wit[off_b] |= mask;
                    let (req, unsat) = forge_ihat_redeem_request(
                        &anchors,
                        nf_ok,
                        ctx_iss,
                        ctx_red,
                        cd,
                        max_shows,
                        &bad_wit,
                        &[0x71; 16],
                    );
                    assert!(unsat > 0, "N={n} selector pad mask {mask:#x} must fail constraints");
                    assert_eq!(ihat::finalize_redeem(&cfg, &req, &cd), Err(ihat::Error::InvalidRequest));
                    counts.ihat_forgeries_rejected += 1;
                }
            } else if n > 64 && n <= 128 {
                let mut bad_wit = honest_wit.clone();
                bad_wit[off_b] |= 0x80u8;
                let (req, unsat) =
                    forge_ihat_redeem_request(&anchors, nf_ok, ctx_iss, ctx_red, cd, max_shows, &bad_wit, &[0x72; 16]);
                assert!(unsat > 0, "N={n} 7-bit selector pad bit 7 must fail constraints");
                assert_eq!(ihat::finalize_redeem(&cfg, &req, &cd), Err(ihat::Error::InvalidRequest));
                counts.ihat_forgeries_rejected += 1;
            } else if n > 128 {
                // Inner bits 6/7 + outer trailing bits + zero-hot outer + multi-hot outer!
                for (byte_idx, val, desc) in [
                    (off_b, honest_wit[off_b] | 0x40, "inner pad bit 6"),
                    (off_b, honest_wit[off_b] | 0x80, "inner pad bit 7"),
                    (off_b + 1, honest_wit[off_b + 1] | 0x08, "outer pad bit 3"),
                    (off_b + 1, 0x00, "zero-hot outer chunk"),
                    (off_b + 1, 0x03, "multi-hot outer chunks"),
                ] {
                    let mut bad_wit = honest_wit.clone();
                    bad_wit[byte_idx] = val;
                    let (req, unsat) = forge_ihat_redeem_request(
                        &anchors,
                        nf_ok,
                        ctx_iss,
                        ctx_red,
                        cd,
                        max_shows,
                        &bad_wit,
                        &[0x73; 16],
                    );
                    assert!(unsat > 0, "N={n} {desc} must fail constraints");
                    assert_eq!(ihat::finalize_redeem(&cfg, &req, &cd), Err(ihat::Error::InvalidRequest));
                    counts.ihat_forgeries_rejected += 1;
                }
            }

            // 3. Out-of-range anchor index forgeries on partial sets (N = 50, 100, 150).
            if n == 50 || n == 100 {
                for bad_u in [n as u8, if n <= 64 { 63u8 } else { 127u8 }] {
                    let mut bad_wit = honest_wit.clone();
                    bad_wit[off_b] = bad_u;
                    let (req, unsat) = forge_ihat_redeem_request(
                        &anchors,
                        nf_ok,
                        ctx_iss,
                        ctx_red,
                        cd,
                        max_shows,
                        &bad_wit,
                        &[0x74; 16],
                    );
                    assert!(unsat > 0, "N={n} oob index {bad_u} must fail constraints");
                    assert_eq!(ihat::finalize_redeem(&cfg, &req, &cd), Err(ihat::Error::InvalidRequest));
                    counts.ihat_forgeries_rejected += 1;
                }
            } else if n == 150 {
                // Chunk 2 only has rem = 150 - 128 = 22 valid entries (0..22); v = 22 and v = 63 must reject!
                for bad_v in [22u8, 63u8] {
                    let mut bad_wit = honest_wit.clone();
                    bad_wit[off_b] = bad_v;
                    bad_wit[off_b + 1] = 1u8 << 2;
                    let (req, unsat) = forge_ihat_redeem_request(
                        &anchors,
                        nf_ok,
                        ctx_iss,
                        ctx_red,
                        cd,
                        max_shows,
                        &bad_wit,
                        &[0x75; 16],
                    );
                    assert!(unsat > 0, "N=150 oob last-chunk v={bad_v} must fail constraints");
                    assert_eq!(ihat::finalize_redeem(&cfg, &req, &cd), Err(ihat::Error::InvalidRequest));
                    counts.ihat_forgeries_rejected += 1;
                }
            }
        }
        #[cfg(not(feature = "degree9-gadgets"))]
        {
            if n == 50 || n == 64 {
                // Baseline one-hot selector: zero-hot, multi-hot, and trailing unused bits (N=50).
                let mut zero_hot = honest_wit.clone();
                for byte in &mut zero_hot[off_b..off_b + n.div_ceil(8)] {
                    *byte = 0;
                }
                let (req, unsat) =
                    forge_ihat_redeem_request(&anchors, nf_ok, ctx_iss, ctx_red, cd, max_shows, &zero_hot, &[0x71; 16]);
                assert!(unsat > 0, "N={n} baseline zero-hot must fail constraints");
                assert_eq!(ihat::finalize_redeem(&cfg, &req, &cd), Err(ihat::Error::InvalidRequest));
                counts.ihat_forgeries_rejected += 1;

                let mut multi_hot = honest_wit.clone();
                multi_hot[off_b] ^= 0x01;
                if multi_hot[off_b] == 0 {
                    multi_hot[off_b] = 0x03;
                }
                let (req, unsat) = forge_ihat_redeem_request(
                    &anchors,
                    nf_ok,
                    ctx_iss,
                    ctx_red,
                    cd,
                    max_shows,
                    &multi_hot,
                    &[0x72; 16],
                );
                assert!(unsat > 0, "N={n} baseline multi-hot must fail constraints");
                assert_eq!(ihat::finalize_redeem(&cfg, &req, &cd), Err(ihat::Error::InvalidRequest));
                counts.ihat_forgeries_rejected += 1;
            }
        }

        // 4. Forged show_index >= max_shows and eq-byte upper-bit malleability (tested on N = 50 and N = 64).
        if n == 50 || n == 64 {
            for bad_show in [max_shows, max_shows + 1, u16::MAX] {
                let nf_bad = ihat::derive(&nf_key, &ctx_red, bad_show);
                for eq_val in [0u8, 1u8] {
                    let mut bad_wit = ihat::redeem::encode_redeem_witness(
                        &nf_key, &ctx_iss, &ctx_red, &r, &s, issuer, n, bad_show, max_shows,
                    );
                    bad_wit[off_eq] = eq_val;
                    let (req, unsat) = forge_ihat_redeem_request(
                        &anchors,
                        nf_bad,
                        ctx_iss,
                        ctx_red,
                        cd,
                        max_shows,
                        &bad_wit,
                        &[0x76; 16],
                    );
                    assert!(unsat > 0, "forged show_index={bad_show} eq={eq_val} must violate constraints");
                    assert_eq!(ihat::finalize_redeem(&cfg, &req, &cd), Err(ihat::Error::InvalidRequest));
                    counts.ihat_forgeries_rejected += 1;
                }
            }
            // Non-zero padding bits 1..7 in eq byte with otherwise honest witness.
            for eq_pad_bit in 1..8 {
                let mut bad_wit = honest_wit.clone();
                bad_wit[off_eq] |= 1u8 << eq_pad_bit;
                let (req, unsat) =
                    forge_ihat_redeem_request(&anchors, nf_ok, ctx_iss, ctx_red, cd, max_shows, &bad_wit, &[0x77; 16]);
                assert!(unsat > 0, "eq pad bit {eq_pad_bit} must violate constraints");
                assert_eq!(ihat::finalize_redeem(&cfg, &req, &cd), Err(ihat::Error::InvalidRequest));
                counts.ihat_forgeries_rejected += 1;
            }
        }
    }

    // 5. Rogue anchor forgery: token issued by anchor #150 (NOT in AnchorSet[0..64]) forged at 3 indices.
    let rogue_tok = issue_from(150, &mut rng);
    let (r_nf_key, r_r, r_s) = unpack_ihat_token(&rogue_tok);
    let anchors64 = ihat::AnchorSet::new(pks[..64].iter().copied()).unwrap();
    let cfg64 = ihat::RedeemConfig::new(&anchors64, ctx_iss, ctx_red, 4).unwrap();
    let nf_rogue = ihat::derive(&r_nf_key, &ctx_red, 0);
    for claimed_idx in [0usize, 31, 63] {
        let bad_wit =
            ihat::redeem::encode_redeem_witness(&r_nf_key, &ctx_iss, &ctx_red, &r_r, &r_s, claimed_idx, 64, 0, 4);
        let (req, unsat) =
            forge_ihat_redeem_request(&anchors64, nf_rogue, ctx_iss, ctx_red, cd, 4, &bad_wit, &[0x78; 16]);
        assert!(unsat > 0, "rogue anchor claiming idx {claimed_idx} must violate constraints");
        assert_eq!(ihat::finalize_redeem(&cfg64, &req, &cd), Err(ihat::Error::InvalidRequest));
        counts.ihat_forgeries_rejected += 1;
    }

    // 6. Shared-seed AnchorSet malicious-prover forgery: rogue anchor sharing the exact same
    //    `pk_seed` (outside the 64-anchor compact set) attempting to forge under claimed indices.
    let shared_seed = [0x5Au8; 16];
    let shared_sks: Vec<ihat::SecretKey> = (0..65)
        .map(|i| {
            let mut s = [0u8; 32];
            s[..4].copy_from_slice(&(i as u32).to_le_bytes());
            s[4] = 0xCC;
            ihat::SecretKey::new_with_pk_seed(&s, &shared_seed)
        })
        .collect();
    let compact_set = ihat::AnchorSet::from_shared_seed_p3s(
        &shared_seed,
        shared_sks[..64].iter().map(|sk| sk.public_key().p3_bytes()),
    )
    .unwrap();
    let cfg_shared = ihat::RedeemConfig::new(&compact_set, ctx_iss, ctx_red, 4).unwrap();
    let (ps, rs) = ihat::issue_request(&ctx_iss, &mut rng);
    let resps = ihat::issue_response(&shared_sks[64], &rs, &ctx_iss).unwrap();
    let rogue_shared_tok = ps.finalize_issue(shared_sks[64].public_key(), &resps).unwrap();
    let (rs_nf, rs_r, rs_s) = unpack_ihat_token(&rogue_shared_tok);
    let nf_rs = ihat::derive(&rs_nf, &ctx_red, 0);
    for claimed_idx in [0usize, 47, 63] {
        let bad_wit =
            ihat::redeem::encode_redeem_witness(&rs_nf, &ctx_iss, &ctx_red, &rs_r, &rs_s, claimed_idx, 64, 0, 4);
        let (req, unsat) =
            forge_ihat_redeem_request(&compact_set, nf_rs, ctx_iss, ctx_red, cd, 4, &bad_wit, &[0x79; 16]);
        assert!(unsat > 0, "shared-seed rogue anchor claiming idx {claimed_idx} must violate constraints");
        assert_eq!(ihat::finalize_redeem(&cfg_shared, &req, &cd), Err(ihat::Error::InvalidRequest));
        counts.ihat_forgeries_rejected += 1;
    }
}

/// Attack Family 4: Rivain (`ePrint 2026/1625`, Configuration 2) live AES domain-separation
/// monitor, key-selector invariant, `c0 || c1` full-ciphertext binding vs broken `c0 ^ c1`,
/// grinding-threshold bypass rejection, and explicit single-AES `AES^{-1}` inversion contrast.
#[cfg(feature = "cipherpow")]
pub fn run_cipherpow_adversarial_suite(counts: &mut SuiteCounts) {
    use crate::voleith::aes::{RoundKeys, audit};
    use crate::voleith::block::Block;
    use crate::voleith::{Em128f, Em128s, ParamSet, rivain_derive_params, rivain_h1_delta, rivain_zero_bits};
    use aes::cipher::{Array, BlockCipherDecrypt, KeyInit};

    let mut rng = DetRng::new(0xC1F0_0003);

    // 1. Live AES domain-separation instrumentation across real VOLE-ACT + VOLE-IHAT prove & verify!
    let sk_act = act::SecretKey::generate(&mut rng);
    let pk_act = sk_act.public_key();
    let ctx: act::Context = *b"adv-cpow-ctx-001";
    let cd: act::ChallengeDigest = [0xC1; act::CHALLENGE_DIGEST_BYTES];
    let (pi, ri) = act::issue_request(50, &ctx, &mut rng).unwrap();
    let respi = act::issue_response(&sk_act, &ri, 50, &ctx).unwrap();
    let tok = pi.finalize_issue(pk_act, &respi).unwrap();

    audit::start_audit();
    let (_, req_act) = tok.spend_request(pk_act, 10, &ctx, &cd, &mut rng).unwrap();
    assert!(act::spend_response(&sk_act, &req_act, &ctx, &cd, 0).is_ok());

    let ihat_sks: Vec<ihat::SecretKey> = (0..4).map(|_| ihat::SecretKey::generate(&mut rng)).collect();
    let anchors = ihat::AnchorSet::new(ihat_sks.iter().map(|s| s.public_key())).unwrap();
    let cfg = ihat::RedeemConfig::new(&anchors, ctx, *b"adv-cpow-red-001", 2).unwrap();
    let (pii, rii) = ihat::issue_request(&ctx, &mut rng);
    let respii = ihat::issue_response(&ihat_sks[2], &rii, &ctx).unwrap();
    let itok = pii.finalize_issue(ihat_sks[2].public_key(), &respii).unwrap();
    let req_ihat = itok.redeem_request(&cfg, &cd, 0, &mut rng).unwrap();
    assert!(ihat::finalize_redeem(&cfg, &req_ihat, &cd).is_ok());
    let stats = audit::stop_and_take_audit();

    assert!(stats.prg_calls > 5_000, "monitor must record proof-side PRG/BAVC/leaf AES calls");
    assert!(stats.cipherpow_calls > 16, "monitor must record CipherPoW AES calls");
    assert_eq!(stats.prg_domain_violations, 0, "ZERO proof-side AES calls may have plaintext[4]&1 != 0");
    assert_eq!(stats.cipherpow_plaintext_violations, 0, "ZERO CipherPoW AES calls may have plaintext[4]&1 != 1");
    assert_eq!(stats.cipherpow_key_selector_violations, 0, "ZERO CipherPoW keys may violate k0||0 / k1||1");
    counts.cipherpow_prg_calls_audited = stats.prg_calls;
    counts.cipherpow_grind_calls_audited = stats.cipherpow_calls;

    // 2. Verify key-selector bits (kappa=127), plaintext prefix selector (theta=95), and full c0 || c1
    //    binding (rejecting colliding XOR pairs (c0 ^ mask, c1 ^ mask)) across 1,000 trials.
    for trial in 0..1000u32 {
        let mut h2 = [0u8; 32];
        h2[..4].copy_from_slice(&trial.to_le_bytes());
        h2[4..8].copy_from_slice(&(trial.wrapping_mul(0x9e37_79b9)).to_le_bytes());
        let (k0, k1, p0, p1) = rivain_derive_params(&h2);
        assert_eq!(k0[0] & 1, 0, "k0 selector bit must be 0");
        assert_eq!(k1[0] & 1, 1, "k1 selector bit must be 1");
        assert_eq!(p0[4] & 1, 1, "p0 domain bit must be 1");
        assert_eq!(p1[4] & 1, 1, "p1 domain bit must be 1");
        assert_eq!(&p0[0..4], &[0, 0, 0, 0]);
        assert_eq!(&p1[0..4], &[0, 0, 0, 0]);

        let c0 = RoundKeys::new(Block::from_bytes(&k0)).encrypt(Block::from_bytes(&p0)).to_bytes();
        let c1 = RoundKeys::new(Block::from_bytes(&k1)).encrypt(Block::from_bytes(&p1)).to_bytes();
        let mut c0_alt = c0;
        let mut c1_alt = c1;
        // Flip identical mask on both c0 and c1 so c0_alt ^ c1_alt == c0 ^ c1 identically!
        c0_alt[0] ^= 0xA5;
        c1_alt[0] ^= 0xA5;
        c0_alt[15] ^= 0x5A;
        c1_alt[15] ^= 0x5A;
        assert_eq!(
            core::array::from_fn::<u8, 16, _>(|i| c0[i] ^ c1[i]),
            core::array::from_fn::<u8, 16, _>(|i| c0_alt[i] ^ c1_alt[i])
        );
        let d_orig = rivain_h1_delta::<Em128f>(&h2, trial, &c0, &c1);
        let d_alt = rivain_h1_delta::<Em128f>(&h2, trial, &c0_alt, &c1_alt);
        assert_ne!(d_orig, d_alt, "H1 MUST bind full c0 || c1, not just c0 ^ c1");
        assert_eq!(u128::from_le_bytes(d_orig) >> Em128f::DELTA_BITS, 0);
        let d_s = rivain_h1_delta::<Em128s>(&h2, trial, &c0, &c1);
        assert_eq!(u128::from_le_bytes(d_s) >> Em128s::DELTA_BITS, 0);
    }
    counts.cipherpow_h1_binding_checks += 1000;

    // 3. Explicit known-key single-AES AES^{-1} inversion break demonstration vs Config 2 immunity:
    //    On naive single-AES grinding `AES_k(ctr || 0^96)` targeting `w = 12` zero bits, an attacker
    //    decrypts `0^128` in ONE AES^{-1} call to recover a plaintext whose ciphertext has 128 zero bits;
    //    on Rivain Config 2, inverting branch 0 leaves the independent key k1 (`k1[0] & 1 == 1`) random.
    {
        let h2 = [0xDE; 32];
        let (k0, k1, mut p0, mut p1) = rivain_derive_params(&h2);
        let dec0 = ::aes::Aes128Dec::new(&Array(k0));
        let mut target_ct = Array([0u8; 16]);
        dec0.decrypt_block(&mut target_ct);
        // Naive single-AES: encrypting target_ct gives ALL 128 zero bits in 1 call!
        let enc0 = RoundKeys::new(Block::from_bytes(&k0));
        assert_eq!(enc0.encrypt(Block::from_bytes(&target_ct.0)).to_bytes(), [0u8; 16]);
        // Config 2: even if an attacker forces c0 = 0 at a chosen 32-bit counter from target_ct,
        // the fixed 95-bit prefix p0[4..16] mismatches target_ct[4..16], AND k1 is an independent key.
        assert_ne!(&target_ct.0[4..16], &p0[4..16]);
        p0[0..4].copy_from_slice(&target_ct.0[0..4]);
        p1[0..4].copy_from_slice(&target_ct.0[0..4]);
        let c0 = enc0.encrypt(Block::from_bytes(&p0)).to_bytes();
        let c1 = RoundKeys::new(Block::from_bytes(&k1)).encrypt(Block::from_bytes(&p1)).to_bytes();
        let zmask = (1u32 << rivain_zero_bits::<Em128f>()) - 1;
        let x = ((c0[0] ^ c1[0]) as u32) | (((c0[1] ^ c1[1]) as u32) << 8);
        assert_ne!(x & zmask, 0, "single-branch AES^-1 inversion does not satisfy Config 2");
        counts.cipherpow_attacks_rejected += 1;
    }

    // 4. Grinding counter & delta wire-tamper attacks on a real ACT proof.
    {
        let off_proof = act::NF_BYTES + 8 + 32;
        let l = voleith::layout::<act::spend::SpendRelation>(act::spend::SPEND_WITNESS_BYTES);
        // Flip every byte of ctr (4 bytes) and every byte of delta (16 bytes), including top grinding bits!
        for b in 0..4 {
            let mut bad = req_act.clone();
            bad[off_proof + l.off_ctr + b] ^= 1;
            assert_eq!(act::spend_response(&sk_act, &bad, &ctx, &cd, 0), Err(act::Error::InvalidRequest));
            counts.cipherpow_attacks_rejected += 1;
        }
        for b in 0..16 {
            let mut bad = req_act.clone();
            bad[off_proof + l.off_delta + b] ^= 0x80;
            assert_eq!(act::spend_response(&sk_act, &bad, &ctx, &cd, 0), Err(act::Error::InvalidRequest));
            counts.cipherpow_attacks_rejected += 1;
        }
    }
}

/// Attack Family 5: Strided and section-boundary wire-format mutation, truncation, extension, and fuzzing.
pub fn run_wire_mutation_fuzz_suite(counts: &mut SuiteCounts) {
    let mut rng = DetRng::new(0xF022_0004);
    let ctx: act::Context = *b"adv-fuzz-ctx-001";
    let ctx_red: ihat::Context = *b"adv-fuzz-red-001";
    let cd: act::ChallengeDigest = [0xE1; act::CHALLENGE_DIGEST_BYTES];

    // ACT spend proof mutation sweep across every section + dense stride across entire wire request.
    let sk = act::SecretKey::generate(&mut rng);
    let pk = sk.public_key();
    let (pi, ri) = act::issue_request(100, &ctx, &mut rng).unwrap();
    let respi = act::issue_response(&sk, &ri, 100, &ctx).unwrap();
    let tok = pi.finalize_issue(pk, &respi).unwrap();
    let (_, req_act) = tok.spend_request(pk, 25, &ctx, &cd, &mut rng).unwrap();
    assert!(act::spend_response(&sk, &req_act, &ctx, &cd, 0).is_ok());

    // Truncations & extensions.
    for len in [0, 1, 24, 63, 64, req_act.len() / 2, req_act.len() - 1] {
        assert_eq!(act::spend_response(&sk, &req_act[..len], &ctx, &cd, 0), Err(act::Error::InvalidRequest));
        counts.wire_mutations_rejected += 1;
    }
    let mut over = req_act.clone();
    over.push(0);
    assert_eq!(act::spend_response(&sk, &over, &ctx, &cd, 0), Err(act::Error::InvalidRequest));
    counts.wire_mutations_rejected += 1;

    // Dense mutation sweep across every 97th byte + all section boundaries of ACT request (~200 flips).
    let off_p = act::NF_BYTES + 8 + 32;
    let l_act = voleith::layout::<act::spend::SpendRelation>(act::spend::SPEND_WITNESS_BYTES);
    let mut offsets: Vec<usize> = vec![
        0,
        12,
        23,
        24,
        31,
        32,
        63,
        off_p + l_act.off_corrections,
        off_p + l_act.off_cmult,
        off_p + l_act.off_cmult + 100,
        off_p + l_act.off_vole_check,
        off_p + l_act.off_vole_check + 63,
        off_p + l_act.off_correction,
        off_p + l_act.off_qs_proof,
        off_p + l_act.off_qs_proof + 64,
        off_p + l_act.off_open,
        off_p + l_act.off_delta,
        off_p + l_act.off_delta + 15,
        off_p + l_act.off_iv_pre,
        off_p + l_act.off_ctr,
        req_act.len() - 1,
    ];
    let stride_act = (req_act.len() / 130).max(1);
    for pos in (0..req_act.len()).step_by(stride_act) {
        offsets.push(pos);
    }
    // Explicitly test every BAVC leaf commitment slot (including 16-byte rVOLEitH semi-commitments).
    let leaf_hash_len = crate::voleith::bavc::HASH_LEN;
    for pos in (off_p + l_act.off_open..off_p + l_act.off_open + leaf_hash_len * 4).step_by(leaf_hash_len) {
        offsets.push(pos);
        offsets.push(pos + leaf_hash_len - 1);
    }
    offsets.sort_unstable();
    offsets.dedup();
    for pos in offsets {
        let mut bad = req_act.clone();
        bad[pos] ^= 1u8 << (pos % 8);
        assert_eq!(
            act::spend_response(&sk, &bad, &ctx, &cd, 0),
            Err(act::Error::InvalidRequest),
            "ACT mutated byte {pos} MUST reject"
        );
        counts.wire_mutations_rejected += 1;
    }

    // IHAT (N = 64) mutation sweep + truncations.
    let sks: Vec<ihat::SecretKey> = (0..64).map(|_| ihat::SecretKey::generate(&mut rng)).collect();
    let anchors = ihat::AnchorSet::new(sks.iter().map(|s| s.public_key())).unwrap();
    let cfg = ihat::RedeemConfig::new(&anchors, ctx, ctx_red, 4).unwrap();
    let (pii, rii) = ihat::issue_request(&ctx, &mut rng);
    let respii = ihat::issue_response(&sks[47], &rii, &ctx).unwrap();
    let itok = pii.finalize_issue(sks[47].public_key(), &respii).unwrap();
    let req_ihat = itok.redeem_request(&cfg, &cd, 1, &mut rng).unwrap();
    assert!(ihat::finalize_redeem(&cfg, &req_ihat, &cd).is_ok());

    for len in [0, 1, 24, req_ihat.len() / 2, req_ihat.len() - 1] {
        assert_eq!(ihat::finalize_redeem(&cfg, &req_ihat[..len], &cd), Err(ihat::Error::InvalidRequest));
        counts.wire_mutations_rejected += 1;
    }
    let mut over_i = req_ihat.clone();
    over_i.push(0);
    assert_eq!(ihat::finalize_redeem(&cfg, &over_i, &cd), Err(ihat::Error::InvalidRequest));
    counts.wire_mutations_rejected += 1;

    let stride_ihat = (req_ihat.len() / 130).max(1);
    for pos in (0..req_ihat.len()).step_by(stride_ihat) {
        let mut bad = req_ihat.clone();
        bad[pos] ^= 1u8 << (pos % 8);
        assert_eq!(
            ihat::finalize_redeem(&cfg, &bad, &cd),
            Err(ihat::Error::InvalidRequest),
            "IHAT mutated byte {pos} MUST reject"
        );
        counts.wire_mutations_rejected += 1;
    }
}

/// Run the entire adversarial suite end to end (invoked by both `cargo test` and compiled `wasm32`!).
pub fn run_all_adversarial_checks(beullens_keys: u32) -> SuiteCounts {
    let mut counts = SuiteCounts::default();
    run_beullens_compression_suite(beullens_keys, &mut counts);
    run_act_adversarial_suite(&mut counts);
    run_ihat_adversarial_suite(&mut counts);
    #[cfg(feature = "cipherpow")]
    run_cipherpow_adversarial_suite(&mut counts);
    run_wire_mutation_fuzz_suite(&mut counts);
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adv_1_beullens_2026_3081_compression_isotropy_and_tamper() {
        let mut c = SuiteCounts::default();
        run_beullens_compression_suite(16, &mut c);
        assert_eq!(c.beullens_keys_checked, 16);
        assert!(c.beullens_tampers_rejected >= 15);
    }

    #[test]
    fn adv_2_act_malicious_prover_65bit_wraparound_and_carry_forgeries() {
        let mut c = SuiteCounts::default();
        run_act_adversarial_suite(&mut c);
        assert_eq!(c.act_honest_passed, 5);
        assert!(c.act_forgeries_rejected >= 24);
    }

    #[test]
    fn adv_3_ihat_malicious_prover_selector_zero_pad_oob_and_multishow_forgeries() {
        let mut c = SuiteCounts::default();
        run_ihat_adversarial_suite(&mut c);
        assert_eq!(c.ihat_honest_passed, 7);
        assert!(c.ihat_forgeries_rejected >= 45);
    }

    #[cfg(feature = "cipherpow")]
    #[test]
    fn adv_4_cipherpow_live_domain_separation_c0c1_binding_and_aes_inv_contrast() {
        let mut c = SuiteCounts::default();
        run_cipherpow_adversarial_suite(&mut c);
        assert!(c.cipherpow_prg_calls_audited > 5_000);
        assert!(c.cipherpow_grind_calls_audited > 16);
        assert_eq!(c.cipherpow_h1_binding_checks, 1000);
        assert_eq!(c.cipherpow_attacks_rejected, 21);
    }

    #[test]
    fn adv_5_wire_strided_and_boundary_mutation_and_truncation_fuzz() {
        let mut c = SuiteCounts::default();
        run_wire_mutation_fuzz_suite(&mut c);
        assert!(c.wire_mutations_rejected >= 250);
    }
}
