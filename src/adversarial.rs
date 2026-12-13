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

//! Test-only adversarial prover, gadget soundness, and AES domain-separation suite.
//!
//! Strictly compiled under `#[cfg(test)]` so no malicious prover, deterministic RNG, or
//! thread-local audit hook is ever exposed in library builds.

use crate::act;
use crate::cipherpow;
use crate::ihat;
use crate::suite::{DefaultV1, Hardened128f};
use crate::voleith::aes::audit;
use crate::voleith::block::Block;
use crate::voleith::gf128::{EMBED_BASIS, Wide, mul};
use crate::voleith::hash::Shake128;
use crate::voleith::params::QS_DEGREE;
use crate::voleith::qs::Qs;
use crate::voleith::{self, PROVE_SEED_BYTES};
use core::marker::PhantomData;
use rand_core::{TryCryptoRng, TryRng};

/// Test-only deterministic xorshift64* RNG (never exposed in library builds).
struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_word(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

impl TryRng for DetRng {
    type Error = core::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        Ok(self.next_word() as u32)
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        Ok(self.next_word())
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        for chunk in dst.chunks_mut(8) {
            let w = self.next_word().to_le_bytes();
            chunk.copy_from_slice(&w[..chunk.len()]);
        }
        Ok(())
    }
}

impl TryCryptoRng for DetRng {}

/// Plain GF(2^128) QuickSilver evaluator counting total constraints and unsatisfied constraints.
struct CountingEvalQs {
    bits: Vec<Block>,
    constraints: usize,
    unsatisfied: usize,
}

impl CountingEvalQs {
    const ONE: Block = Block::from_u128_const(1);

    fn from_bytes(witness: &[u8]) -> Self {
        let bits = (0..8 * witness.len())
            .map(|i| if (witness[i / 8] >> (i % 8)) & 1 == 1 { Self::ONE } else { Block::ZERO })
            .collect();
        Self { bits, constraints: 0, unsatisfied: 0 }
    }
}

impl Qs for CountingEvalQs {
    type Bit<const D: usize> = Block;
    type Val<const D: usize> = Block;

    fn witness_bit(&self, i: usize) -> Block {
        self.bits[i]
    }
    fn bit_const<const D: usize>(&self, b: bool) -> Block {
        if b { Self::ONE } else { Block::ZERO }
    }
    fn bit_add<const D: usize>(&self, a: &Block, b: &Block) -> Block {
        *a ^ *b
    }
    fn bit_add_one<const D: usize>(&self, a: &Block) -> Block {
        *a ^ Self::ONE
    }
    fn bit_lift<const D: usize, const E: usize>(&self, a: &Block) -> Block {
        *a
    }
    fn bit_mul<const A: usize, const B: usize, const C: usize>(&self, a: &Block, b: &Block) -> Block {
        mul(*a, *b)
    }
    fn bit_to_val<const D: usize>(&self, a: &Block) -> Block {
        *a
    }
    fn bit_val_mul<const A: usize, const B: usize, const C: usize>(&self, a: &Block, b: &Block) -> Block {
        mul(*a, *b)
    }
    fn val_const<const D: usize>(&self, c: Block) -> Block {
        c
    }
    fn val_add<const D: usize>(&self, a: &Block, b: &Block) -> Block {
        *a ^ *b
    }
    fn val_lift<const D: usize, const E: usize>(&self, a: &Block) -> Block {
        *a
    }
    fn val_mul<const A: usize, const B: usize, const C: usize>(&self, a: &Block, b: &Block) -> Block {
        mul(*a, *b)
    }
    fn val_scale<const D: usize>(&self, c: Block, a: &Block) -> Block {
        mul(c, *a)
    }
    fn combine8<const D: usize>(&self, bits: &[Block; 8]) -> Block {
        let mut acc = Wide::from(bits[0]);
        for (&bit, &basis) in bits[1..].iter().zip(&EMBED_BASIS[1..]) {
            acc.add_mul(bit, basis);
        }
        acc.reduce()
    }
    fn add_constraint<const D: usize>(&mut self, x: &Block) {
        assert!(D <= QS_DEGREE);
        self.constraints += 1;
        if !x.is_zero() {
            self.unsatisfied += 1;
        }
    }
}

#[test]
fn act_hardened_roundtrip_and_malicious_cla_rejections() {
    let mut rng = DetRng::new(0x1234_5678_9abc_def0);
    let ctx_iss: act::Context = *b"hardened-act-ctx";
    let cd: act::ChallengeDigest = [0x55; act::CHALLENGE_DIGEST_BYTES];
    let sk = act::SecretKey::generate(&mut rng);
    let pk = sk.public_key();

    // Honest issue + spend under Hardened128f, including 64-bit carry overflow (t=u64::MAX, x=1, d=1).
    let (pending, ireq) = act::hardened::issue_request(u64::MAX, &ctx_iss, &mut rng).unwrap();
    assert_eq!(ireq.len(), act::hardened::ISSUE_REQUEST_BYTES);
    // DefaultV1 verifier must reject Hardened128f issue request (version & CipherPoW isolation).
    assert_eq!(act::issue_response(&sk, &ireq, u64::MAX, &ctx_iss), Err(act::Error::InvalidRequest));
    let iresp = act::hardened::issue_response(&sk, &ireq, u64::MAX, &ctx_iss).unwrap();
    let tok0 = act::hardened::finalize_issue(&pending, pk, &iresp).unwrap();

    // Zero-credit spend with refund=1 yields a token holding (t=u64::MAX, x=1) so t+x = 2^64.
    let (ps0, sreq0) = act::hardened::spend_request(&tok0, pk, 0, &ctx_iss, &cd, &mut rng).unwrap();
    assert_eq!(sreq0.len(), act::hardened::SPEND_REQUEST_BYTES);
    assert_eq!(act::parse_unverified_spend_request(&sreq0), Err(act::Error::InvalidRequest));
    let sres0 = act::hardened::spend_response(&sk, &sreq0, &ctx_iss, &cd, 1).unwrap();
    let tok1 = act::hardened::finalize_spend(&ps0, pk, &sres0.response).unwrap();
    assert_eq!(tok1.credit(), u64::MAX);
    assert_eq!(tok1.refund(), 1);
    assert_eq!(tok1.balance(), None);

    // Spend d = 1 from (t = u64::MAX, x = 1) -> t_next = u64::MAX (exercises full 64-bit carry propagation).
    let (ps1, sreq1) = act::hardened::spend_request(&tok1, pk, 1, &ctx_iss, &cd, &mut rng).unwrap();
    let sres1 = act::hardened::spend_response(&sk, &sreq1, &ctx_iss, &cd, 0).unwrap();
    let tok2 = act::hardened::finalize_spend(&ps1, pk, &sres1.response).unwrap();
    assert_eq!(tok2.credit(), u64::MAX);
    assert_eq!(tok2.refund(), 0);

    // Malicious prover forging CLA carry byte and forging balance conservation must be rejected.
    let raw = tok1.to_bytes();
    let nf: act::Nullifier = raw[0..24].try_into().unwrap();
    let t = u64::from_le_bytes(raw[24..32].try_into().unwrap());
    let r: [u8; 16] = raw[32..48].try_into().unwrap();
    let x = u64::from_le_bytes(raw[48..56].try_into().unwrap());
    let s: crate::uov::Preimage = raw[56..56 + crate::uov::N].try_into().unwrap();

    let ps_bytes = ps1.to_bytes();
    let nf_next: act::Nullifier = ps_bytes[0..24].try_into().unwrap();
    let t_next = u64::from_le_bytes(ps_bytes[24..32].try_into().unwrap());
    let r_next: [u8; 16] = ps_bytes[32..48].try_into().unwrap();
    let c_next: [u8; 32] = sreq1[24 + 8..24 + 8 + 32].try_into().unwrap();
    let st = act::spend::SpendState { nf, t, r, x, s, nf_next, t_next, r_next };
    let honest_w = act::spend::encode_spend_witness_for::<Hardened128f>(&st, 1, &ctx_iss);
    let rel = act::spend::SpendRelation::<Hardened128f> {
        pk: pk.uov(),
        nf,
        d: 1,
        c_next,
        ctx_iss,
        challenge_digest: cd,
        _suite: PhantomData,
    };

    // Flip CLA carry byte k1: prover sees unsatisfied constraints and verifier rejects.
    let mut bad_w = honest_w.to_vec();
    bad_w[act::spend::spend_wit_off_k1::<Hardened128f>()] ^= 0x01;
    let (bad_proof, unsat) = voleith::prove_malicious(&rel, &bad_w, &[0x77; PROVE_SEED_BYTES]);
    assert!(unsat > 0);
    let mut bad_req = Vec::with_capacity(act::hardened::SPEND_REQUEST_BYTES);
    bad_req.extend_from_slice(&nf);
    bad_req.extend_from_slice(&1u64.to_le_bytes());
    bad_req.extend_from_slice(&c_next);
    bad_req.extend_from_slice(&bad_proof);
    assert_eq!(act::hardened::spend_response(&sk, &bad_req, &ctx_iss, &cd, 0), Err(act::Error::InvalidRequest));
}

#[test]
fn ihat_hardened_all_regimes_and_malicious_selector_rejections() {
    let mut rng = DetRng::new(0xdead_beef_cafe_babe);
    let ctx_iss: ihat::Context = *b"hardened-ihat-is";
    let ctx_red: ihat::Context = *b"hardened-ihat-rd";
    let cd: ihat::ChallengeDigest = [0x33; ihat::CHALLENGE_DIGEST_BYTES];
    let pk_seed = [0x42u8; ihat::PK_SEED_BYTES];

    let sks: Vec<ihat::SecretKey> = (0..130usize)
        .map(|u| {
            let mut b = [0x90u8; ihat::SECRET_KEY_BYTES];
            b[0] = u as u8;
            b[1] = (u >> 8) as u8;
            ihat::SecretKey::new_with_pk_seed(&b, &pk_seed)
        })
        .collect();

    for &n in &[1usize, 2, 5, 64, 65, 128, 129] {
        let issuer = n - 1;
        let anchors = ihat::AnchorSet::from_shared_seed_keys(sks[..n].iter().map(|sk| sk.public_key())).unwrap();
        let (pending, ireq) = ihat::hardened::issue_request(&ctx_iss, &mut rng);
        assert_eq!(ireq.len(), ihat::hardened::ISSUE_REQUEST_BYTES);
        // DefaultV1 must reject Hardened128f issue request.
        assert_eq!(ihat::issue_response(&sks[issuer], &ireq, &ctx_iss), Err(ihat::Error::InvalidRequest));
        let iresp = ihat::hardened::issue_response(&sks[issuer], &ireq, &ctx_iss).unwrap();
        let token = ihat::hardened::finalize_issue(&pending, sks[issuer].public_key(), &iresp).unwrap();

        let cfg = ihat::RedeemConfig::new(&anchors, ctx_iss, ctx_red, 4).unwrap();
        let rreq = ihat::hardened::redeem_request(&token, &cfg, &cd, 2, &mut rng).unwrap();
        assert_eq!(rreq.len(), ihat::hardened::redeem_request_bytes(n));
        let nf = ihat::hardened::finalize_redeem(&cfg, &rreq, &cd).unwrap();
        assert_eq!(ihat::hardened::parse_unverified_redeem_request(&cfg, &rreq), Ok(nf));
        // DefaultV1 must reject Hardened128f redeem request.
        assert_eq!(ihat::finalize_redeem(&cfg, &rreq, &cd), Err(ihat::Error::InvalidRequest));
    }

    // Malicious selector tests for N = 5: out-of-range index (5) and non-zero padding bits (6, 7).
    let anchors5 = ihat::AnchorSet::from_shared_seed_keys(sks[..5].iter().map(|sk| sk.public_key())).unwrap();
    let (pending, ireq) = ihat::hardened::issue_request(&ctx_iss, &mut rng);
    let iresp = ihat::hardened::issue_response(&sks[3], &ireq, &ctx_iss).unwrap();
    let token = ihat::hardened::finalize_issue(&pending, sks[3].public_key(), &iresp).unwrap();
    let raw = token.to_bytes();
    let nf_key: [u8; 16] = raw[0..16].try_into().unwrap();
    let r: [u8; 16] = raw[16..32].try_into().unwrap();
    let s: crate::uov::Preimage = raw[32..32 + crate::uov::N].try_into().unwrap();
    let nf = ihat::derive_for::<Hardened128f>(&nf_key, &ctx_red, 0);
    let cfg5 = ihat::RedeemConfig::new(&anchors5, ctx_iss, ctx_red, 1).unwrap();
    let honest_w =
        ihat::redeem::encode_redeem_witness_for::<Hardened128f>(&nf_key, &ctx_iss, &ctx_red, &r, &s, 3, 5, 0, 1);
    let rel = ihat::redeem::RedeemRelation::<Hardened128f>::new(ihat::RedeemInstance {
        anchors: &anchors5,
        nf,
        ctx_iss,
        ctx_red,
        challenge_digest: cd,
        max_shows: 1,
    });
    for bad_sel in [5u8, 63u8, 3 | 0x40, 3 | 0x80] {
        let mut bad_w = honest_w.to_vec();
        bad_w[ihat::redeem::redeem_wit_off_b::<Hardened128f>()] = bad_sel;
        let (bad_proof, unsat) = voleith::prove_malicious(&rel, &bad_w, &[0x21; PROVE_SEED_BYTES]);
        assert!(unsat > 0, "bad selector {bad_sel:#04x} must trigger unsatisfied constraints");
        let mut bad_req = Vec::with_capacity(ihat::hardened::redeem_request_bytes(5));
        bad_req.extend_from_slice(&nf);
        bad_req.extend_from_slice(&bad_proof);
        assert_eq!(ihat::hardened::finalize_redeem(&cfg5, &bad_req, &cd), Err(ihat::Error::InvalidRequest));
    }
}

#[test]
fn cipherpow_aes_domain_separation_audit() {
    let mut rng = DetRng::new(0x55aa_55aa_1122_3344);
    let ctx_iss: ihat::Context = *b"audit-ihat-iss00";
    let ctx_red: ihat::Context = *b"audit-ihat-red00";
    let cd: ihat::ChallengeDigest = [0x99; ihat::CHALLENGE_DIGEST_BYTES];
    let sk = ihat::SecretKey::generate(&mut rng);
    let anchors = ihat::AnchorSet::new([sk.public_key()]).unwrap();
    let cfg = ihat::RedeemConfig::new(&anchors, ctx_iss, ctx_red, 1).unwrap();

    audit::start_audit();
    let (pending, ireq) = ihat::hardened::issue_request(&ctx_iss, &mut rng);
    let iresp = ihat::hardened::issue_response(&sk, &ireq, &ctx_iss).unwrap();
    let token = ihat::hardened::finalize_issue(&pending, sk.public_key(), &iresp).unwrap();
    let rreq = ihat::hardened::redeem_request(&token, &cfg, &cd, 0, &mut rng).unwrap();
    let _ = ihat::hardened::finalize_redeem(&cfg, &rreq, &cd).unwrap();
    let stats = audit::stop_and_take_audit();

    assert!(stats.prg_calls > 1000, "expected VOLEitH PRG calls");
    assert!(stats.cipherpow_calls > 0, "expected CipherPoW AES evaluations");
    assert_eq!(stats.prg_domain_violations, 0, "VOLEitH PRG plaintext byte 4 bit 0 must be 0");
    assert_eq!(stats.cipherpow_plaintext_violations, 0, "CipherPoW plaintext byte 4 bit 0 must be 1");
    assert_eq!(stats.cipherpow_key_selector_violations, 0, "CipherPoW key domain bits must be 0/1");
}

#[test]
fn binary_tree_selector_constraint_count_and_lagrange_indicators() {
    for &(n, idx) in &[(2usize, 0usize), (2, 1), (5, 3), (64, 0), (64, 63)] {
        assert_eq!(ihat::selector_bytes_for::<Hardened128f>(n), 1);
        let mut wit = [0u8; 1];
        ihat::encode_selector_for::<Hardened128f>(&mut wit, n, idx);
        assert_eq!(wit[0], idx as u8);

        let mut q = CountingEvalQs::from_bytes(&wit);
        let sel = ihat::add_selector_constraints_for::<Hardened128f, _>(&mut q, n, 0);
        // Exact C++23 parity: ALWAYS 9 constraints (6 bit + 2 zero-pad + 1 range) for all 2 <= N <= 64!
        assert_eq!(q.constraints, 9, "selector must emit exactly 9 constraints for N={n}");
        assert_eq!(q.unsatisfied, 0, "honest selector must satisfy all constraints for N={n}, idx={idx}");
        let ihat::AnchorSelector::Tree6 { chi, sum_chi } = sel else {
            panic!("expected Tree6 for N={n}");
        };
        assert_eq!(sum_chi, CountingEvalQs::ONE);
        for (u, &val) in chi.iter().enumerate() {
            assert_eq!(val, if u == idx { CountingEvalQs::ONE } else { Block::ZERO });
        }

        // Negative: setting padding bit 6 or 7 fails constraints.
        for pad_mask in [0x40u8, 0x80u8] {
            let mut bad = CountingEvalQs::from_bytes(&[wit[0] | pad_mask]);
            let _ = ihat::add_selector_constraints_for::<Hardened128f, _>(&mut bad, n, 0);
            assert_eq!(bad.constraints, 9);
            assert!(bad.unsatisfied > 0);
        }
    }
    // Negative: out-of-range index for N = 5 (idx = 5) fails range constraint.
    let mut bad_oob = CountingEvalQs::from_bytes(&[5u8]);
    let _ = ihat::add_selector_constraints_for::<Hardened128f, _>(&mut bad_oob, 5, 0);
    assert_eq!(bad_oob.constraints, 9);
    assert_eq!(bad_oob.unsatisfied, 1);

    // Verify DefaultV1 selector_bytes unchanged.
    assert_eq!(ihat::selector_bytes_for::<DefaultV1>(64), 8);
}

#[test]
fn cla_8bit_carry_byte_and_constraint_vectors() {
    let cases: &[(u64, u64, u8, u64, u8)] = &[
        (0xFFFF_FFFF_FFFF_FFFF, 1, 0xFF, 0, 1),
        (0x0102_0304_0506_0708, 0xFEFD_FCFB_FAF9_F8F7, 0x00, 0xFFFF_FFFF_FFFF_FFFF, 0),
        (0x0102_0304_0506_0708, 0xFEFD_FCFB_FAF9_F8F8, 0xFF, 0, 1),
        (0x00FF_00FF_00FF_00FF, 0x0001_0001_0001_0001, 0x55, 0x0100_0100_0100_0100, 0),
    ];
    for &(a, b, expected_carries, expected_lo, expected_cout) in cases {
        let cb = act::spend::block_carries(a, b);
        assert_eq!(cb, expected_carries, "block_carries mismatch for a={a:#018x}, b={b:#018x}");
        let (lo, cout) = a.overflowing_add(b);
        assert_eq!(lo, expected_lo);
        assert_eq!(u8::from(cout), expected_cout);

        // Witness layout: [a (8 B), b (8 B), carries (1 B)] = 17 bytes.
        let mut wit = [0u8; 17];
        wit[0..8].copy_from_slice(&a.to_le_bytes());
        wit[8..16].copy_from_slice(&b.to_le_bytes());
        wit[16] = cb;
        let mut q = CountingEvalQs::from_bytes(&wit);
        let sum = act::spend::add_credits_cla(&mut q, |q, i| q.witness_bit(i), |q, i| q.witness_bit(64 + i), 16);
        assert_eq!(q.constraints, 8);
        assert_eq!(q.unsatisfied, 0);
        assert_eq!(sum.len(), 65);
        for (i, &bit) in sum[..64].iter().enumerate() {
            let want = if ((expected_lo >> i) & 1) == 1 { CountingEvalQs::ONE } else { Block::ZERO };
            assert_eq!(bit, want);
        }
        assert_eq!(sum[64], if expected_cout == 1 { CountingEvalQs::ONE } else { Block::ZERO });

        // Flipping any single carry bit must cause unsatisfied constraints.
        let mut bad_wit = wit;
        bad_wit[16] ^= 0x01;
        let mut bad_q = CountingEvalQs::from_bytes(&bad_wit);
        let _ = act::spend::add_credits_cla(&mut bad_q, |q, i| q.witness_bit(i), |q, i| q.witness_bit(64 + i), 16);
        assert!(bad_q.unsatisfied > 0);
    }
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn cipherpow_0x0b_domain_separation_and_negative_check() {
    let chal2 = [0x11u8; 56];
    let qs_check = [0x22u8; 16];
    let qs_proof = [0x33u8; 128];
    let h2 = cipherpow::h2_digest(&chal2, &qs_check, &qs_proof);
    assert_eq!(to_hex(&h2), "fc66821d9b8450fcd490f001ba9a3419dcd4e7feed465a0210155fa07476bfb4");

    let params = cipherpow::derive_params(&h2);
    assert_eq!(to_hex(&params.k0), "f877e2582678dc6fb1e1571c9c0d8f57");
    assert_eq!(to_hex(&params.k1), "9d0381423e0136cc45507a4e5766ac96");
    assert_eq!(to_hex(&params.p0), "00000000edad331c9f5638623fe20b75");
    assert_eq!(to_hex(&params.p1), "00000000e76ff5719a62a9ef4eb61441");

    // Negative check: omitting FAEST H_2^3 domain byte 0x0b produces a distinct digest and fails verify.
    let mut h_no_0b = Shake128::new();
    h_no_0b.update(&chal2).update(&qs_check).update(&qs_proof);
    let h2_no_0b: [u8; 32] = h_no_0b.finalize();
    assert_eq!(to_hex(&h2_no_0b), "73ac9ba7f71aef6716b95069e92dbb8b053a0b085b11a93d8b9ccf562e2c4680");
    assert_ne!(h2, h2_no_0b, "0x0b domain byte must alter h2_digest");

    let w128f = cipherpow::solve_first(&h2, 120, 11);
    assert_eq!(w128f.ctr, 2452);
    assert_eq!(to_hex(&w128f.c0), "3b743891fb8f0d8efd0946947fd8f800");
    assert_eq!(to_hex(&w128f.c1), "3b64b5285a28c6553d633103401774c1");
    assert_eq!(to_hex(&w128f.delta), "40a9fef9ed025c98af5c75f570582000");
    assert!(cipherpow::verify(&h2, w128f.ctr, &w128f.delta, 120, 11));
    assert!(!cipherpow::verify(&h2_no_0b, w128f.ctr, &w128f.delta, 120, 11));

    let w128s = cipherpow::solve_first(&h2, 121, 10);
    assert_eq!(w128s.ctr, 1671);
    assert_eq!(to_hex(&w128s.c0), "7e5ad5b5015875293676bea5ee07d61d");
    assert_eq!(to_hex(&w128s.c1), "7e6ea8d5246c6b7530a3a0a57559ae46");
    assert_eq!(to_hex(&w128s.delta), "40fdcacaeaa02b3a9c6f779b53622000");
    assert!(cipherpow::verify(&h2, w128s.ctr, &w128s.delta, 121, 10));
    assert!(!cipherpow::verify(&h2_no_0b, w128s.ctr, &w128s.delta, 121, 10));

    for &(delta_bits, z, wit) in &[(120usize, 11usize, w128f), (121usize, 10usize, w128s)] {
        let mut bad_delta = wit.delta;
        bad_delta[0] ^= 1;
        assert!(!cipherpow::verify(&h2, wit.ctr, &bad_delta, delta_bits, z));
        assert!(!cipherpow::verify(&h2, wit.ctr.wrapping_add(1), &wit.delta, delta_bits, z));
    }
}
