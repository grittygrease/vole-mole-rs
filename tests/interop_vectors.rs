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

//! External integration tests verifying pinned cross-language interop vectors and additive
//! suite coexistence (DefaultV1 alongside Hardened128f).

use getrandom::{SysRng, rand_core::UnwrapErr};
use vole_mole::{DefaultV1, Hardened128f, Suite, act, cipherpow, ihat};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn from_hex<const N: usize>(s: &str) -> [u8; N] {
    assert_eq!(s.len(), 2 * N);
    let mut out = [0u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
    }
    out
}

#[test]
fn cipherpow_0x0b_pinned_interop_vectors() {
    let chal2 = [0x11u8; 56];
    let qs_check = [0x22u8; 16];
    let qs_proof = [0x33u8; 128];

    let h2 = cipherpow::h2_digest(&chal2, &qs_check, &qs_proof);
    assert_eq!(hex(&h2), "fc66821d9b8450fcd490f001ba9a3419dcd4e7feed465a0210155fa07476bfb4");

    let params = cipherpow::derive_params(&h2);
    assert_eq!(hex(&params.k0), "f877e2582678dc6fb1e1571c9c0d8f57");
    assert_eq!(hex(&params.k1), "9d0381423e0136cc45507a4e5766ac96");
    assert_eq!(hex(&params.p0), "00000000edad331c9f5638623fe20b75");
    assert_eq!(hex(&params.p1), "00000000e76ff5719a62a9ef4eb61441");
    assert_eq!(params.k0[0] & 1, 0);
    assert_eq!(params.k1[0] & 1, 1);
    assert_eq!(params.p0[4] & 1, 1);
    assert_eq!(params.p1[4] & 1, 1);

    // 128f d = 9: DELTA_BITS = 120, z = (128 - 120) + 3 = 11.
    let w128f = cipherpow::solve_first(&h2, 120, 11);
    assert_eq!(w128f.ctr, 2452);
    assert_eq!(hex(&w128f.c0), "3b743891fb8f0d8efd0946947fd8f800");
    assert_eq!(hex(&w128f.c1), "3b64b5285a28c6553d633103401774c1");
    assert_eq!(hex(&w128f.delta), "40a9fef9ed025c98af5c75f570582000");
    assert!(cipherpow::verify(&h2, w128f.ctr, &w128f.delta, 120, 11));

    // 128s d = 9: DELTA_BITS = 121, z = (128 - 121) + 3 = 10.
    let w128s = cipherpow::solve_first(&h2, 121, 10);
    assert_eq!(w128s.ctr, 1671);
    assert_eq!(hex(&w128s.c0), "7e5ad5b5015875293676bea5ee07d61d");
    assert_eq!(hex(&w128s.c1), "7e6ea8d5246c6b7530a3a0a57559ae46");
    assert_eq!(hex(&w128s.delta), "40fdcacaeaa02b3a9c6f779b53622000");
    assert!(cipherpow::verify(&h2, w128s.ctr, &w128s.delta, 121, 10));

    // Negative check: omitting FAEST H_2^3 0x0b yields a different h2_digest and fails verification.
    let h2_no_0b: [u8; 32] = from_hex("73ac9ba7f71aef6716b95069e92dbb8b053a0b085b11a93d8b9ccf562e2c4680");
    assert_ne!(h2, h2_no_0b);
    assert!(!cipherpow::verify(&h2_no_0b, w128f.ctr, &w128f.delta, 120, 11));
    assert!(!cipherpow::verify(&h2_no_0b, w128s.ctr, &w128s.delta, 121, 10));
}

#[test]
fn additive_suites_coexist_with_frozen_versions_and_selector_cla_sizes() {
    assert_eq!(DefaultV1::ACT_VERSION, 0);
    assert_eq!(DefaultV1::IHAT_VERSION, 1);
    assert_eq!(Hardened128f::ACT_VERSION, 100);
    assert_eq!(Hardened128f::IHAT_VERSION, 101);
    assert_eq!(act::VERSION, 0);
    assert_eq!(ihat::VERSION, 1);
    assert_eq!(act::hardened::VERSION, 100);
    assert_eq!(ihat::hardened::VERSION, 101);

    // 8-bit CLA saves 14 carry witness bytes = 14 * 17 = 238 proof bytes on Em128f.
    assert_eq!(act::SPEND_REQUEST_BYTES - act::hardened::SPEND_REQUEST_BYTES, 238);
    // Binary-tree selector uses 1 byte for all 2 <= N <= 64 (saving 7 bytes = 119 proof bytes at N = 64).
    assert_eq!(ihat::hardened::redeem_request_bytes(2), ihat::hardened::redeem_request_bytes(5));
    assert_eq!(ihat::hardened::redeem_request_bytes(5), ihat::hardened::redeem_request_bytes(64));
    assert_eq!(ihat::redeem_request_bytes(64) - ihat::hardened::redeem_request_bytes(64), 119);

    // Exercise public hardened ACT (including CLA overflow and boundary inputs) and IHAT (N = 2, 5, 64).
    let mut rng = UnwrapErr(SysRng);
    let act_ctx: act::Context = *b"interop-act-ctx0";
    let act_cd: act::ChallengeDigest = [0x12; act::CHALLENGE_DIGEST_BYTES];
    let act_sk = act::SecretKey::generate(&mut rng);
    let act_pk = act_sk.public_key();

    // Case 1: a = 0x0102030405060708, b = 0xFEFDFCFBFAF9F8F7 (sum = u64::MAX, carry_byte = 0x00).
    let (p_init, req_init) = act::hardened::issue_request(0x0102_0304_0506_0708, &act_ctx, &mut rng).unwrap();
    let resp_init = act::hardened::issue_response(&act_sk, &req_init, 0x0102_0304_0506_0708, &act_ctx).unwrap();
    let tok_init = act::hardened::finalize_issue(&p_init, act_pk, &resp_init).unwrap();
    let (p_sp0, req_sp0) = act::hardened::spend_request(&tok_init, act_pk, 0, &act_ctx, &act_cd, &mut rng).unwrap();
    let res_sp0 = act::hardened::spend_response(&act_sk, &req_sp0, &act_ctx, &act_cd, 0xFEFD_FCFB_FAF9_F8F7).unwrap();
    let tok_mid = act::hardened::finalize_spend(&p_sp0, act_pk, &res_sp0.response).unwrap();
    assert_eq!(tok_mid.balance(), Some(u64::MAX));

    // Spend 0 with refund = 1 so next token has (t = u64::MAX, x = 1) -> CLA overflow carry_byte = 0xFF!
    let (p_sp1, req_sp1) = act::hardened::spend_request(&tok_mid, act_pk, 0, &act_ctx, &act_cd, &mut rng).unwrap();
    let res_sp1 = act::hardened::spend_response(&act_sk, &req_sp1, &act_ctx, &act_cd, 1).unwrap();
    let tok_ovf = act::hardened::finalize_spend(&p_sp1, act_pk, &res_sp1.response).unwrap();
    let (p_sp2, req_sp2) = act::hardened::spend_request(&tok_ovf, act_pk, 1, &act_ctx, &act_cd, &mut rng).unwrap();
    let res_sp2 = act::hardened::spend_response(&act_sk, &req_sp2, &act_ctx, &act_cd, 0).unwrap();
    let tok_end = act::hardened::finalize_spend(&p_sp2, act_pk, &res_sp2.response).unwrap();
    assert_eq!(tok_end.balance(), Some(u64::MAX));

    // Exercise public hardened IHAT across N = 2, 5, 64 with shared-seed AnchorSet.
    let ihat_ctx_iss: ihat::Context = *b"interop-ihat-is0";
    let ihat_ctx_red: ihat::Context = *b"interop-ihat-rd0";
    let ihat_cd: ihat::ChallengeDigest = [0x34; ihat::CHALLENGE_DIGEST_BYTES];
    let pk_seed = [0x7Au8; ihat::PK_SEED_BYTES];
    let sks: Vec<ihat::SecretKey> = (0..64usize)
        .map(|u| {
            let mut b = [0x50u8; ihat::SECRET_KEY_BYTES];
            b[0] = u as u8;
            ihat::SecretKey::new_with_pk_seed(&b, &pk_seed)
        })
        .collect();
    for &(n, idx) in &[(2usize, 1usize), (5, 3), (64, 63)] {
        let anchors = ihat::AnchorSet::from_shared_seed_keys(sks[..n].iter().map(|sk| sk.public_key())).unwrap();
        let (p, ireq) = ihat::hardened::issue_request(&ihat_ctx_iss, &mut rng);
        let iresp = ihat::hardened::issue_response(&sks[idx], &ireq, &ihat_ctx_iss).unwrap();
        let tok = ihat::hardened::finalize_issue(&p, sks[idx].public_key(), &iresp).unwrap();
        let cfg = ihat::RedeemConfig::new(&anchors, ihat_ctx_iss, ihat_ctx_red, 2).unwrap();
        let rreq = ihat::hardened::redeem_request(&tok, &cfg, &ihat_cd, 1, &mut rng).unwrap();
        assert!(ihat::hardened::finalize_redeem(&cfg, &rreq, &ihat_cd).is_ok());
        // Cross-suite verification with DefaultV1 must reject.
        assert_eq!(ihat::finalize_redeem(&cfg, &rreq, &ihat_cd), Err(ihat::Error::InvalidRequest));
    }
}
