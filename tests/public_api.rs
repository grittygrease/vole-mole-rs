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

//! External public-API integration tests verifying:
//! - Every Beullens compressed-key method on `act` and `ihat` (both `ov-Ip` and `ov-Ip+2`)
//!   is callable purely through public types and named error variants without importing private
//!   internals.
//! - Additive `Hardened128s` (`Em128s` + `ov-Ip+2`, frozen versions 102/103) coexists cleanly
//!   with `DefaultV1` (0/1) and `Hardened128f` (100/101).

use rand_core::{TryCryptoRng, TryRng};
use vole_mole::{
    DefaultV1, Hardened128f, Hardened128s, OvIp, OvIpPlus2, Suite, UovParams, V2Compact, V2Fast, V2Mole10, V2Ultra,
    act, ihat,
};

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

fn check_act_error_variants(err: act::Error) -> &'static str {
    match err {
        act::Error::KeyGenFailed => "key_gen_failed",
        act::Error::InvalidKey => "invalid_key",
        _ => "other",
    }
}

fn check_ihat_error_variants(err: ihat::Error) -> &'static str {
    match err {
        ihat::Error::KeyGenFailed => "key_gen_failed",
        ihat::Error::InvalidKey => "invalid_key",
        _ => "other",
    }
}

#[test]
fn public_beullens_api_act_and_ihat_ov_ip() {
    assert_eq!(check_act_error_variants(act::Error::KeyGenFailed), "key_gen_failed");
    assert_eq!(check_act_error_variants(act::Error::InvalidKey), "invalid_key");
    assert_eq!(check_ihat_error_variants(ihat::Error::KeyGenFailed), "key_gen_failed");
    assert_eq!(check_ihat_error_variants(ihat::Error::InvalidKey), "invalid_key");
    assert_eq!(act::BEULLENS_PUBLIC_KEY_BYTES, 43_364);
    assert_eq!(act::BEULLENS_SECRET_KEY_BYTES, 3_362);
    assert_eq!(ihat::BEULLENS_PUBLIC_KEY_BYTES, 43_364);
    assert_eq!(ihat::BEULLENS_SECRET_KEY_BYTES, 3_362);

    let mut rng = DetRng::new(0x1111_2222_3333_4444);

    // ACT ov-Ip: new_beullens_compressed, generate_beullens_compressed, compact sk/pk roundtrip.
    let seed = [0x2au8; act::SECRET_KEY_BYTES];
    let kp_det: act::BeullensKeyPair = act::SecretKey::new_beullens_compressed(&seed).unwrap();
    assert!(kp_det.attempts >= 1);
    let pk_from_cpk = act::PublicKey::from_beullens_compressed(&kp_det.compressed_public_key);
    assert_eq!(pk_from_cpk, *kp_det.secret_key.public_key());
    let repacked_cpk = pk_from_cpk.to_beullens_compressed().unwrap();
    assert_eq!(*repacked_cpk, *kp_det.compressed_public_key);

    let csk = kp_det.secret_key.to_beullens_secret_bytes();
    let sk_restored = act::SecretKey::from_beullens_secret_bytes(&csk, &kp_det.compressed_public_key).unwrap();
    assert_eq!(*sk_restored.public_key(), pk_from_cpk);

    // Tampered compact secret key and non-Beullens public key return Error::InvalidKey.
    let mut bad_csk = *csk;
    bad_csk[act::SECRET_KEY_BYTES] ^= 0x01;
    assert_eq!(
        act::SecretKey::from_beullens_secret_bytes(&bad_csk, &kp_det.compressed_public_key).unwrap_err(),
        act::Error::InvalidKey
    );
    let std_sk = act::SecretKey::new(&seed);
    assert_eq!(std_sk.public_key().to_beullens_compressed().unwrap_err(), act::Error::InvalidKey);

    let kp_gen: act::BeullensKeyPair = act::SecretKey::generate_beullens_compressed(&mut rng).unwrap();
    let ctx_iss: act::Context = *b"beullens-act-v1!";
    let cd: act::ChallengeDigest = [0x66; act::CHALLENGE_DIGEST_BYTES];
    let (pending, ireq) = act::issue_request(50, &ctx_iss, &mut rng).unwrap();
    let iresp = act::issue_response(&kp_gen.secret_key, &ireq, 50, &ctx_iss).unwrap();
    let pk_gen = act::PublicKey::from_beullens_compressed(&kp_gen.compressed_public_key);
    let tok = pending.finalize_issue(&pk_gen, &iresp).unwrap();
    let (ps, sreq) = tok.spend_request(&pk_gen, 15, &ctx_iss, &cd, &mut rng).unwrap();
    let sres = act::spend_response(&kp_gen.secret_key, &sreq, &ctx_iss, &cd, 2).unwrap();
    let tok2 = ps.finalize_spend(&pk_gen, &sres.response).unwrap();
    assert_eq!(tok2.balance(), Some(37));

    // IHAT ov-Ip: all Beullens methods and error variants.
    let ikp: ihat::BeullensKeyPair = ihat::SecretKey::new_beullens_compressed(&seed).unwrap();
    let ipk = ihat::PublicKey::from_beullens_compressed(&ikp.compressed_public_key);
    assert_eq!(ipk, *ikp.secret_key.public_key());
    assert_eq!(*ipk.to_beullens_compressed().unwrap(), *ikp.compressed_public_key);
    let icsk = ikp.secret_key.to_beullens_secret_bytes();
    let isk_restored = ihat::SecretKey::from_beullens_secret_bytes(&icsk, &ikp.compressed_public_key).unwrap();
    assert_eq!(*isk_restored.public_key(), ipk);

    let mut bad_icsk = *icsk;
    bad_icsk[ihat::SECRET_KEY_BYTES + 5] ^= 0x80;
    assert_eq!(
        ihat::SecretKey::from_beullens_secret_bytes(&bad_icsk, &ikp.compressed_public_key).unwrap_err(),
        ihat::Error::InvalidKey
    );
    let std_isk = ihat::SecretKey::new(&seed);
    assert_eq!(std_isk.public_key().to_beullens_compressed().unwrap_err(), ihat::Error::InvalidKey);

    let ikp_gen: ihat::BeullensKeyPair = ihat::SecretKey::generate_beullens_compressed(&mut rng).unwrap();
    let ipk_gen = ihat::PublicKey::from_beullens_compressed(&ikp_gen.compressed_public_key);
    let anchors = ihat::AnchorSet::new([&ipk, &ipk_gen]).unwrap();
    let ctx_red: ihat::Context = *b"beullens-ihat-rd";
    let cfg = ihat::RedeemConfig::new(&anchors, ctx_iss, ctx_red, 2).unwrap();
    let (ipending, iireq) = ihat::issue_request(&ctx_iss, &mut rng);
    let iiresp = ihat::issue_response(&ikp_gen.secret_key, &iireq, &ctx_iss).unwrap();
    let itok = ipending.finalize_issue(&ipk_gen, &iiresp).unwrap();
    let rreq = itok.redeem_request(&cfg, &cd, 0, &mut rng).unwrap();
    assert!(ihat::finalize_redeem(&cfg, &rreq, &cd).is_ok());
}

#[test]
fn hardened_128s_act_and_ihat_roundtrip_and_isolation() {
    assert_eq!(DefaultV1::ACT_VERSION, 0);
    assert_eq!(DefaultV1::IHAT_VERSION, 1);
    assert_eq!(Hardened128f::ACT_VERSION, 100);
    assert_eq!(Hardened128f::IHAT_VERSION, 101);
    assert_eq!(Hardened128s::ACT_VERSION, 102);
    assert_eq!(Hardened128s::IHAT_VERSION, 103);
    assert_eq!(OvIp::N, 119);
    assert_eq!(OvIpPlus2::N, 121);
    assert_eq!(act::hardened_128s::VERSION, 102);
    assert_eq!(act::hardened_128s::ISSUE_RESPONSE_BYTES, 121);
    assert_eq!(act::hardened_128s::SPEND_RESPONSE_BYTES, 129);
    assert_eq!(act::hardened_128s::TOKEN_BYTES, 177);
    assert_eq!(act::hardened_128s::BEULLENS_PUBLIC_KEY_BYTES, 43_278);
    assert_eq!(act::hardened_128s::BEULLENS_SECRET_KEY_BYTES, 3_452);
    assert_eq!(ihat::hardened_128s::VERSION, 103);
    assert_eq!(ihat::hardened_128s::ISSUE_RESPONSE_BYTES, 121);
    assert_eq!(ihat::hardened_128s::TOKEN_BYTES, 153);
    assert_eq!(ihat::hardened_128s::BEULLENS_PUBLIC_KEY_BYTES, 43_278);
    assert_eq!(ihat::hardened_128s::BEULLENS_SECRET_KEY_BYTES, 3_452);

    let mut rng = DetRng::new(0x5555_6666_7777_8888);
    let ctx_iss: act::Context = *b"hardened-128s-is";
    let ctx_red: ihat::Context = *b"hardened-128s-rd";
    let cd: act::ChallengeDigest = [0xab; act::CHALLENGE_DIGEST_BYTES];

    // ACT Hardened128s with Beullens ov-Ip+2 keypair and compact secret key recovery.
    let kp: act::hardened_128s::BeullensKeyPair =
        act::hardened_128s::SecretKey::generate_beullens_compressed(&mut rng).unwrap();
    let pk = act::hardened_128s::PublicKey::from_beullens_compressed(&kp.compressed_public_key);
    assert_eq!(*pk.to_beullens_compressed().unwrap(), *kp.compressed_public_key);
    let csk = kp.secret_key.to_beullens_secret_bytes();
    let sk = act::hardened_128s::SecretKey::from_beullens_secret_bytes(&csk, &kp.compressed_public_key).unwrap();

    let (pending, ireq) = act::hardened_128s::issue_request(100, &ctx_iss, &mut rng).unwrap();
    assert_eq!(ireq.len(), act::hardened_128s::ISSUE_REQUEST_BYTES);
    // Cross-suite isolation: DefaultV1 and Hardened128f must reject Hardened128s requests.
    let sk_v1 = act::SecretKey::generate(&mut rng);
    assert_eq!(act::issue_response(&sk_v1, &ireq, 100, &ctx_iss), Err(act::Error::InvalidRequest));
    assert_eq!(act::hardened::issue_response(&sk_v1, &ireq, 100, &ctx_iss), Err(act::Error::InvalidRequest));

    let iresp = act::hardened_128s::issue_response(&sk, &ireq, 100, &ctx_iss).unwrap();
    assert_eq!(iresp.len(), act::hardened_128s::ISSUE_RESPONSE_BYTES);
    let pending_rt = act::hardened_128s::pending_token_from_bytes(&pending.to_bytes(), &ctx_iss).unwrap();
    let tok = act::hardened_128s::finalize_issue(&pending_rt, &pk, &iresp).unwrap();
    let tok_rt = act::hardened_128s::Token::from_bytes(&tok.to_bytes()).unwrap();
    assert_eq!(tok_rt.balance(), Some(100));

    let (ps, sreq) = act::hardened_128s::spend_request(&tok_rt, &pk, 35, &ctx_iss, &cd, &mut rng).unwrap();
    assert_eq!(sreq.len(), act::hardened_128s::SPEND_REQUEST_BYTES);
    let (nf_unv, d_unv) = act::hardened_128s::parse_unverified_spend_request(&sreq).unwrap();
    assert_eq!(d_unv, 35);
    let sres = act::hardened_128s::spend_response(&sk, &sreq, &ctx_iss, &cd, 5).unwrap();
    assert_eq!(sres.nf, nf_unv);
    assert_eq!(sres.d, 35);
    assert_eq!(sres.response.len(), act::hardened_128s::SPEND_RESPONSE_BYTES);
    let ps_rt = act::hardened_128s::pending_spend_from_bytes(&ps.to_bytes(), &ctx_iss).unwrap();
    let tok2 = act::hardened_128s::finalize_spend(&ps_rt, &pk, &sres.response).unwrap();
    assert_eq!(tok2.balance(), Some(70));

    // IHAT Hardened128s with both Beullens ov-Ip+2 keys and shared-seed ov-Ip+2 AnchorSet.
    let ikp: ihat::hardened_128s::BeullensKeyPair =
        ihat::hardened_128s::SecretKey::generate_beullens_compressed(&mut rng).unwrap();
    let ipk_b = ihat::hardened_128s::PublicKey::from_beullens_compressed(&ikp.compressed_public_key);
    let icsk = ikp.secret_key.to_beullens_secret_bytes();
    let isk_b = ihat::hardened_128s::SecretKey::from_beullens_secret_bytes(&icsk, &ikp.compressed_public_key).unwrap();
    let anchors_b = ihat::hardened_128s::AnchorSet::new([&ipk_b]).unwrap();
    let cfg_b = ihat::hardened_128s::RedeemConfig::new(&anchors_b, ctx_iss, ctx_red, 3).unwrap();
    let (ipend_b, iireq_b) = ihat::hardened_128s::issue_request(&ctx_iss, &mut rng);
    let iiresp_b = ihat::hardened_128s::issue_response(&isk_b, &iireq_b, &ctx_iss).unwrap();
    let itok_b = ihat::hardened_128s::finalize_issue(&ipend_b, &ipk_b, &iiresp_b).unwrap();
    let rreq_b = ihat::hardened_128s::redeem_request(&itok_b, &cfg_b, &cd, 1, &mut rng).unwrap();
    assert_eq!(rreq_b.len(), ihat::hardened_128s::redeem_request_bytes(1));
    let nf_b = ihat::hardened_128s::finalize_redeem(&cfg_b, &rreq_b, &cd).unwrap();
    assert_eq!(ihat::hardened_128s::parse_unverified_redeem_request(&cfg_b, &rreq_b), Ok(nf_b));

    // Shared-seed ov-Ip+2 AnchorSet (N = 5) via from_shared_seed_p3s and from_shared_seed_keys.
    let pk_seed = [0x9du8; ihat::PK_SEED_BYTES];
    let sks: Vec<ihat::hardened_128s::SecretKey> =
        (0..5).map(|_| ihat::hardened_128s::SecretKey::generate_with_pk_seed(&pk_seed, &mut rng)).collect();
    let anchors_keys =
        ihat::hardened_128s::AnchorSet::from_shared_seed_keys(sks.iter().map(|s| s.public_key())).unwrap();
    let anchors_p3s =
        ihat::hardened_128s::AnchorSet::from_shared_seed_p3s(&pk_seed, sks.iter().map(|s| s.public_key().p3_bytes()))
            .unwrap();
    assert!(anchors_keys.is_shared_seed());
    assert!(anchors_p3s.is_shared_seed());
    let cfg_keys = ihat::hardened_128s::RedeemConfig::new(&anchors_keys, ctx_iss, ctx_red, 4).unwrap();
    let cfg_p3s = ihat::hardened_128s::RedeemConfig::new(&anchors_p3s, ctx_iss, ctx_red, 4).unwrap();

    let (ipend, iireq) = ihat::hardened_128s::issue_request(&ctx_iss, &mut rng);
    let iiresp = ihat::hardened_128s::issue_response(&sks[3], &iireq, &ctx_iss).unwrap();
    let ipend_rt = ihat::hardened_128s::pending_token_from_bytes(&ipend.to_bytes(), &ctx_iss).unwrap();
    let itok = ihat::hardened_128s::finalize_issue(&ipend_rt, sks[3].public_key(), &iiresp).unwrap();
    let itok_rt = ihat::hardened_128s::Token::from_bytes(&itok.to_bytes()).unwrap();
    let rreq = ihat::hardened_128s::redeem_request(&itok_rt, &cfg_keys, &cd, 2, &mut rng).unwrap();
    assert_eq!(rreq.len(), ihat::hardened_128s::checked_redeem_request_bytes(5).unwrap());
    let nf1 = ihat::hardened_128s::finalize_redeem(&cfg_keys, &rreq, &cd).unwrap();
    let nf2 = ihat::hardened_128s::finalize_redeem(&cfg_p3s, &rreq, &cd).unwrap();
    assert_eq!(nf1, nf2);
}

#[test]
fn v2_d32_research_suites_act_and_ihat_roundtrips() {
    assert_eq!(
        (V2Fast::ACT_VERSION, V2Fast::IHAT_VERSION, V2Fast::QS_DEGREE, V2Fast::CIPHERPOW_EXTRA_Z),
        (110, 111, 32, 5)
    );
    assert_eq!(
        (V2Compact::ACT_VERSION, V2Compact::IHAT_VERSION, V2Compact::QS_DEGREE, V2Compact::CIPHERPOW_EXTRA_Z),
        (112, 113, 32, 5)
    );
    assert_eq!(
        (V2Mole10::ACT_VERSION, V2Mole10::IHAT_VERSION, V2Mole10::QS_DEGREE, V2Mole10::CIPHERPOW_EXTRA_Z),
        (114, 115, 32, 5)
    );
    assert_eq!(
        (V2Ultra::ACT_VERSION, V2Ultra::IHAT_VERSION, V2Ultra::QS_DEGREE, V2Ultra::CIPHERPOW_EXTRA_Z),
        (116, 117, 32, 5)
    );

    // Proof size monotonic shrink across V2Fast -> V2Compact -> V2Mole10 -> V2Ultra on spend and redeem(64).
    const {
        assert!(act::v2_fast::SPEND_REQUEST_BYTES < act::SPEND_REQUEST_BYTES);
        assert!(act::v2_compact::SPEND_REQUEST_BYTES < act::v2_fast::SPEND_REQUEST_BYTES);
        assert!(act::v2_mole10::SPEND_REQUEST_BYTES < act::v2_compact::SPEND_REQUEST_BYTES);
        assert!(act::v2_ultra::SPEND_REQUEST_BYTES < act::v2_mole10::SPEND_REQUEST_BYTES);
    };
    assert!(ihat::v2_fast::redeem_request_bytes(64) < ihat::redeem_request_bytes(64));
    assert!(ihat::v2_compact::redeem_request_bytes(64) < ihat::v2_fast::redeem_request_bytes(64));
    assert!(ihat::v2_mole10::redeem_request_bytes(64) < ihat::v2_compact::redeem_request_bytes(64));
    assert!(ihat::v2_ultra::redeem_request_bytes(64) < ihat::v2_mole10::redeem_request_bytes(64));

    let mut rng = DetRng::new(0x2026_0032_0001_0009);
    let ctx_iss: act::Context = *b"v2-d32-iss-ctx00";
    let ctx_red: ihat::Context = *b"v2-d32-red-ctx00";
    let cd: act::ChallengeDigest = [0xcd; act::CHALLENGE_DIGEST_BYTES];

    let act_sk = act::v2_fast::SecretKey::generate(&mut rng);
    let act_pk = act_sk.public_key();
    let pk_seed = [0x7eu8; ihat::PK_SEED_BYTES];
    let ihat_sks: Vec<ihat::v2_fast::SecretKey> =
        (0..5).map(|_| ihat::v2_fast::SecretKey::generate_with_pk_seed(&pk_seed, &mut rng)).collect();
    let anchors = ihat::v2_fast::AnchorSet::from_shared_seed_keys(ihat_sks.iter().map(|s| s.public_key())).unwrap();
    let cfg = ihat::v2_fast::RedeemConfig::new(&anchors, ctx_iss, ctx_red, 4).unwrap();

    macro_rules! run_v2_suite {
        ($act_mod:ident, $ihat_mod:ident, $act_ver:expr, $ihat_ver:expr) => {{
            assert_eq!(act::$act_mod::VERSION, $act_ver);
            assert_eq!(ihat::$ihat_mod::VERSION, $ihat_ver);

            // ACT issue + spend.
            let (pending, ireq) = act::$act_mod::issue_request(80, &ctx_iss, &mut rng).unwrap();
            assert_eq!(ireq.len(), act::$act_mod::ISSUE_REQUEST_BYTES);
            let iresp = act::$act_mod::issue_response(&act_sk, &ireq, 80, &ctx_iss).unwrap();
            let tok = act::$act_mod::finalize_issue(&pending, act_pk, &iresp).unwrap();
            let (ps, sreq) = act::$act_mod::spend_request(&tok, act_pk, 25, &ctx_iss, &cd, &mut rng).unwrap();
            assert_eq!(sreq.len(), act::$act_mod::SPEND_REQUEST_BYTES);
            let sres = act::$act_mod::spend_response(&act_sk, &sreq, &ctx_iss, &cd, 3).unwrap();
            let tok2 = act::$act_mod::finalize_spend(&ps, act_pk, &sres.response).unwrap();
            assert_eq!(tok2.balance(), Some(58));

            // IHAT issue + redeem (N = 5 shared-seed AnchorSet).
            let (ipend, iireq) = ihat::$ihat_mod::issue_request(&ctx_iss, &mut rng);
            assert_eq!(iireq.len(), ihat::$ihat_mod::ISSUE_REQUEST_BYTES);
            let iiresp = ihat::$ihat_mod::issue_response(&ihat_sks[2], &iireq, &ctx_iss).unwrap();
            let itok = ihat::$ihat_mod::finalize_issue(&ipend, ihat_sks[2].public_key(), &iiresp).unwrap();
            let rreq = ihat::$ihat_mod::redeem_request(&itok, &cfg, &cd, 1, &mut rng).unwrap();
            assert_eq!(rreq.len(), ihat::$ihat_mod::redeem_request_bytes(5));
            let nf = ihat::$ihat_mod::finalize_redeem(&cfg, &rreq, &cd).unwrap();
            assert_eq!(ihat::$ihat_mod::parse_unverified_redeem_request(&cfg, &rreq), Ok(nf));
        }};
    }

    run_v2_suite!(v2_fast, v2_fast, 110, 111);
    run_v2_suite!(v2_compact, v2_compact, 112, 113);
    run_v2_suite!(v2_mole10, v2_mole10, 114, 115);
    run_v2_suite!(v2_ultra, v2_ultra, 116, 117);

    // Cross-suite isolation: V2Fast proof must be rejected by V2Compact/Hardened128s.
    let (_p, ireq_fast) = act::v2_fast::issue_request(10, &ctx_iss, &mut rng).unwrap();
    assert_eq!(act::v2_compact::issue_response(&act_sk, &ireq_fast, 10, &ctx_iss), Err(act::Error::InvalidRequest));
    assert_eq!(act::hardened_128s::issue_response(&act_sk, &ireq_fast, 10, &ctx_iss), Err(act::Error::InvalidRequest));
}
