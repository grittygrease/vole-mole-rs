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

use super::*;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn hash_hex(b: &[u8]) -> String {
    let mut h = [0u8; 32];
    shake256(&[b], &mut h);
    hex(&h)
}

struct Kat {
    seed: [u8; 32],
    cpk: &'static str,
    sk: &'static str,
    epk: &'static str,
    preimages: [&'static str; 2],
    eval_x: &'static str,
}

fn kats() -> [Kat; 2] {
    let mut seed0 = [0u8; 32];
    for (i, b) in seed0.iter_mut().enumerate() {
        *b = i as u8;
    }
    [
        Kat {
            seed: seed0,
            cpk: "653c9d53d5c0f3f96d8fa74bbd9eeb036230d9dbb8831011989e1b0d20c72bb2",
            sk: "8b25118fbbcc4bde0c2a7e71770aa6aa26808f59cf2b674f82a678c8a64dff0c",
            epk: "6018df56bd1453d3457e39f2959915e19334bf6a38e8aa103b8f2557d212d90b",
            preimages: [
                "d8fa7835b24395789dff24f126e817fe3f35bf5b3961615a0811bd5902d4a1d8abbba6ab4a04fc225284572bc9f9c57edf892eaa42bea1844682682e555d0823d6a0cf149bfec2e419d6c970b71e5734f1785115146461787800be7d6ed1496bfb555d00fd0e0643cc554e5497e7ac189d60cd6a0b4bf2",
                "96a26b4e8e316717b88c8439d660892c43ec6e2d76358c8cab5877442636142eddee14a4c9d0112a3d3f3ec85ff8786af6fcae7dfaf2260af6f5cc0c7712375ef9985e138bb7f427cd166e25b8fe4d3c74a6a370b33fa76dbc956e92bff804d4acf2d15089dbdbc7088dfe89f8cb67207046e76e1a03f2",
            ],
            eval_x: "ae8f8eea4504ef9378f436b421f9f4a526cd19d7d9f6ee2688fc7c89ee8fc44e2f3ec83331e06e18fa7bfc89db",
        },
        Kat {
            seed: [0xab; 32],
            cpk: "6596449ed938c173b616fbc09da600d9093421318495020defa3f0b951e11944",
            sk: "b65756a23df65c289ba80b2c36d742de8736755fe94091ec45b8dee1e5c579f5",
            epk: "2b803724a880a51501b3122076788bdc1afe5d32034bcb19380db00efd586238",
            preimages: [
                "e56cbb6b900e0c47a483ec593fe71825ccd4dec234ef98697c7211976c6dd21d7164abe311c5cd9fec7de1ee2d483f920f9f6a452922e864266f6f13a3c1c7906320419573e5580516954d3fc0db8213577b644f075a1e9ce6b32412916ca54ce0d2bf57881d83d7e410a68cfa7d8da81bc9eb90a79054",
                "35f06e5a4ac61b27a9688a1101a73621134aeb639330ba1aa3b6294e04b1882a9f3d0450f2c5ca6338870dee8144284990af29459702d8f3a6caf8ac91c46e33e88233cf6c6aa3ed6036f03713b350f059fa42860c360e7c901ecfcde68d2aab865657445e8dedbdea63802a3bece4cdd9affa29e97140",
            ],
            eval_x: "7c09c0eedbf9fbadd03ac69e634ee2cd0719f0753659a6d439365478a5618b2038fd3079a1046e88affaa08b49",
        },
    ]
}

fn kat_target(t: usize) -> Target {
    core::array::from_fn(|i| (t * 101 + i * 7 + 3) as u8)
}

fn kat_x() -> Preimage {
    core::array::from_fn(|i| (i * 13 + 5) as u8)
}

/// Hash of pqov's sk_t: sk_seed || O || P1 || S.
fn sk_hash(sk: &SecretKey, pk: &PublicKey) -> String {
    let mut h = [0u8; 32];
    shake256(&[&sk.sk_seed, &sk.o[..], &pk.expanded[..P1_BYTES], &sk.s], &mut h);
    hex(&h)
}

fn check_kats<B: Backend>() {
    for kat in kats() {
        let (sk, key_pair_pk) = keygen::<B, OvIp>(&kat.seed);
        assert_eq!(hash_hex(key_pair_pk.bytes()), kat.cpk);
        assert_eq!(sk_hash(&sk, &key_pair_pk), kat.sk);
        assert_eq!(hash_hex(key_pair_pk.expanded()), kat.epk);
        let pk = PublicKey::<OvIp>::new(key_pair_pk.bytes());
        assert_eq!(pk.digest(), key_pair_pk.digest());
        assert_eq!(hash_hex(pk.expanded()), kat.epk);
        assert_eq!(hex(pk.digest()), kat.cpk);
        for (t, expected) in kat.preimages.iter().enumerate() {
            let target = kat_target(t);
            let w = derive_preimage::<B, OvIp>(&sk, &pk, &target).unwrap();
            assert_eq!(hex(&w), *expected);
            assert_eq!(eval::<B, OvIp>(pk.expanded(), &w), target);
        }
        assert_eq!(hex(&eval::<B, OvIp>(pk.expanded(), &kat_x())), kat.eval_x);
    }
}

#[test]
fn uov_kat_native() {
    check_kats::<Native>();
}

#[test]
fn uov_kat_soft() {
    check_kats::<soft::Soft>();
}

#[test]
fn uov_public_api() {
    let mut sk_bytes = [0; SECRET_KEY_BYTES];
    getrandom::fill(&mut sk_bytes).unwrap();
    let (sk, key_pair_pk) = key_pair(&sk_bytes);
    let pk = PublicKey::new(key_pair_pk.bytes());
    assert_eq!(pk.bytes(), key_pair_pk.bytes());
    assert_eq!(pk.expanded(), key_pair_pk.expanded());
    assert_eq!(pk.digest(), key_pair_pk.digest());
    for t in 0..8u8 {
        let target = [t; M];
        let w = sk.derive_preimage(&pk, &target).unwrap();
        assert_eq!(pk.eval(&w), target);
    }
}

#[test]
fn uov_for_each_monomial_matches_eval() {
    let (_, pk) = key_pair(&[7; 32]);
    let x = kat_x();
    let mut y = [0u8; M];
    let mut count = 0;
    for_each_monomial::<OvIp>(pk.expanded(), |i, j, c| {
        let xij = gf_mul(x[i], x[j]);
        for k in 0..M {
            y[k] ^= gf_mul(c[k], xij);
        }
        count += 1;
    });
    assert_eq!(count, N * (N + 1) / 2);
    assert_eq!(y, pk.eval(&x));
}

#[test]
fn uov_gf_inv() {
    assert_eq!(gf_inv::<Native>(0), 0);
    for a in 1..=255u8 {
        assert_eq!(gf_mul(a, gf_inv::<Native>(a)), 1);
        assert_eq!(gf_inv::<soft::Soft>(a), gf_inv::<Native>(a));
    }
}

#[test]
fn uov_solve_singular() {
    let l = [0u8; O * M];
    assert!(solve::<Native>(&l, &[1; M]).is_none());
}

/// Regression test for shared-seed vinegar domain separation:
/// Two keys derived from the SAME `sk_seed` under two distinct `pk_seed` values signing the SAME
/// `target` must produce distinct vinegar seeds, distinct recovered raw vinegar vectors `v`, and
/// distinct vinegar halves `preimage[..V]`, while standard `key_pair` stays identical to pqov KATs.
#[test]
fn shared_pk_seed_domain_separates_vinegar_and_preserves_standard_kat() {
    let kat0 = &kats()[0];
    let sk_seed = kat0.seed;
    let pk_seed_a = [0x11u8; PK_SEED_BYTES];
    let pk_seed_b = [0x22u8; PK_SEED_BYTES];
    let target = kat_target(0);

    let (sk_a, pk_a) = key_pair_with_pk_seed_for::<OvIp>(&sk_seed, &pk_seed_a);
    let (sk_b, pk_b) = key_pair_with_pk_seed_for::<OvIp>(&sk_seed, &pk_seed_b);

    assert_ne!(sk_a.sk_seed, sk_b.sk_seed, "vinegar seeds must be domain-separated by pk_seed");
    assert_ne!(sk_a.sk_seed, sk_seed, "shared-pk-seed vinegar seed must not equal raw sk_seed");
    assert_ne!(sk_b.sk_seed, sk_seed, "shared-pk-seed vinegar seed must not equal raw sk_seed");

    let sig_a = sk_a.derive_preimage(&pk_a, &target).unwrap();
    let sig_b = sk_b.derive_preimage(&pk_b, &target).unwrap();
    assert_eq!(pk_a.eval(&sig_a), target);
    assert_eq!(pk_b.eval(&sig_b), target);
    assert_ne!(&sig_a[..V], &sig_b[..V], "vinegar halves preimage[..V] must be distinct");

    // Also recover raw vinegar vectors v = preimage[..V] ^ (O * preimage[V..]) and confirm distinctness.
    let mut ox_a = [0u8; V];
    let mut ox_b = [0u8; V];
    lincomb_long::<Native>(&mut ox_a, &sk_a.o, &sig_a[V..]);
    lincomb_long::<Native>(&mut ox_b, &sk_b.o, &sig_b[V..]);
    let raw_v_a: [u8; V] = core::array::from_fn(|k| sig_a[k] ^ ox_a[k]);
    let raw_v_b: [u8; V] = core::array::from_fn(|k| sig_b[k] ^ ox_b[k]);
    assert_ne!(raw_v_a, raw_v_b, "raw vinegar vectors must be distinct across pk_seed values");

    // Standard key_pair stays byte-identical to pqov KATs.
    let (sk_std, pk_std) = key_pair(&sk_seed);
    assert_eq!(sk_std.sk_seed, sk_seed);
    assert_eq!(hex(&sk_std.derive_preimage(&pk_std, &target).unwrap()), kat0.preimages[0]);
}

/// Regression test for Beullens vinegar domain separation (P0-1) + full Beullens roundtrip
/// across both `OvIp` and `OvIpPlus2`.
fn check_beullens_suite<U: UovParams>() {
    let sk_seed = [0x42u8; SECRET_KEY_BYTES];
    let target = kat_target(0);

    let (sk_std, pk_std) = key_pair_for::<U>(&sk_seed);
    let out = key_pair_beullens_for::<U>(&sk_seed).expect("beullens keygen");
    let (sk_beu, pk_beu, cpk, attempts) = (out.sk, out.pk, out.compressed_pk, out.attempts);
    assert!(attempts >= 1);

    // P0-1: standard vs Beullens keys from the same sk_seed must produce distinct vinegar vectors!
    assert_ne!(sk_std.sk_seed, sk_beu.sk_seed, "beullens vinegar seed must differ from raw sk_seed");
    let sig_std = sk_std.derive_preimage(&pk_std, &target).unwrap();
    let sig_beu = sk_beu.derive_preimage(&pk_beu, &target).unwrap();
    assert_eq!(pk_std.eval(&sig_std), target);
    assert_eq!(pk_beu.eval(&sig_beu), target);
    assert_ne!(&sig_std.as_ref()[..U::V], &sig_beu.as_ref()[..U::V]);

    let mut ox_std = vec![0u8; U::V];
    let mut ox_beu = vec![0u8; U::V];
    lincomb_long::<Native>(&mut ox_std, &sk_std.o, &sig_std.as_ref()[U::V..]);
    lincomb_long::<Native>(&mut ox_beu, &sk_beu.o, &sig_beu.as_ref()[U::V..]);
    let raw_v_std: Vec<u8> = (0..U::V).map(|k| sig_std.as_ref()[k] ^ ox_std[k]).collect();
    let raw_v_beu: Vec<u8> = (0..U::V).map(|k| sig_beu.as_ref()[k] ^ ox_beu[k]).collect();
    assert_ne!(raw_v_std, raw_v_beu, "raw vinegar vectors must be distinct between standard and Beullens keys");

    // Public-key expansion & re-packing roundtrip.
    let pk_re = PublicKey::<U>::from_beullens_compressed(&cpk);
    assert_eq!(pk_re.bytes(), pk_beu.bytes());
    assert_eq!(pk_re.expanded(), pk_beu.expanded());
    assert_eq!(pk_re.digest(), pk_beu.digest());
    let repacked = pk_re.to_beullens_compressed().unwrap();
    assert_eq!((*repacked).as_ref(), (*cpk).as_ref());
    // Ordinary non-Beullens public key must fail to_beullens_compressed.
    assert!(pk_std.to_beullens_compressed().is_err());

    // Compact secret-key roundtrip produces identical signatures and rejects tampered keys.
    let csk = sk_beu.to_beullens_secret_bytes();
    let sk_re = SecretKey::<U>::from_beullens_secret_bytes(&csk, &pk_re).unwrap();
    assert_eq!(sk_re.derive_preimage(&pk_re, &target).unwrap(), sig_beu);
    let mut bad_csk = *csk;
    bad_csk.as_mut()[SECRET_KEY_BYTES] ^= 1;
    assert!(SecretKey::<U>::from_beullens_secret_bytes(&bad_csk, &pk_re).is_err());

    // Oil isotropy and rank-deficiency / retry-exhaustion checks.
    assert!(beullens::verify_oil_isotropy::<U>(&sk_beu, &pk_beu, &[0x5Au8; O]));
    beullens::check_rank_deficiency_and_retry_exhaustion::<U>();
}

#[test]
fn uov_beullens_ov_ip_and_ov_ip_plus_2() {
    check_beullens_suite::<OvIp>();
    check_beullens_suite::<OvIpPlus2>();
}

/// Regression test for cross-parameter vinegar domain separation: deriving `OvIp` and `OvIpPlus2`
/// keys from the same `(pk_seed, sk_seed)` (both shared-seed and Beullens keygen) must produce
/// distinct `sk_seed` values and distinct vinegar vectors on the same target.
#[test]
fn cross_parameter_vinegar_seed_domain_separation() {
    let sk_seed = [0x37u8; SECRET_KEY_BYTES];
    let pk_seed = [0x9au8; PK_SEED_BYTES];
    let target = kat_target(0);

    // 1. Shared-seed keygen across OvIp vs OvIpPlus2 with identical (pk_seed, sk_seed).
    let (sk_ip, pk_ip) = key_pair_with_pk_seed_for::<OvIp>(&sk_seed, &pk_seed);
    let (sk_ip2, pk_ip2) = key_pair_with_pk_seed_for::<OvIpPlus2>(&sk_seed, &pk_seed);
    assert_ne!(sk_ip.sk_seed, sk_ip2.sk_seed, "OvIp and OvIpPlus2 shared-seed vinegar seeds must differ");
    assert_ne!(&sk_ip.o[..], &sk_ip2.o[..OvIp::O_BYTES], "OvIp and OvIpPlus2 oil matrices must differ");

    let sig_ip = sk_ip.derive_preimage(&pk_ip, &target).unwrap();
    let sig_ip2 = sk_ip2.derive_preimage(&pk_ip2, &target).unwrap();
    assert_eq!(pk_ip.eval(&sig_ip), target);
    assert_eq!(pk_ip2.eval(&sig_ip2), target);
    assert_ne!(&sig_ip[..OvIp::V], &sig_ip2[..OvIp::V]);

    let mut ox_ip = vec![0u8; OvIp::V];
    let mut ox_ip2 = vec![0u8; OvIpPlus2::V];
    lincomb_long::<Native>(&mut ox_ip, &sk_ip.o, &sig_ip[OvIp::V..]);
    lincomb_long::<Native>(&mut ox_ip2, &sk_ip2.o, &sig_ip2[OvIpPlus2::V..]);
    let raw_v_ip: Vec<u8> = (0..OvIp::V).map(|k| sig_ip[k] ^ ox_ip[k]).collect();
    let raw_v_ip2: Vec<u8> = (0..OvIp::V).map(|k| sig_ip2[k] ^ ox_ip2[k]).collect();
    assert_ne!(raw_v_ip, raw_v_ip2, "raw vinegar prefix must differ across OvIp and OvIpPlus2");

    // 2. Beullens keygen across OvIp vs OvIpPlus2 with identical sk_seed.
    let beu_ip = key_pair_beullens_for::<OvIp>(&sk_seed).expect("beullens OvIp");
    let beu_ip2 = key_pair_beullens_for::<OvIpPlus2>(&sk_seed).expect("beullens OvIpPlus2");
    assert_ne!(beu_ip.sk.sk_seed, beu_ip2.sk.sk_seed, "Beullens OvIp and OvIpPlus2 vinegar seeds must differ");

    let bsig_ip = beu_ip.sk.derive_preimage(&beu_ip.pk, &target).unwrap();
    let bsig_ip2 = beu_ip2.sk.derive_preimage(&beu_ip2.pk, &target).unwrap();
    assert_eq!(beu_ip.pk.eval(&bsig_ip), target);
    assert_eq!(beu_ip2.pk.eval(&bsig_ip2), target);
    assert_ne!(&bsig_ip[..OvIp::V], &bsig_ip2[..OvIp::V]);

    let mut box_ip = vec![0u8; OvIp::V];
    let mut box_ip2 = vec![0u8; OvIpPlus2::V];
    lincomb_long::<Native>(&mut box_ip, &beu_ip.sk.o, &bsig_ip[OvIp::V..]);
    lincomb_long::<Native>(&mut box_ip2, &beu_ip2.sk.o, &bsig_ip2[OvIpPlus2::V..]);
    let braw_v_ip: Vec<u8> = (0..OvIp::V).map(|k| bsig_ip[k] ^ box_ip[k]).collect();
    let braw_v_ip2: Vec<u8> = (0..OvIp::V).map(|k| bsig_ip2[k] ^ box_ip2[k]).collect();
    assert_ne!(braw_v_ip, braw_v_ip2, "Beullens raw vinegar prefix must differ across OvIp and OvIpPlus2");
}

/// Timings: `cargo test --release uov_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn uov_bench() {
    use std::hint::black_box;
    use std::time::Instant;
    let iters = 200;
    let mut seed = [0u8; 32];
    let t0 = Instant::now();
    let mut sk = None;
    for i in 0..iters {
        seed[0] = i as u8;
        sk = Some(black_box(key_pair(black_box(&seed))));
    }
    let keygen_t = t0.elapsed() / iters;
    let (sk, pk) = sk.unwrap();
    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(PublicKey::<OvIp>::new(black_box(pk.bytes())));
    }
    let expand_t = t0.elapsed() / iters;
    let seed16: [u8; 16] = pk.bytes()[..16].try_into().unwrap();
    let mut buf = vec![0u8; OvIp::P1_BYTES + OvIp::P2_BYTES];
    let t0 = Instant::now();
    for _ in 0..iters {
        expand_p1p2(black_box(&seed16), black_box(&mut buf));
    }
    let aes_t = t0.elapsed() / iters;
    let t0 = Instant::now();
    let mut h = [0u8; 32];
    for _ in 0..iters {
        shake256(&[black_box(&pk.bytes()[..])], &mut h);
    }
    let shake_t = t0.elapsed() / iters;
    let iters2 = 5000;
    let mut target = [0u8; M];
    let mut w = [0u8; N];
    let t0 = Instant::now();
    for i in 0..iters2 {
        target[0] = i as u8;
        target[1] = (i >> 8) as u8;
        w = black_box(sk.derive_preimage(&pk, black_box(&target)).unwrap());
    }
    let derive_t = t0.elapsed() / iters2;
    let t0 = Instant::now();
    for i in 0..iters2 {
        w[0] = i as u8;
        black_box(pk.eval(black_box(&w)));
    }
    let eval_t = t0.elapsed() / iters2;
    println!("keygen (incl. digest)    {keygen_t:?}");
    println!("expand_pk (incl. digest) {expand_t:?}");
    println!("  aes p1p2               {aes_t:?}");
    println!("  shake256(cpk)          {shake_t:?}");
    println!("derive_preimage          {derive_t:?}");
    println!("eval                     {eval_t:?}");
}
