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

//! Rivain Configuration 2 AES-128 CipherPoW grinding (ePrint 2026/1625, Section 5.2).
//!
//! Preserves FAEST `H_2^3` domain separation (`0x0b`) on the transcript digest and enforces
//! disjoint AES key/plaintext domains (`k0[0] & 1 == 0`, `k1[0] & 1 == 1`, `p[4] & 1 == 1`) from
//! VOLEitH PRG/BAVC/leaf-hash AES calls (`iv[4] & 1 == 0`).

use crate::voleith::aes::RoundKeys;
use crate::voleith::block::Block;
use crate::voleith::hash::Shake128;

/// Domain-separation tag for Rivain CipherPoW parameter expansion (`H_0`).
pub const RIVAIN_H0_DST: &[u8] = b"MOLE-Rivain-CipherPoW-H0";

/// Domain-separation tag for Rivain CipherPoW challenge derivation (`H_1`).
pub const RIVAIN_H1_DST: &[u8] = b"MOLE-Rivain-CipherPoW-H1";

/// FAEST `H_2^3` domain separation byte (`8 + 3 = 0x0b`).
pub const H2_DOMAIN_BYTE: u8 = 0x0b;

/// Derived Rivain Configuration 2 AES keys and counter-zeroed plaintext prefixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RivainParams {
    pub k0: [u8; 16],
    pub k1: [u8; 16],
    pub p0: [u8; 16],
    pub p1: [u8; 16],
}

/// First winning CipherPoW counter, ciphertexts, and masked `Delta` challenge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CipherPowWitness {
    pub ctr: u32,
    pub c0: [u8; 16],
    pub c1: [u8; 16],
    pub delta: [u8; 16],
}

/// Clear byte 4 bit 0 of `iv` so every VOLEitH PRG/BAVC/leaf AES plaintext has `blk[4] & 1 == 0`,
/// disjoint from CipherPoW plaintexts which set `p[4] & 1 == 1`.
#[inline(always)]
pub(crate) fn clear_iv_domain_bit(iv: Block) -> Block {
    let mut b = iv.to_bytes();
    b[4] &= 0xFE;
    Block::from_bytes(&b)
}

/// Compute `h2_digest = SHAKE128(chal2 || qs_check || qs_proof || 0x0b, 32)`.
#[inline(always)]
pub fn h2_digest(chal2: &[u8], qs_check: &[u8; 16], qs_proof: &[u8]) -> [u8; 32] {
    let mut h = Shake128::new();
    h.update(chal2).update(qs_check).update(qs_proof).update_byte(H2_DOMAIN_BYTE);
    h.finalize()
}

/// Derive Rivain Configuration 2 keys and plaintext prefixes from `h2_digest`:
/// - `k0[0] &= 0xFE`, `k1[0] |= 0x01` (127-bit key-domain separation)
/// - `p0[0..4] = 0`, `p1[0..4] = 0` (32-bit little-endian counter slot)
/// - `p0[4] |= 0x01`, `p1[4] |= 0x01` (plaintext selector bit 1, disjoint from VOLEitH `iv[4] &= 0xFE`)
pub fn derive_params(h2_digest: &[u8; 32]) -> RivainParams {
    let mut h = Shake128::new();
    h.update(RIVAIN_H0_DST).update(h2_digest);
    let mut buf = [0u8; 64];
    h.squeeze(&mut buf);
    buf[0] &= 0xFE;
    buf[16] |= 0x01;
    let k0: [u8; 16] = buf[0..16].try_into().unwrap();
    let k1: [u8; 16] = buf[16..32].try_into().unwrap();
    let mut p0: [u8; 16] = buf[32..48].try_into().unwrap();
    let mut p1: [u8; 16] = buf[48..64].try_into().unwrap();
    p0[0..4].fill(0);
    p1[0..4].fill(0);
    p0[4] |= 0x01;
    p1[4] |= 0x01;
    RivainParams { k0, k1, p0, p1 }
}

/// Compute `delta = SHAKE128("MOLE-Rivain-CipherPoW-H1" || h2_digest || ctr_le || c0 || c1, 16)`
/// masked to the low `delta_bits` bits.
pub fn challenge_delta(h2_digest: &[u8; 32], ctr: u32, c0: &[u8; 16], c1: &[u8; 16], delta_bits: usize) -> [u8; 16] {
    assert!(delta_bits > 0 && delta_bits <= 128);
    let mut h = Shake128::new();
    h.update(RIVAIN_H1_DST).update(h2_digest).update(&ctr.to_le_bytes()).update(c0).update(c1);
    let raw: [u8; 16] = h.finalize();
    let mask = if delta_bits == 128 { u128::MAX } else { (1u128 << delta_bits) - 1 };
    (u128::from_le_bytes(raw) & mask).to_le_bytes()
}

/// Total zero-bit threshold `z = (128 - delta_bits) + extra_z`.
#[inline(always)]
pub const fn zero_bits(delta_bits: usize, extra_z: usize) -> usize {
    assert!(delta_bits >= 120 && delta_bits <= 122);
    (128 - delta_bits) + extra_z
}

#[inline(always)]
pub(crate) fn low_xor_zero(c0: &[u8; 16], c1: &[u8; 16], z: usize) -> bool {
    debug_assert!(z > 0 && z <= 32);
    let x = u32::from_le_bytes([c0[0] ^ c1[0], c0[1] ^ c1[1], c0[2] ^ c1[2], c0[3] ^ c1[3]]);
    let mask = if z == 32 { u32::MAX } else { (1u32 << z) - 1 };
    (x & mask) == 0
}

/// Find the smallest counter `ctr >= 0` whose low `zero_bits` of `c0 ^ c1` are zero and pass
/// `accept(&delta)`.
pub(crate) fn grind_until(
    h2_digest: &[u8; 32],
    delta_bits: usize,
    zero_bits: usize,
    mut accept: impl FnMut(&[u8; 16]) -> bool,
) -> CipherPowWitness {
    assert!(zero_bits > 0 && zero_bits <= 32);
    let params = derive_params(h2_digest);
    let rk0 = RoundKeys::new(Block::from_bytes(&params.k0));
    let rk1 = RoundKeys::new(Block::from_bytes(&params.k1));
    let mut p0_base = params.p0;
    let mut p1_base = params.p1;
    let mut ctr = 0u32;
    loop {
        let mut b0 = [Block::ZERO; 8];
        let mut b1 = [Block::ZERO; 8];
        for i in 0..8 {
            let c_le = (ctr + i as u32).to_le_bytes();
            p0_base[0..4].copy_from_slice(&c_le);
            p1_base[0..4].copy_from_slice(&c_le);
            #[cfg(test)]
            crate::voleith::aes::audit::record_cipherpow_eval(params.k0, params.k1, p0_base, p1_base);
            b0[i] = Block::from_bytes(&p0_base);
            b1[i] = Block::from_bytes(&p1_base);
        }
        let c0s = rk0.encrypt_blocks(&b0);
        let c1s = rk1.encrypt_blocks(&b1);
        for i in 0..8 {
            let c0 = c0s[i].to_bytes();
            let c1 = c1s[i].to_bytes();
            if low_xor_zero(&c0, &c1, zero_bits) {
                let hit_ctr = ctr + i as u32;
                let delta = challenge_delta(h2_digest, hit_ctr, &c0, &c1, delta_bits);
                if accept(&delta) {
                    return CipherPowWitness { ctr: hit_ctr, c0, c1, delta };
                }
            }
        }
        ctr = ctr.checked_add(8).expect("VOLEitH CipherPoW: 32-bit counter exhausted");
    }
}

/// Find the smallest counter `ctr >= 0` whose low `zero_bits` of `c0 ^ c1` are zero.
#[cfg(test)]
pub fn solve_first(h2_digest: &[u8; 32], delta_bits: usize, zero_bits: usize) -> CipherPowWitness {
    grind_until(h2_digest, delta_bits, zero_bits, |_| true)
}

/// Verify a CipherPoW `(ctr, expected_delta)` pair against `h2_digest`, `delta_bits`, and `zero_bits`.
pub fn verify(h2_digest: &[u8; 32], ctr: u32, expected_delta: &[u8; 16], delta_bits: usize, zero_bits: usize) -> bool {
    if zero_bits == 0 || zero_bits > 32 || delta_bits == 0 || delta_bits > 128 {
        return false;
    }
    let mut params = derive_params(h2_digest);
    let ctr_le = ctr.to_le_bytes();
    params.p0[0..4].copy_from_slice(&ctr_le);
    params.p1[0..4].copy_from_slice(&ctr_le);
    #[cfg(test)]
    crate::voleith::aes::audit::record_cipherpow_eval(params.k0, params.k1, params.p0, params.p1);
    let c0 = RoundKeys::new(Block::from_bytes(&params.k0)).encrypt(Block::from_bytes(&params.p0)).to_bytes();
    let c1 = RoundKeys::new(Block::from_bytes(&params.k1)).encrypt(Block::from_bytes(&params.p1)).to_bytes();
    if !low_xor_zero(&c0, &c1, zero_bits) {
        return false;
    }
    challenge_delta(h2_digest, ctr, &c0, &c1, delta_bits) == *expected_delta
}
