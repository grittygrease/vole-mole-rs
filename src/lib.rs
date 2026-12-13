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

//! Post-quantum anonymous credentials from the [UOV] signature scheme and the VOLE-in-the-Head
//! (VOLEitH) proof system of [FAEST].
//!
//! - [`ihat`]: [VOLE-IHAT], an issuer-hiding anonymous token. Like a blind signature, except that
//!   redemption also hides the issuer among an anonymity set.
//! - [`act`]: [VOLE-ACT], an anonymous credit token. The token carries a balance across spends,
//!   which the issuer updates without learning it.
//!
//! [UOV]: https://csrc.nist.gov/csrc/media/Projects/pqc-dig-sig/documents/UOV_Specification_R3.pdf
//! [FAEST]: https://faest.info
//! [VOLE-IHAT]: https://moderation-of-unlinkable-endorsements.github.io/internet-drafts/draft-authors-mole-vole-ihat.html
//! [VOLE-ACT]: https://moderation-of-unlinkable-endorsements.github.io/internet-drafts/draft-authors-mole-vole-act.html

// `Block::from_u128_const`, `as_bytes`/`as_bytes_mut`, and NEON `reduce` assume little-endian layout.
#[cfg(not(target_endian = "little"))]
compile_error!("vole-mole requires a little-endian target");

pub mod act;
#[cfg(any(test, feature = "adversarial-prover"))]
pub mod adversarial;
mod circuit;
pub mod ihat;
#[cfg(test)]
mod kat;
mod keypair;
pub(crate) mod uov;
pub(crate) mod voleith;

pub(crate) fn read_array<const K: usize>(bytes: &mut &[u8]) -> [u8; K] {
    let (head, tail) = bytes.split_at(K);
    *bytes = tail;
    head.try_into().unwrap()
}

pub(crate) fn write_slice(dst: &mut &mut [u8], src: &[u8]) {
    let (head, tail) = core::mem::take(dst).split_at_mut(src.len());
    head.copy_from_slice(src);
    *dst = tail;
}

/// Deterministic wire-profile version byte. Returns `default_version` when no wire-changing
/// Cargo features are active (preserving upstream KATs byte-for-byte) and assigns a unique
/// domain-separated version in `100..=242` to every non-default feature profile.
pub(crate) const fn wire_profile_version(default_version: u8) -> u8 {
    let param: u8 = if cfg!(feature = "em128s") {
        1
    } else if cfg!(feature = "em128mole10") {
        2
    } else if cfg!(feature = "em128mole9") {
        3
    } else {
        0
    };
    let uov: u8 = if cfg!(feature = "ov-ip-plus-2") {
        1
    } else if cfg!(feature = "ov-ip-plus-4") {
        2
    } else {
        0
    };
    // `keccak-1state-d32` implies `cipherpow`, so only 3 states exist: 0=SHAKE/d9, 1=CipherPoW/d9, 2=CipherPoW/d32.
    let gk: u8 = if cfg!(feature = "keccak-1state-d32") {
        2
    } else if cfg!(feature = "cipherpow") {
        1
    } else {
        0
    };
    let gad: u8 = if cfg!(feature = "degree9-gadgets") { 1 } else { 0 };
    let rvole: u8 = if cfg!(feature = "rvoleith") { 1 } else { 0 };
    let idx: u8 = ((((param * 3 + uov) * 3 + gk) * 2 + gad) * 2) + rvole;
    if idx == 0 { default_version } else { 99 + idx }
}
