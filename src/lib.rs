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
#[cfg(test)]
mod adversarial;
pub mod cipherpow;
mod circuit;
pub mod ihat;
#[cfg(test)]
mod kat;
mod keypair;
pub mod suite;
pub(crate) mod uov;
pub(crate) mod voleith;

pub use suite::{
    DefaultV1, Hardened128f, Hardened128s, OvIp, OvIpPlus2, Suite, UovParams, V2Compact, V2Fast, V2Mole10, V2Ultra,
};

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
