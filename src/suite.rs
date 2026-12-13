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

//! Additive protocol suites.
//!
//! Each suite binds a concrete VOLEitH parameter set, circuit gadget selection, grinding mode,
//! and frozen wire version numbers for VOLE-ACT and VOLE-IHAT. Suites are strictly additive and
//! coexist in the same build without mutually exclusive Cargo features.

use crate::circuit::keccak800::{COMMITTED_STATES_BYTES, COMMITTED_STATES_BYTES_D32};
use crate::voleith::{Em128Mole9, Em128Mole10, Em128f, Em128s, ParamSet};

pub use crate::uov::{OvIp, OvIpPlus2, UovParams};

mod sealed {
    pub trait Sealed {}
}

/// A wire-versioned MOLE protocol suite.
pub trait Suite: sealed::Sealed + 'static {
    /// VOLEitH parameter set (`Em128f`, `Em128s`, etc.).
    type Params: ParamSet;
    /// UOV parameter set (`OvIp` or `OvIpPlus2`).
    type Uov: UovParams;
    /// Human-readable suite identifier.
    const NAME: &'static str;
    /// QuickSilver maximum constraint degree (`9` for 2-state Keccak, `32` for 1-state Keccak).
    const QS_DEGREE: usize;
    /// Committed Keccak intermediate state witness bytes per permutation (`200` for `d = 9`, `100` for `d = 32`).
    const KECCAK_COMMITTED_BYTES: usize =
        if Self::QS_DEGREE == 32 { COMMITTED_STATES_BYTES_D32 } else { COMMITTED_STATES_BYTES };
    /// Whether to use degree-9 circuit gadgets (8-bit CLA credit adders and binary-tree anchor selectors).
    const USE_DEGREE9_GADGETS: bool;
    /// Whether to use Rivain Configuration 2 AES CipherPoW grinding instead of SHAKE128 grinding.
    const USE_CIPHERPOW: bool;
    /// Additional CipherPoW zero-bit margin `extra_z` such that `z = (128 - DELTA_BITS) + extra_z`.
    /// Unused when `USE_CIPHERPOW` is `false`.
    const CIPHERPOW_EXTRA_Z: usize;
    /// Frozen VOLE-ACT wire version byte.
    const ACT_VERSION: u8;
    /// Frozen VOLE-IHAT wire version byte.
    const IHAT_VERSION: u8;
}

/// Default upstream v1 suite: FAEST-EM-128f, `ov-Ip`, SHAKE128 grinding, ripple-carry adder, one-hot selector.
#[derive(Clone, Copy, Debug)]
pub struct DefaultV1;

impl sealed::Sealed for DefaultV1 {}
impl Suite for DefaultV1 {
    type Params = Em128f;
    type Uov = OvIp;
    const NAME: &'static str = "default-v1";
    const QS_DEGREE: usize = 9;
    const USE_DEGREE9_GADGETS: bool = false;
    const USE_CIPHERPOW: bool = false;
    const CIPHERPOW_EXTRA_Z: usize = 0;
    const ACT_VERSION: u8 = 0;
    const IHAT_VERSION: u8 = 1;
}

/// Hardened 128f suite: FAEST-EM-128f, `ov-Ip`, degree-9 gadgets (8-bit CLA + binary-tree selector),
/// and Rivain Configuration 2 CipherPoW (`z = w + 3`, i.e., `w + 4` effective bits for `d = 9`).
#[derive(Clone, Copy, Debug)]
pub struct Hardened128f;

impl sealed::Sealed for Hardened128f {}
impl Suite for Hardened128f {
    type Params = Em128f;
    type Uov = OvIp;
    const NAME: &'static str = "hardened-128f";
    const QS_DEGREE: usize = 9;
    const USE_DEGREE9_GADGETS: bool = true;
    const USE_CIPHERPOW: bool = true;
    const CIPHERPOW_EXTRA_Z: usize = 3;
    const ACT_VERSION: u8 = 100;
    const IHAT_VERSION: u8 = 101;
}

/// Hardened 128s suite: FAEST-EM-128s, `ov-Ip+2` (`V = 76, N = 121`), degree-9 gadgets,
/// and Rivain Configuration 2 CipherPoW (`z = w + 3`, i.e., `w + 4` effective bits for `d = 9`).
#[derive(Clone, Copy, Debug)]
pub struct Hardened128s;

impl sealed::Sealed for Hardened128s {}
impl Suite for Hardened128s {
    type Params = Em128s;
    type Uov = OvIpPlus2;
    const NAME: &'static str = "hardened-128s";
    const QS_DEGREE: usize = 9;
    const USE_DEGREE9_GADGETS: bool = true;
    const USE_CIPHERPOW: bool = true;
    const CIPHERPOW_EXTRA_Z: usize = 3;
    const ACT_VERSION: u8 = 102;
    const IHAT_VERSION: u8 = 103;
}

/// Research v2 fast suite: FAEST-EM-128f (32-byte One-Tree BAVC leaves), `ov-Ip+2`,
/// single-state degree-32 Keccak (`{{5, 3}} + 4`), degree-9 gadgets, and mandatory
/// Rivain Configuration 2 CipherPoW (`z = w + 5`, i.e., `w + 6` effective bits for `d = 32`).
#[derive(Clone, Copy, Debug)]
pub struct V2Fast;

impl sealed::Sealed for V2Fast {}
impl Suite for V2Fast {
    type Params = Em128f;
    type Uov = OvIpPlus2;
    const NAME: &'static str = "v2-fast";
    const QS_DEGREE: usize = 32;
    const USE_DEGREE9_GADGETS: bool = true;
    const USE_CIPHERPOW: bool = true;
    const CIPHERPOW_EXTRA_Z: usize = 5;
    const ACT_VERSION: u8 = 110;
    const IHAT_VERSION: u8 = 111;
}

/// Research v2 compact suite: FAEST-EM-128s (32-byte One-Tree BAVC leaves), `ov-Ip+2`,
/// single-state degree-32 Keccak, degree-9 gadgets, and Rivain Configuration 2 CipherPoW (`w + 6`).
#[derive(Clone, Copy, Debug)]
pub struct V2Compact;

impl sealed::Sealed for V2Compact {}
impl Suite for V2Compact {
    type Params = Em128s;
    type Uov = OvIpPlus2;
    const NAME: &'static str = "v2-compact";
    const QS_DEGREE: usize = 32;
    const USE_DEGREE9_GADGETS: bool = true;
    const USE_CIPHERPOW: bool = true;
    const CIPHERPOW_EXTRA_Z: usize = 5;
    const ACT_VERSION: u8 = 112;
    const IHAT_VERSION: u8 = 113;
}

/// Research v2 Mole10 suite: MOLE-tuned `tau = 10` (32-byte One-Tree BAVC leaves), `ov-Ip+2`,
/// single-state degree-32 Keccak, degree-9 gadgets, and Rivain Configuration 2 CipherPoW (`w + 6`).
#[derive(Clone, Copy, Debug)]
pub struct V2Mole10;

impl sealed::Sealed for V2Mole10 {}
impl Suite for V2Mole10 {
    type Params = Em128Mole10;
    type Uov = OvIpPlus2;
    const NAME: &'static str = "v2-mole10";
    const QS_DEGREE: usize = 32;
    const USE_DEGREE9_GADGETS: bool = true;
    const USE_CIPHERPOW: bool = true;
    const CIPHERPOW_EXTRA_Z: usize = 5;
    const ACT_VERSION: u8 = 114;
    const IHAT_VERSION: u8 = 115;
}

/// Research v2 ultra suite: MOLE-tuned `tau = 9` (32-byte One-Tree BAVC leaves), `ov-Ip+2`,
/// single-state degree-32 Keccak, degree-9 gadgets, and Rivain Configuration 2 CipherPoW (`w + 6`).
#[derive(Clone, Copy, Debug)]
pub struct V2Ultra;

impl sealed::Sealed for V2Ultra {}
impl Suite for V2Ultra {
    type Params = Em128Mole9;
    type Uov = OvIpPlus2;
    const NAME: &'static str = "v2-ultra";
    const QS_DEGREE: usize = 32;
    const USE_DEGREE9_GADGETS: bool = true;
    const USE_CIPHERPOW: bool = true;
    const CIPHERPOW_EXTRA_Z: usize = 5;
    const ACT_VERSION: u8 = 116;
    const IHAT_VERSION: u8 = 117;
}
