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

use crate::voleith::{Em128f, Em128s, ParamSet};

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
    /// QuickSilver maximum constraint degree.
    const QS_DEGREE: usize;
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
