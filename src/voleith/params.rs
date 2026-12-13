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

//! The VOLEitH parameter sets, and the proof layout for a parameter set and witness length.

use std::sync::OnceLock;

use crate::voleith::bavc::HASH_LEN;
use crate::voleith::crt::Crt;
use crate::voleith::crt_tables::{em128f, em128mole9, em128mole10, em128s};

/// Default v1 QuickSilver degree (2-state Keccak).
pub const QS_DEGREE: usize = 9;
/// Maximum supported QuickSilver degree (1-state degree-32 Keccak).
pub const MAX_QS_DEGREE: usize = 32;
/// Number of masks for a given QuickSilver degree (`(qs_degree - 1) + 4`).
pub const fn n_mask_for(qs_degree: usize) -> usize {
    (qs_degree - 1) + 4
}
/// Number of CRT multiplication gates (the same for every parameter set).
pub const N_MULT: usize = 312;
pub const N_MULT_BYTES: usize = N_MULT.div_ceil(8);
/// Size of the `cmult` proof block for a given QuickSilver degree.
pub const fn cmult_bytes_for(qs_degree: usize) -> usize {
    n_mask_for(qs_degree) * N_MULT_BYTES
}
pub const VOLE_CHECK_PROOF_BYTES: usize = 64;
pub const VOLE_CHECK_CHALLENGE_BYTES: usize = 8 * 16 + 8;
/// Size of the QuickSilver proof block for a given QuickSilver degree.
pub const fn qs_proof_bytes_for(qs_degree: usize) -> usize {
    (qs_degree - 1) * 16
}
pub const QS_CHALLENGE_BYTES: usize = 3 * 16 + 8;
pub const COMMIT_CHECK_BYTES: usize = 32;

/// A FAEST v3 VOLEitH parameter set at the 128-bit security level, with CRT VOLE masks.
///
/// Delta is split among `TAU` small VOLEs (trees): the first `NUM_MAX_K` of them take `MIN_K + 1`
/// bits of Delta each, and the rest take `MIN_K` bits each.
pub trait ParamSet: 'static {
    /// Number of small VOLEs (trees).
    const TAU: usize;
    /// Number of bits of Delta. The remaining `128 - DELTA_BITS` are zero (grinding).
    const DELTA_BITS: usize;
    /// Maximum number of tree nodes revealed when opening the vector commitment.
    const T_OPEN: usize;

    /// Depth of the shorter trees.
    const MIN_K: usize = Self::DELTA_BITS / Self::TAU;
    /// Number of trees with depth `MIN_K + 1`.
    const NUM_MAX_K: usize = Self::DELTA_BITS % Self::TAU;
    /// Depth of the deepest tree.
    const MAX_USED_K: usize = Self::MIN_K + (Self::NUM_MAX_K > 0) as usize;
    /// Total number of leaves.
    const COMMIT_LEAVES: usize =
        (Self::NUM_MAX_K << (Self::MIN_K + 1)) + ((Self::TAU - Self::NUM_MAX_K) << Self::MIN_K);
    /// Size of the opening of the vector commitment.
    const OPEN_BYTES: usize = Self::TAU * HASH_LEN + Self::T_OPEN * 16;

    /// The CRT tables and the lookup tables built from them.
    fn crt() -> &'static Crt;

    /// Depth of tree `i`.
    #[inline(always)]
    fn tree_k(i: usize) -> usize {
        Self::MIN_K + (i < Self::NUM_MAX_K) as usize
    }

    /// First column (Delta bit) of tree `i`.
    #[inline(always)]
    fn tree_col(i: usize) -> usize {
        i * Self::MIN_K + i.min(Self::NUM_MAX_K)
    }
}

/// FAEST-EM-128f: faster proving and verification, larger proofs.
#[derive(Clone, Copy, Debug)]
pub struct Em128f;

/// FAEST-EM-128s: smaller proofs, slower proving and verification.
#[derive(Clone, Copy, Debug)]
pub struct Em128s;

/// MOLE-tuned FAEST-EM `tau = 10` (`k = 12`, 40,960 leaves, `T_OPEN = 104`).
#[derive(Clone, Copy, Debug)]
pub struct Em128Mole10;

/// MOLE-tuned FAEST-EM `tau = 9` (`5x14 + 4x13`, 114,688 leaves, `T_OPEN = 108`).
#[derive(Clone, Copy, Debug)]
pub struct Em128Mole9;

impl ParamSet for Em128f {
    const TAU: usize = 17;
    const DELTA_BITS: usize = 120;
    const T_OPEN: usize = 105;

    fn crt() -> &'static Crt {
        static T: OnceLock<Crt> = OnceLock::new();
        T.get_or_init(|| Crt::new(&em128f::TABLES))
    }
}

impl ParamSet for Em128s {
    const TAU: usize = 11;
    const DELTA_BITS: usize = 121;
    const T_OPEN: usize = 103;

    fn crt() -> &'static Crt {
        static T: OnceLock<Crt> = OnceLock::new();
        T.get_or_init(|| Crt::new(&em128s::TABLES))
    }
}

impl ParamSet for Em128Mole10 {
    const TAU: usize = 10;
    const DELTA_BITS: usize = 120;
    const T_OPEN: usize = 104;

    fn crt() -> &'static Crt {
        static T: OnceLock<Crt> = OnceLock::new();
        T.get_or_init(|| Crt::new(&em128mole10::TABLES))
    }
}

impl ParamSet for Em128Mole9 {
    const TAU: usize = 9;
    const DELTA_BITS: usize = 122;
    const T_OPEN: usize = 108;

    fn crt() -> &'static Crt {
        static T: OnceLock<Crt> = OnceLock::new();
        T.get_or_init(|| Crt::new(&em128mole9::TABLES))
    }
}

const _: () = {
    assert!(em128f::TAU == Em128f::TAU && em128f::DELTA_BITS == Em128f::DELTA_BITS && em128f::N_MULT == N_MULT);
    assert!(em128s::TAU == Em128s::TAU && em128s::DELTA_BITS == Em128s::DELTA_BITS && em128s::N_MULT == N_MULT);
    assert!(
        em128mole10::TAU == Em128Mole10::TAU
            && em128mole10::DELTA_BITS == Em128Mole10::DELTA_BITS
            && em128mole10::N_MULT == N_MULT
    );
    assert!(
        em128mole9::TAU == Em128Mole9::TAU
            && em128mole9::DELTA_BITS == Em128Mole9::DELTA_BITS
            && em128mole9::N_MULT == N_MULT
    );
};

/// The layout of a proof for a parameter set, witness length, and QuickSilver degree.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub n_mask: usize,
    pub witness_bytes: usize,
    pub witness_rows: usize,
    /// Rows corrected across trees (witness bits, plus 128 separate CRT label rows when
    /// `reuse_crt_witness` is `false`).
    pub corr_rows: usize,
    pub corr_bytes: usize,
    /// Row offset of the 128 CRT label rows in each VOLE column (`0` when reusing the witness
    /// prefix, `witness_rows` when using separate label rows).
    pub label_row_offset: usize,
    /// Length of a VOLE column in blocks.
    pub col_blocks: usize,
    /// Bytes of each small VOLE beyond the corrected rows.
    pub extra_bytes: usize,

    pub off_corrections: usize,
    pub off_cmult: usize,
    pub off_vole_check: usize,
    pub off_correction: usize,
    pub off_qs_proof: usize,
    pub off_open: usize,
    pub off_delta: usize,
    pub off_iv_pre: usize,
    pub off_ctr: usize,
    pub proof_bytes: usize,
}

impl Layout {
    /// Checked proof layout calculation for an explicit QuickSilver degree (`9` or `32`),
    /// returning `None` on invalid parameters or `usize` overflow.
    pub const fn checked_new_with_degree<P: ParamSet>(
        witness_bytes: usize,
        reuse_crt_witness: bool,
        qs_degree: usize,
    ) -> Option<Layout> {
        if qs_degree < 2 || qs_degree > MAX_QS_DEGREE {
            return None;
        }
        if reuse_crt_witness && witness_bytes < 16 {
            return None;
        }
        let n_mask = n_mask_for(qs_degree);
        let cmult_bytes = cmult_bytes_for(qs_degree);
        let qs_proof_bytes = qs_proof_bytes_for(qs_degree);
        let Some(witness_rows) = witness_bytes.checked_mul(8) else {
            return None;
        };
        let label_bytes = if reuse_crt_witness { 0 } else { 16 };
        let label_row_offset = if reuse_crt_witness { 0 } else { witness_rows };
        let Some(corr_bytes) = witness_bytes.checked_add(label_bytes) else {
            return None;
        };
        let Some(corr_rows) = corr_bytes.checked_mul(8) else {
            return None;
        };
        let Some(mask_rows) = n_mask.checked_mul(P::MAX_USED_K) else {
            return None;
        };
        let Some(vole_rows) = corr_rows.checked_add(mask_rows) else {
            return None;
        };
        let Some(rows_padded_blocks) = vole_rows.checked_add(255) else {
            return None;
        };
        let rows_padded = (rows_padded_blocks / 256) * 256;
        let col_blocks = rows_padded / 128;
        let Some(vole_bytes_num) = vole_rows.checked_add(7) else {
            return None;
        };
        let extra_bytes = (vole_bytes_num / 8) - corr_bytes;

        let off_corrections: usize = 0;
        let Some(corrections_len) = corr_bytes.checked_mul(P::TAU - 1) else {
            return None;
        };
        let Some(off_cmult) = off_corrections.checked_add(corrections_len) else {
            return None;
        };
        let Some(off_vole_check) = off_cmult.checked_add(cmult_bytes) else {
            return None;
        };
        let Some(off_correction) = off_vole_check.checked_add(VOLE_CHECK_PROOF_BYTES) else {
            return None;
        };
        let Some(off_qs_proof) = off_correction.checked_add(witness_bytes) else {
            return None;
        };
        let Some(off_open) = off_qs_proof.checked_add(qs_proof_bytes) else {
            return None;
        };
        let Some(off_delta) = off_open.checked_add(P::OPEN_BYTES) else {
            return None;
        };
        let Some(off_iv_pre) = off_delta.checked_add(16) else {
            return None;
        };
        let Some(off_ctr) = off_iv_pre.checked_add(16) else {
            return None;
        };
        let Some(proof_bytes) = off_ctr.checked_add(4) else {
            return None;
        };
        Some(Layout {
            n_mask,
            witness_bytes,
            witness_rows,
            corr_rows,
            corr_bytes,
            label_row_offset,
            col_blocks,
            extra_bytes,
            off_corrections,
            off_cmult,
            off_vole_check,
            off_correction,
            off_qs_proof,
            off_open,
            off_delta,
            off_iv_pre,
            off_ctr,
            proof_bytes,
        })
    }

    pub const fn new_with_degree<P: ParamSet>(
        witness_bytes: usize,
        reuse_crt_witness: bool,
        qs_degree: usize,
    ) -> Layout {
        if reuse_crt_witness {
            assert!(
                witness_bytes >= 16,
                "REUSE_CRT_WITNESS requires at least 16 witness bytes for the 128 CRT label rows"
            );
        }
        match Self::checked_new_with_degree::<P>(witness_bytes, reuse_crt_witness, qs_degree) {
            Some(layout) => layout,
            None => panic!("VOLEitH proof layout overflow"),
        }
    }

    #[cfg(test)]
    pub const fn new<P: ParamSet>(witness_bytes: usize, reuse_crt_witness: bool) -> Layout {
        Self::new_with_degree::<P>(witness_bytes, reuse_crt_witness, QS_DEGREE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_shapes() {
        // FAEST-EM-128f: one tree of depth 8, then 16 of depth 7.
        assert_eq!((Em128f::tree_k(0), Em128f::tree_col(0)), (8, 0));
        for i in 1..17 {
            assert_eq!((Em128f::tree_k(i), Em128f::tree_col(i)), (7, 8 + 7 * (i - 1)));
        }
        assert_eq!((Em128f::MAX_USED_K, Em128f::COMMIT_LEAVES), (8, 2304));
        // FAEST-EM-128s: 11 trees of depth 11.
        for i in 0..11 {
            assert_eq!((Em128s::tree_k(i), Em128s::tree_col(i)), (11, 11 * i));
        }
        assert_eq!((Em128s::MAX_USED_K, Em128s::COMMIT_LEAVES), (11, 11 * 2048));
    }

    #[test]
    #[should_panic(expected = "REUSE_CRT_WITNESS requires at least 16 witness bytes")]
    fn reuse_requires_16_bytes() {
        let _ = Layout::new::<Em128f>(15, true);
    }

    #[test]
    fn separate_label_rows_layout() {
        for wit in [1, 8, 16, 19, 343, 847] {
            let sep_f = Layout::new::<Em128f>(wit, false);
            assert_eq!(sep_f.witness_rows, wit * 8);
            assert_eq!(sep_f.corr_bytes, wit + 16);
            assert_eq!(sep_f.corr_rows, (wit + 16) * 8);
            assert_eq!(sep_f.label_row_offset, wit * 8);
            assert_eq!(sep_f.off_qs_proof - sep_f.off_correction, wit);
            let sep_s = Layout::new::<Em128s>(wit, false);
            assert_eq!(sep_s.witness_rows, wit * 8);
            assert_eq!(sep_s.corr_bytes, wit + 16);
            assert_eq!(sep_s.corr_rows, (wit + 16) * 8);
            assert_eq!(sep_s.label_row_offset, wit * 8);
            assert_eq!(sep_s.off_qs_proof - sep_s.off_correction, wit);
            if wit >= 16 {
                let reuse_f = Layout::new::<Em128f>(wit, true);
                assert_eq!(reuse_f.label_row_offset, 0);
                assert_eq!(sep_f.proof_bytes - reuse_f.proof_bytes, (Em128f::TAU - 1) * 16);
                assert_eq!(sep_f.proof_bytes - reuse_f.proof_bytes, 256);

                let reuse_s = Layout::new::<Em128s>(wit, true);
                assert_eq!(reuse_s.label_row_offset, 0);
                assert_eq!(sep_s.proof_bytes - reuse_s.proof_bytes, (Em128s::TAU - 1) * 16);
                assert_eq!(sep_s.proof_bytes - reuse_s.proof_bytes, 160);
            }
        }
    }
}
