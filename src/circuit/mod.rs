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

//! Constraint building blocks shared by the relations.

pub mod keccak800;
pub mod uov;

use crate::voleith::qs::Qs;

/// Each of the first `n` witness bits is a bit.
pub fn add_bit_constraints<Q: Qs>(q: &mut Q, n: usize) {
    for i in 0..n {
        let b = q.witness_bit(i);
        q.add_bit_constraint(&b);
    }
}

/// The first 8 * bytes.len() bits of `out` equal `bytes`.
pub fn add_output_constraints<Q: Qs, const D: usize>(q: &mut Q, out: &[Q::Bit<D>], bytes: &[u8]) {
    for i in 0..8 * bytes.len() {
        let x = if (bytes[i / 8] >> (i % 8)) & 1 == 1 { q.bit_add_one(&out[i]) } else { out[i] };
        let v = q.bit_to_val(&x);
        q.add_constraint::<D>(&v);
    }
}
