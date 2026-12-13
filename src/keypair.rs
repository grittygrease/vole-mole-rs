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

//! The key types of each protocol, which wrap UOV keys so that a key can only be used with one
//! protocol.

/// Define `SECRET_KEY_BYTES`, `PUBLIC_KEY_BYTES`, `SecretKey` and `PublicKey` for a protocol whose
/// key holder is called `$holder` (e.g. "Anchor").
macro_rules! define_keypair {
    ($holder:literal) => {
        /// Length of an encoded secret key.
        pub const SECRET_KEY_BYTES: usize = $crate::uov::SECRET_KEY_BYTES;
        /// Length of an encoded public key.
        pub const PUBLIC_KEY_BYTES: usize = $crate::uov::PUBLIC_KEY_BYTES;
        /// Length of the compact `P3` block of a public key.
        pub const P3_BYTES: usize = $crate::uov::P3_BYTES;
        /// Length of the 16-byte shared public-key seed (`pk_seed`).
        pub const PK_SEED_BYTES: usize = $crate::uov::PK_SEED_BYTES;

        #[doc = concat!("An ", $holder, "'s secret key, alongside its public key.")]
        ///
        /// The encoded secret key is [`SECRET_KEY_BYTES`] bytes, which must be uniformly random,
        /// from a cryptographically secure random number generator. Store them securely. Before the
        /// key can be used, it must be expanded with [`SecretKey::new`], which is relatively
        /// expensive, so keep the expanded key for the lifetime of the process.
        ///
        /// Use different keys for different deployments.
        #[derive(zeroize::ZeroizeOnDrop)]
        pub struct SecretKey {
            sk: $crate::uov::SecretKey,
            #[zeroize(skip)]
            pk: PublicKey,
        }

        impl SecretKey {
            /// Expand the key pair from the encoded secret key.
            pub fn new(bytes: &[u8; SECRET_KEY_BYTES]) -> Self {
                let (sk, pk) = $crate::uov::key_pair(bytes);
                Self { sk, pk: PublicKey(pk) }
            }

            /// Generate a key pair under a shared CRS/epoch `pk_seed` (16 bytes) so all holders in
            /// an epoch share `(P1, P2)` while keeping independent secret oil spaces `O_u` and
            /// domain-separated vinegar seeds.
            pub fn new_with_pk_seed(bytes: &[u8; SECRET_KEY_BYTES], pk_seed: &[u8; PK_SEED_BYTES]) -> Self {
                let (sk, pk) = $crate::uov::key_pair_with_pk_seed(bytes, pk_seed);
                Self { sk, pk: PublicKey(pk) }
            }

            /// Generate a fresh key pair under a shared CRS/epoch `pk_seed` from a CSPRNG.
            pub fn generate_with_pk_seed(
                pk_seed: &[u8; PK_SEED_BYTES],
                rng: &mut (impl rand_core::CryptoRng + ?Sized),
            ) -> Self {
                let mut bytes = zeroize::Zeroizing::new([0u8; SECRET_KEY_BYTES]);
                rand_core::Rng::fill_bytes(rng, &mut bytes[..]);
                Self::new_with_pk_seed(&bytes, pk_seed)
            }

            /// Generate a fresh key pair from a cryptographically secure random number generator.
            ///
            /// This produces an ephemeral key pair in memory; if you need to persist the secret
            /// key, sample [`SECRET_KEY_BYTES`] random bytes yourself and pass them to
            /// [`SecretKey::new`].
            pub fn generate(rng: &mut (impl rand_core::CryptoRng + ?Sized)) -> Self {
                let mut bytes = zeroize::Zeroizing::new([0u8; SECRET_KEY_BYTES]);
                rand_core::Rng::fill_bytes(rng, &mut bytes[..]);
                Self::new(&bytes)
            }

            /// The public key.
            pub fn public_key(&self) -> &PublicKey {
                &self.pk
            }

            pub(crate) fn derive_preimage(
                &self,
                target: &$crate::uov::Target,
            ) -> Result<$crate::uov::Preimage, $crate::uov::Error> {
                self.sk.derive_preimage(&self.pk.0, target)
            }
        }

        impl core::fmt::Debug for SecretKey {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct("SecretKey").finish_non_exhaustive()
            }
        }

        #[doc = concat!("An ", $holder, "'s public key.")]
        ///
        /// The encoded public key is [`PUBLIC_KEY_BYTES`] (46,591) bytes. Before it can be used, it
        /// must be expanded with [`PublicKey::new`], which is relatively expensive, so cache the
        /// expanded key across requests rather than expanding it per request.
        pub struct PublicKey($crate::uov::PublicKey);

        impl core::fmt::Debug for PublicKey {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct("PublicKey").finish_non_exhaustive()
            }
        }

        impl PartialEq for PublicKey {
            fn eq(&self, other: &Self) -> bool {
                self.0.digest() == other.0.digest() && self.as_bytes() == other.as_bytes()
            }
        }

        impl Eq for PublicKey {}

        impl core::hash::Hash for PublicKey {
            fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
                core::hash::Hash::hash(self.0.digest(), state);
            }
        }

        impl PublicKey {
            /// Expand the encoded public key.
            ///
            /// Key expansion is relatively expensive; callers should cache the expanded
            /// [`PublicKey`] and reuse it across requests rather than expanding per request.
            pub fn new(bytes: &[u8; PUBLIC_KEY_BYTES]) -> Self {
                Self($crate::uov::PublicKey::new(bytes))
            }

            /// The encoded public key.
            pub fn as_bytes(&self) -> &[u8; PUBLIC_KEY_BYTES] {
                self.0.bytes()
            }

            /// The 16-byte `pk_seed` generating `(P1, P2)`.
            pub fn pk_seed(&self) -> &[u8; PK_SEED_BYTES] {
                self.0.pk_seed()
            }

            /// The compact `P3` block (`P3_BYTES` bytes).
            pub fn p3_bytes(&self) -> &[u8; P3_BYTES] {
                self.0.p3_bytes()
            }

            pub(crate) fn uov(&self) -> &$crate::uov::PublicKey {
                &self.0
            }
        }
    };
}

pub(crate) use define_keypair;
