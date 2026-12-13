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
        /// Length of a Beullens (ePrint 2026/3081) compressed public key for default `ov-Ip`.
        pub const BEULLENS_PUBLIC_KEY_BYTES: usize =
            <$crate::suite::OvIp as $crate::suite::UovParams>::BEULLENS_PUBLIC_KEY_BYTES;
        /// Length of a Beullens compact secret key (`vinegar_seed || O`) for default `ov-Ip`.
        pub const BEULLENS_SECRET_KEY_BYTES: usize =
            <$crate::suite::OvIp as $crate::suite::UovParams>::BEULLENS_SECRET_KEY_BYTES;

        /// Default `ov-Ip` secret key.
        pub type SecretKey = GenericSecretKey<$crate::suite::OvIp>;
        /// Default `ov-Ip` public key.
        pub type PublicKey = GenericPublicKey<$crate::suite::OvIp>;
        /// Default `ov-Ip` Beullens-compressed key pair.
        pub type BeullensKeyPair = GenericBeullensKeyPair<$crate::suite::OvIp>;

        /// Result of generating a Beullens (ePrint 2026/3081) compressed key pair.
        pub struct GenericBeullensKeyPair<U: $crate::suite::UovParams> {
            /// The expanded secret key (with its matching standard public key).
            pub secret_key: GenericSecretKey<U>,
            /// The Beullens-compressed public key bytes.
            pub compressed_public_key: Box<U::BeullensPublicKeyBytes>,
            /// Number of rejection-sampling attempts taken during key generation.
            pub attempts: u32,
        }

        impl<U: $crate::suite::UovParams> core::fmt::Debug for GenericBeullensKeyPair<U> {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct("BeullensKeyPair").field("attempts", &self.attempts).finish_non_exhaustive()
            }
        }

        #[doc = concat!("An ", $holder, "'s secret key, alongside its public key.")]
        ///
        /// The encoded secret key is [`SECRET_KEY_BYTES`] bytes, which must be uniformly random,
        /// from a cryptographically secure random number generator. Store them securely. Before the
        /// key can be used, it must be expanded with [`SecretKey::new`], which is relatively
        /// expensive, so keep the expanded key for the lifetime of the process.
        ///
        /// Use different keys for different deployments.
        #[derive(zeroize::ZeroizeOnDrop)]
        pub struct GenericSecretKey<U: $crate::suite::UovParams> {
            sk: $crate::uov::SecretKey<U>,
            #[zeroize(skip)]
            pk: GenericPublicKey<U>,
        }

        impl<U: $crate::suite::UovParams> GenericSecretKey<U> {
            /// Expand the key pair from the encoded secret key.
            pub fn new(bytes: &[u8; SECRET_KEY_BYTES]) -> Self {
                let (sk, pk) = $crate::uov::key_pair_for::<U>(bytes);
                Self { sk, pk: GenericPublicKey(pk) }
            }

            /// Generate a key pair under a shared CRS/epoch `pk_seed` (16 bytes) so all holders in
            /// an epoch share `(P1, P2)` while keeping independent secret oil spaces `O_u` and
            /// domain-separated vinegar seeds.
            pub fn new_with_pk_seed(bytes: &[u8; SECRET_KEY_BYTES], pk_seed: &[u8; PK_SEED_BYTES]) -> Self {
                let (sk, pk) = $crate::uov::key_pair_with_pk_seed_for::<U>(bytes, pk_seed);
                Self { sk, pk: GenericPublicKey(pk) }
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

            /// Generate a key pair using Beullens (ePrint 2026/3081) free public-key compression.
            ///
            /// Returns [`Error::KeyGenFailed`] if rejection sampling exceeds the attempt budget.
            pub fn new_beullens_compressed(bytes: &[u8; SECRET_KEY_BYTES]) -> Result<GenericBeullensKeyPair<U>, Error> {
                let out = $crate::uov::key_pair_beullens_for::<U>(bytes).map_err(|_| Error::KeyGenFailed)?;
                Ok(GenericBeullensKeyPair {
                    secret_key: Self { sk: out.sk, pk: GenericPublicKey(out.pk) },
                    compressed_public_key: out.compressed_pk,
                    attempts: out.attempts,
                })
            }

            /// Generate a fresh Beullens-compressed key pair from a CSPRNG.
            ///
            /// Returns [`Error::KeyGenFailed`] if rejection sampling exceeds the attempt budget.
            pub fn generate_beullens_compressed(
                rng: &mut (impl rand_core::CryptoRng + ?Sized),
            ) -> Result<GenericBeullensKeyPair<U>, Error> {
                let mut bytes = zeroize::Zeroizing::new([0u8; SECRET_KEY_BYTES]);
                rand_core::Rng::fill_bytes(rng, &mut bytes[..]);
                Self::new_beullens_compressed(&bytes)
            }

            /// Encode compact secret key bytes (`vinegar_seed || O`) for Beullens-compressed keys.
            pub fn to_beullens_secret_bytes(&self) -> Box<U::BeullensSecretKeyBytes> {
                self.sk.to_beullens_secret_bytes()
            }

            /// Reconstruct a secret key from compact Beullens secret bytes (`vinegar_seed || O`)
            /// and its matching Beullens-compressed public key without re-solving linear systems.
            ///
            /// Returns [`Error::InvalidKey`] if the secret key does not match the public key.
            pub fn from_beullens_secret_bytes(
                sk_bytes: &U::BeullensSecretKeyBytes,
                pk_bytes: &U::BeullensPublicKeyBytes,
            ) -> Result<Self, Error> {
                let pk = GenericPublicKey::<U>::from_beullens_compressed(pk_bytes);
                let sk = $crate::uov::SecretKey::<U>::from_beullens_secret_bytes(sk_bytes, pk.uov())
                    .map_err(|_| Error::InvalidKey)?;
                Ok(Self { sk, pk })
            }

            /// The public key.
            pub fn public_key(&self) -> &GenericPublicKey<U> {
                &self.pk
            }

            pub(crate) fn derive_preimage(
                &self,
                target: &$crate::uov::Target,
            ) -> Result<U::Preimage, $crate::uov::Error> {
                self.sk.derive_preimage(&self.pk.0, target)
            }
        }

        impl<U: $crate::suite::UovParams> core::fmt::Debug for GenericSecretKey<U> {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct("SecretKey").finish_non_exhaustive()
            }
        }

        #[doc = concat!("An ", $holder, "'s public key.")]
        ///
        /// The encoded public key is [`PUBLIC_KEY_BYTES`] (46,591) bytes. Before it can be used, it
        /// must be expanded with [`PublicKey::new`], which is relatively expensive, so cache the
        /// expanded key across requests rather than expanding it per request.
        pub struct GenericPublicKey<U: $crate::suite::UovParams>($crate::uov::PublicKey<U>);

        impl<U: $crate::suite::UovParams> core::fmt::Debug for GenericPublicKey<U> {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.debug_struct("PublicKey").finish_non_exhaustive()
            }
        }

        impl<U: $crate::suite::UovParams> PartialEq for GenericPublicKey<U> {
            fn eq(&self, other: &Self) -> bool {
                self.0.digest() == other.0.digest() && self.as_bytes() == other.as_bytes()
            }
        }

        impl<U: $crate::suite::UovParams> Eq for GenericPublicKey<U> {}

        impl<U: $crate::suite::UovParams> core::hash::Hash for GenericPublicKey<U> {
            fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
                core::hash::Hash::hash(self.0.digest(), state);
            }
        }

        impl<U: $crate::suite::UovParams> GenericPublicKey<U> {
            /// Expand the encoded public key.
            ///
            /// Key expansion is relatively expensive; callers should cache the expanded
            /// [`PublicKey`] and reuse it across requests rather than expanding per request.
            pub fn new(bytes: &[u8; PUBLIC_KEY_BYTES]) -> Self {
                Self($crate::uov::PublicKey::<U>::new(bytes))
            }

            /// Expand a Beullens (ePrint 2026/3081) compressed public key.
            pub fn from_beullens_compressed(bytes: &U::BeullensPublicKeyBytes) -> Self {
                Self($crate::uov::PublicKey::<U>::from_beullens_compressed(bytes))
            }

            /// Validate prescribed bytes and pack this public key into Beullens compressed format.
            ///
            /// Returns [`Error::InvalidKey`] if this key was not generated with Beullens
            /// compression or has mismatched prescribed `P3` bytes.
            pub fn to_beullens_compressed(&self) -> Result<Box<U::BeullensPublicKeyBytes>, Error> {
                self.0.to_beullens_compressed().map_err(|_| Error::InvalidKey)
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

            pub(crate) fn uov(&self) -> &$crate::uov::PublicKey<U> {
                &self.0
            }
        }
    };
}

pub(crate) use define_keypair;
