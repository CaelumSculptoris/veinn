# VEINN lattice cipher: design and security argument

Status: research design. Nobody outside this project has reviewed it. The argument below
is a proof sketch, not a checked proof, and the parameters rest on estimates of known
attacks. Don't use it to protect real data until it has had independent cryptanalysis.

This describes file format 2. `docs/Vector Encrypted Invertible Neural Network.pdf`
describes an earlier concept (affine coupling with added noise), and its IND-CPA proof does
not apply to this construction.

## Construction

The cipher is a stack of additive coupling layers, the invertible network architecture
known as NICE, and also a Feistel network. A block is `n` 16-bit words split into two
halves, and each layer has two steps:

```
y1 = x1 + F_a(T, x2)   mod 2^16
y2 = x2 + F_b(T, y1)   mod 2^16
```

Each round is `layers_per_round` layers followed by a fixed public shuffle. Inverting a
layer subtracts in the opposite order, so `F` never has to be inverted, and ciphertext is
the same size as plaintext.

The coupling network is a Ring-LWR sample in `R_q = Z_q[X]/(X^h + 1)`, with `h = n / 2`:

```
F_s(T, x) = round_p( H(T, x) * s )
```

| Part | Definition | Network analogy |
|---|---|---|
| `H(T, x)` | SHAKE-256 and rejection sampling to a uniform ring element `a`. Public and unkeyed | Input embedding |
| `s` | A secret, uniform ring element, one per step | Weights of a convolution |
| `round_p` | `v -> v // k`, where `q = k * 2^16 + 1` | Non-linear activation |

Nothing hashes the output of `F`: its 16-bit coefficients are added directly to the data.
The earlier cipher hashed them, which made its security depend on SHAKE, not the lattice.

**Uniformity.** With `q = kp + 1`, floor division gives `k` preimages for each of `0..p-1`.
Only `q - 1` maps outside that range, and when any coefficient does, `F` re-derives `a`
with an incremented counter. So `F`'s output is exactly uniform on `Z_(2^16)^h` whenever
`a * s` is uniform, and no statistical term enters the argument. A simple rounding of a
prime `q` would leave a bias of about `2^-31` per coefficient, which reaches an advantage
near 1 after about `2^46` coefficients.

**Keys.** A seed is stretched with scrypt (`N = 2^17`, salted); a KEM secret is used as is.
The encryption key is `SHAKE(master, "enc", parameters, mode)`, so configurations never
share round keys, and the MAC key is `SHAKE(master, "mac")`. Round secrets expand from the
encryption key. Files are encrypt-then-MAC with HMAC-SHA-256.

**Tweak.** `T` enters every `a`, so each tweak selects an independent permutation. Files
default to `T = (nonce, block index)`. Sectors use `T = sector number`.

## Security argument

Claim: for uniformly random round keys, the cipher is a tweakable strong pseudorandom
permutation if decision Ring-LWR is hard in dimension `h`, with `H` modeled as a random
oracle. Let the adversary make `Q` queries to a cipher with `S = 2 * rounds * layers` steps.

1. **Key expansion.** Replace the secrets with uniform, independent ring elements. The loss
   is the advantage against SHAKE-256 as a PRG keyed by a 256-bit key.
2. **Each step's function.** A distinct `(position, attempt, T, x)` gives an independent
   uniform `a`. `F_s` then returns `round_p(a * s)` for a fixed secret `s`, which is the
   Ring-LWR sample distribution, so a distinguisher for `F_s` is a distinguisher for
   decision Ring-LWR with `Q` samples. Repeating this for each step costs `S * Adv_RLWR`.
3. **Random-function Feistel.** Each `F` is now a uniform random function of `(T, x)`.
   Luby-Rackoff says four steps give a strong PRP, and the result holds over any finite
   abelian group, here `Z_(2^16)^h`. The loss is about `Q^2 / 2^(16h)`, which is negligible
   for every practical `n`. Including `T` in every input gives a tweakable PRP (Liskov,
   Rivest, Wagner). The shuffle and any extra steps are public or independent permutations,
   which can't reduce this.

Total: `Adv <= Adv_PRG + S * Adv_RLWR(h, q, p, Q) + O(Q^2 / 2^(16h))`.

The defaults use 8 steps, twice the minimum, and that margin is a judgment call rather than
something the proof requires.

## Parameters

`python -c "from src.utils.security_estimate import *; print(estimate_round_function(2048, 2013265921))"`
reproduces these. The estimates use core-SVP (Alkim et al. 2016) over the primal and dual
attacks, with rounding modeled as uniform noise of standard deviation `(q/p)/sqrt(12)`. The
same code gives 119, 182 and 255 bits for Kyber, against published 118, 183 and 256.

| `n` | Ring dimension | Classical | Quantum | Use |
|---|---:|---:|---:|---|
| 256 | 128 | 16 | 14 | Experiments only |
| 512 | 256 | 54 | 49 | Experiments only |
| 1024 | 512 | 136 | 124 | Minimum recommended |
| 2048 (default) | 1024 | 317 | 288 | 4 KB sectors |
| 4096 | 2048 | 708 | 643 | 8 KB sectors |

Security is also capped by the 256-bit key at 256 bits classically, and at about 128 against
Grover's algorithm, so `n` above 2048 adds no key strength. Cost is one 4 KB block in about
1.1 ms with NumPy, or 3.85 MB/s on the development machine.

## What is not established

- **Ring-LWR at these parameters is an assumption.** Proofs reducing LWR to LWE need a large
  modulus or few samples. This design uses a small modulus and many samples, as Saber does,
  and relies on no better attack being known. It has one difference worth analysis: `p` is
  large relative to Saber's, so the modulus-to-noise ratio is about `2^17.8`.
- **Many samples under one secret.** A drive can yield `2^40` or more samples per secret. An
  attacker doesn't see them directly, since they are masked by other steps, but the argument
  doesn't take credit for that, and the bound on `Q` deserves real analysis.
- **Random oracle.** `H` is modeled as a random oracle. A quantum adversary may query it in
  superposition, and this sketch does not carry out a QROM proof.
- **Quantum queries to the cipher.** Feistel networks with few rounds have known distinguishers
  if an attacker can query the cipher itself in superposition. This isn't a realistic disk
  threat, and the extra steps are the only allowance made for it.
- **Ring structure.** The estimates treat the ring as an unstructured lattice, as Kyber's
  and Saber's do. A ring-specific attack would not be reflected.
- **Side channels.** This Python and NumPy code is not constant-time. The retry in `F` also
  shows a timing difference, about once per 2 million calls, tied to a secret-dependent value.
- **Authentication in sector mode.** There is no room for a MAC, so a sector write can be
  replaced with an older one. The wide block turns other tampering into a full sector of noise.
- **Determinism in sector mode.** Rewriting identical data to one sector gives identical
  ciphertext, as it does for all length-preserving disk encryption.

## Not yet built

- A real block device layer. `encrypt_sector` and `decrypt_sector` provide the primitive, but
  nothing yet mounts a volume or manages its header and key.
- A constant-time C implementation with AVX2 or NEON NTTs.
- Keystores still use PBKDF2 with 100,000 iterations and AES-128 (Fernet), which is weaker
  than everything they protect.
- The VEINN KEM still uses the older permutation for its public inner step. It adds no
  secrecy, so it can be removed, but that would change the KEM's ciphertexts.
- Independent cryptanalysis, and reduced-round analysis. How few steps can be distinguished
  in practice is an open and useful first question.

## Format 1

Files without a `format` field use the earlier cipher, and they still decrypt. New files
never use it. It worked over `Z_q`, so ciphertext was about 4 times larger, and it hashed
its round function's output, so the lattice added no security. The MAC covers the format
field, so a format 2 file can't be downgraded.

## References

- Luby, Rackoff. How to construct pseudorandom permutations from pseudorandom functions. 1988.
- Anderson, Biham. Two practical and provably secure block ciphers: BEAR and LION. 1996.
- Liskov, Rivest, Wagner. Tweakable block ciphers. 2002.
- Banerjee, Peikert, Rosen. Pseudorandom functions and lattices. 2012. Introduces LWR.
- Alwen, Krenn, Pietrzak, Wichs. Learning with rounding, revisited. 2013.
- Dinh, Krueger, Bengio. NICE: Non-linear independent components estimation. 2014.
- Banerjee et al. SPRING: Fast pseudorandom functions from rounded ring products. 2014.
- Alkim, Ducas, Pöppelmann, Schwabe. Post-quantum key exchange: a new hope. 2016.
- D'Anvers et al. Saber: Module-LWR based key exchange, CPA-secure encryption and CCA-secure KEM. 2018.
