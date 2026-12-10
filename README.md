![alt text](veinn.jpg "But you have heard of me.")
# VEINN: Vector Encrypted Invertible Neural Network

VEINN (Vector Encrypted Invertible Neural Network) is an **experimental
symmetric encryption design** that applies concepts from both
**cryptography** and **invertible neural networks**.

Unlike traditional ciphers such as AES (128-bit block) or ChaCha20
(stream cipher), VEINN works on **large vector states** (e.g., hundreds
or thousands of elements) and transforms them through a sequence of
**invertible layers**. The goal is to combine:

-   **Wide-block encryption** -- improving resistance against
    cut-and-paste and block manipulation attacks.
-   **Post-quantum readiness** -- integration with lattice-based key
    exchange (KEM/DEM).
-   **Novel cryptographic primitives** -- inspired by algebraic
    structures and neural network design.

------------------------------------------------------------------------

## Features

- 🔒 **Large block size**: the default is `n = 2048` words.
- 🧱 **Lattice-based**: coupling layers use a keyed Ring-LWR round function, key material comes from a Ring-LWE PRF, and `n` must be a power of two so `x^n + 1` is cyclotomic.
- 🔑 **Choice of lattice KEM**: Kyber (ML-KEM-768, the default) or the VEINN Ring-LWE KEM.
- 🔄 **Invertible layers**: every round is invertible by design.
- 🧮 **Algebraic S-boxes**: nonlinear layer using modular inverse in a finite field.
- ⚡ **Fast mixing**: intra-block diffusion via NTT convolution.

------------------------------------------------------------------------

## Core Mathematical & Cryptographic Principles

### 1. Modular Arithmetic over a Prime Field

All operations are performed modulo a large prime `q`.
This provides a clean algebraic structure (a finite field), which
ensures invertibility of multiplicative operations and supports modular
inverse S-boxes.

### 2. Invertible Coupling Layers

Borrowed from invertible neural networks (e.g., RealNVP, Glow):
- The state vector is split into halves `(x1, x2)`.
- One half is updated using a function of the other, then roles are
swapped.
- These transformations are inherently invertible, ensuring
reversibility for encryption/decryption.

### 3. Nonlinear Substitution (S-box Layer)

Nonlinearity is introduced by applying a **modular inverse S-box**
elementwise:

\[ y = x\^{-1} `\pmod `{=tex}q \]

This acts like the AES S-box but over a large finite field, ensuring
algebraic complexity and confusion.

### 4. Diffusion via NTT Convolution

VEINN uses the **Number Theoretic Transform (NTT)** to mix elements of
the state:
- Similar to the FFT, but defined over modular arithmetic.
- Ensures that small changes in input propagate across the entire state
vector.
- Provides strong diffusion and algebraic structure useful for
cryptographic mixing.

### 5. Key Injection

At each round, subkeys derived from the master key are injected via
addition or multiplication modulo `q`.
This ensures dependence on secret key material at every transformation
step.

### 6. Round Composition

Each round consists of: 
1. Coupling layer (invertible transformation).
2. Nonlinear modular inverse S-box.
3. NTT-based mixing / permutation.
4. Key injection.

Decryption is simply the inverse sequence of these steps.

------------------------------------------------------------------------

## Why This Matters

-   **Novelty**: Introduces neural-network-style invertible layers into
    symmetric cryptography.
-   **Security Goals**: Wide-block design for stronger resistance
    against structural attacks.
-   **Post-Quantum Context**: Intended for use with lattice-based KEMs
    in hybrid encryption.
-   **Research Value**: Serves as a testbed for exploring the fusion of
    algebraic cryptography and ML-inspired invertibility.

------------------------------------------------------------------------

## Summary

VEINN is **not a drop-in AES replacement**, but a **research-oriented
cipher construction**.
It demonstrates how modular arithmetic, NTT-based mixing, and invertible
neural network principles can be combined to build a new family of
wide-block encryption schemes.

------------------------------------------------------------------------

**Note**: This project is purely experimental. The security of VEINN has
not been formally established.

------------------------------------------------------------------------

## How It Works

A VEINN encryption round consists of:

1.  **Coupling Layer**
    -   The state vector is split into two halves `(x1, x2)`.
    -   One half is updated based on the other using modular arithmetic,
        convolutions, and nonlinearities.
    -   Structure ensures invertibility (like RealNVP or Glow in ML).
2.  **Nonlinear Layer (S-box)**
    -   Each element is transformed with a modular inverse function:
        `y = x⁻¹ mod q` (with special handling for zero).
    -   This provides nonlinearity and confusion, analogous to AES
        S-boxes.
3.  **Mixing / Permutation**
    -   The vector is permuted or mixed using **NTT-based
        convolutions**.
    -   This spreads information across all positions, ensuring
        diffusion.
4.  **Key Injection**
    -   Key material is added or multiplied into the state at each
        round.

Repeat these steps for multiple rounds (e.g. 12--20). Decryption works
by running the exact inverse of each step in reverse order.

------------------------------------------------------------------------

## Why VEINN?

-   **Wide-block security**: Resists cut-and-paste and
    block-rearrangement attacks that plague small-block ciphers.
-   **Post-quantum integration**: Designed to be paired with
    lattice-based KEMs (e.g., Kyber) as a DEM in hybrid encryption.
-   **Novel construction**: Bridges machine learning concepts
    (invertible networks) with cryptographic design.
-   **Strong diffusion**: NTT convolution mixes entire vectors quickly.

------------------------------------------------------------------------

## Example Use Cases

-   Encrypting large database fields or disk sectors as a single block.
-   Serving as the symmetric component in **PQ KEM/DEM hybrids**.
-   A research platform for testing ML-inspired invertible layers in
    crypto.

------------------------------------------------------------------------

## Getting Started

``` bash
git clone https://github.com/caelumsculptoris/veinn
cd veinn
python3 -m venv veinn
source bin/activate
pip install -r requirements.txt
python3 -m src.main
```

### CLI parameters

```bash
# Public-key encryption (add --kem veinn to use the Ring-LWE KEM)
python3 -m src.main generate_keypair
python3 -m src.main public_encrypt --message "hello" --out_file msg
python3 -m src.main public_decrypt --encfile msg.json

# Shared secret seed, given directly or held in a keystore
python3 -m src.main veinn_encrypt --seed "$SEED" --in_path photo.jpg --file_type bin --out_file photo
python3 -m src.main veinn_decrypt --seed "$SEED" --encfile photo.bin --file_type bin --out_path photo.jpg
```

Decrypted output is written byte for byte to `--out_path` (default `decrypted.txt`).

Every value is checked before any work starts. Unknown options are errors.

| Option | Accepted values | Default |
|---|---|---|
| `--n` | Power of two, 8 to 32768 | 2048 |
| `--rounds` | 1 to 256 | 15 |
| `--layers_per_round` | 1 to 256; `rounds * layers_per_round` must be at least 2 | 15 |
| `--shuffle_stride` | Odd, up to 32768, not 1 mod `n` | 15 |
| `--q` | Prime, 65537 to 3037000493 | 2013265921 |
| `--seed_len` | 32 to 1024 bytes | 32 |
| `--nonce` | Base64 of 16 to 1024 bytes | Random |
| `--mode` | `cbc`, `ctr`, `cfb`, `ecb` | `cbc` |
| `--file_type` | `json`, `bin` | `json` |
| `--validity_window` | 1 second to 10 years | 3600 |

`generate_keypair --kem veinn` creates a Ring-LWE key, optionally with `--n` and `--q`. The
key file records its KEM, so `public_encrypt` and `public_decrypt` pick it up automatically.

Run the tests with `python -m unittest discover tests`. Set `VEINN_SLOW_TESTS=1` to add
the full-size sweep (`n` up to 2048, up to 30 rounds and 30 layers), which takes a while.

### Browser dashboard

Build the React component and start the Python bridge with:

```bash
 npm install
 npm run build
python3 web.py
```

Then open <http://127.0.0.1:8765>. The dashboard forwards the configured
vector parameters, seed/key paths, chaining mode, nonce, output format, and
validity window to the Python encryption and decryption functions. It is a
local research interface only; it does not make VEINN production-safe.

For React development with hot reload, run the Python bridge in one terminal
and `npm run dev` in another. Open <http://127.0.0.1:5173>.

### Run with Docker

Build the dashboard image and start it with Docker Compose:

```bash
docker compose up --build
```

Open <http://127.0.0.1:8765>. Generated keys, keystores, and encrypted files
are stored in the `veinn-data` Docker volume and remain available after the
container is recreated. Stop the service with `docker compose down`.

If port 8765 is already in use, choose another local port, for example:

```bash
VEINN_PORT=18765 docker compose up --build
```

Then open <http://127.0.0.1:18765>.

The dashboard is exposed on the local machine only and is intended for local
research use; it does not provide authentication.
------------------------------------------------------------------------

## Security Notes

-   No formal proofs of security yet. (Potentially reduces to RLWE)
-   Needs analysis against differential, linear, algebraic, and
    structural attacks.
-   Provided *solely* as a research artifact. Do not deploy in
    production.

------------------------------------------------------------------------

## TODO

- E2E Tests
- Documentation refactor
- Numpy array replacement 
- C version
- Self authored research paper

------------------------------------------------------------------------

## Citation

If you use VEINN in academic work:

    @misc{veinn2025,
      title   = {VEINN: Vector Encrypted Invertible Neural Network},
      author  = {Cal Sculptoris},
      year    = {2025},
      note    = {Research prototype, https://github.com/caelumsculptoris/veinn}
    }

------------------------------------------------------------------------

## License

MIT License --- see [LICENSE](LICENSE).
