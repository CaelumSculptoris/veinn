![alt text](veinn.jpg "But you have heard of me.")
# VEINN: Vector Encrypted Invertible Neural Network

VEINN (Vector Encrypted Invertible Neural Network) is an **experimental wide-block cipher**
built as an invertible neural network whose coupling networks are lattice samples. Its
security is designed to reduce to the hardness of Ring Learning With Rounding (Ring-LWR).

**This is a research design that has had no independent review.** Don't rely on it to protect
real data. See [docs/lattice-design.md](docs/lattice-design.md) for the full construction,
the security argument, and what is not established.

------------------------------------------------------------------------

## Features

- 🧱 **Security from a lattice problem**: the round function's output is a raw Ring-LWR sample, added directly to the data.
- 🧠 **An invertible network**: additive coupling layers with a secret ring convolution as weights and rounding as the activation.
- 📏 **Length-preserving**: 4 KB in, 4 KB out, so it can fit disk sectors. The default `n = 2048` is one 4 KB sector.
- 🌊 **Whole-block diffusion**: changing one word changes the entire block.
- 💽 **Tweakable**: each sector or block number selects an independent permutation, through `encrypt_sector` and `decrypt_sector`.
- 🔑 **Choice of lattice KEM**: Kyber (ML-KEM-768, the default) or the experimental VEINN Ring-LWE KEM.
- 🔐 **Authenticated files**: encrypt-then-MAC, with scrypt for seeds and keys bound to the settings used.

------------------------------------------------------------------------

## How It Works

A block of `n` 16-bit words is split into two halves. Each coupling layer updates each half
from the other, so it inverts exactly even though the network itself is lossy:

```
y1 = x1 + F_a(T, x2)  mod 2^16
y2 = x2 + F_b(T, y1)  mod 2^16

F_s(T, x) = round_p( H(T, x) * s )  in Z_q[X]/(X^(n/2) + 1),  p = 2^16
```

1.  **Embedding**: `H` hashes the tweak `T` and input `x` to a uniform public ring element.
2.  **Convolution**: it is multiplied by `s`, a secret ring element, using the NTT.
3.  **Activation**: rounding from `q` down to `p = 2^16` discards about 15 bits per coefficient, which plays the role of the noise in a lattice problem.

Each round is a stack of layers followed by a fixed shuffle. The defaults use 2 rounds of 2
layers, or 8 Feistel steps, against a theoretical minimum of 4.

Telling `F` from random means solving decision Ring-LWR, and Luby-Rackoff turns four such
steps into a strong pseudorandom permutation. Estimated cost of known lattice attacks:

| `n` | Classical | Quantum | |
|---|---:|---:|---|
| 256 | 2^16 | 2^14 | Experiments only |
| 1024 | 2^136 | 2^124 | Minimum recommended |
| 2048 (default) | 2^317 | 2^288 | Limited in practice by the 256-bit key |

In Python with NumPy it runs at about 3.85 MB/s. A C implementation is the next step for speed.

Files from before this design (format 1) still decrypt, but new files never use that cipher.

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
| `--n` | Power of two, 8 to 32768; use at least 1024 | 2048 |
| `--rounds` | 1 to 256 | 2 |
| `--layers_per_round` | 1 to 256; `rounds * layers_per_round` must be at least 2 | 2 |
| `--shuffle_stride` | Odd, up to 32768, not 1 mod `n` | 15 |
| `--q` | Prime, 1 mod 65536, at least 2^28, up to 3037000493 | 2013265921 |
| `--seed_len` | 32 to 1024 bytes | 32 |
| `--nonce` | Base64 of 16 to 1024 bytes | Random |
| `--mode` | `tweak`, `cbc`, `ctr`, `cfb`, `ecb` | `tweak` |
| `--file_type` | `json`, `bin` | `json` |
| `--validity_window` | 1 second to 10 years | 3600 |

`generate_keypair --kem veinn` creates a Ring-LWE key, optionally with `--n` and `--q`. The
key file records its KEM, so `public_encrypt` and `public_decrypt` pick it up automatically.

Run the tests with `python -m unittest discover tests`. Set `VEINN_SLOW_TESTS=1` to add
the full-size sweep (`n` up to 2048, up to 30 rounds and 30 layers), which takes a while.

### Web interface

Build the React interface and start the Python server with:

```bash
 npm install
 npm run build
python3 web.py
```

Then open <http://127.0.0.1:8765>. Guided wizards cover encrypting, decrypting,
and creating keypairs and keystores. Decryption reads the method and cipher
parameters from the file, so you only supply the secret or key.

Everything the interface creates or receives stays in one workspace folder:
`workspace/` in this repository, or the folder set by `VEINN_DATA_DIR`. Requests
can only name files directly inside it, existing files are never overwritten,
and uploads are limited to 64 MB.

You can edit the cipher settings when decrypting, but a file only decrypts correctly
with the settings it was encrypted with. Its authenticity check covers those settings,
so output produced with any others is marked as unverified.

An encrypted file comes with a `key_` partner file, and decryption needs both.
Download them together as a `.zip` bundle, which the decrypt wizard accepts.

The standard settings encrypt about 3.85 MB/s, plus about 0.2 seconds to stretch a
seed. A job can't be cancelled once it starts. The interface is a local research tool only; it does not make
VEINN production-safe.

The API only answers requests addressed to `127.0.0.1`, `localhost` or `::1`, which
stops other websites from reaching it through your browser. To serve it under another
hostname, list it in `VEINN_ALLOWED_HOSTS` (comma-separated). There is no
authentication, so don't expose it to a network.

For React development with hot reload, run the Python server in one terminal
and `npm run dev` in another. Open <http://127.0.0.1:5173>.

### Run with Docker

Build the image and start it with Docker Compose:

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

The interface is exposed on the local machine only and is intended for local
research use; it does not provide authentication.
------------------------------------------------------------------------

## Security Notes

-   The reduction to Ring-LWR is a proof sketch, and Ring-LWR at these parameters is an
    assumption. See [docs/lattice-design.md](docs/lattice-design.md).
-   No independent cryptanalysis yet, and the Python code is not constant-time.
-   Provided *solely* as a research artifact. Do not deploy in production.

------------------------------------------------------------------------

## TODO

- E2E Tests
- Documentation refactor
- Numpy array replacement 
- C version
- Block device layer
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
