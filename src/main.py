import os
import sys
import json
import argparse
from src.utils.keygen import (generate_keypair, public_key_file, KEM_RECOMMENDED_N)
from src.utils.keystore import (create_keystore, store_key_in_keystore, load_or_create_seed, retrieve_seed)
from src.utils.menu import(
    menu_encrypt_with_pub, menu_decrypt_with_priv, menu_generate_keystore,
    menu_encrypt_with_public_veinn, menu_decrypt_with_public_veinn, menu_generate_keypair,
    menu_veinn_from_seed
    )
from src.models import (
    VeinnParams, bcolors, CHAINING_MODES, DEFAULT_MODE, FILE_TYPES, KEMS, MIN_N, MAX_N, MAX_ROUNDS,
    MAX_LAYERS_PER_ROUND, MAX_SHUFFLE_STRIDE, MIN_Q, MAX_Q, MIN_SEED_LEN, MAX_SEED_LEN,
    MIN_NONCE_LEN, MAX_NONCE_LEN, MAX_VALIDITY_WINDOW
)
from src.core import (encrypt_with_pub, decrypt_with_priv, encrypt_with_public_veinn, decrypt_with_public_veinn, veinn_from_seed, parse_nonce)

def add_cipher_arguments(parser):
    """Add the options shared by every command that builds VeinnParams."""
    parser.add_argument("--n", type=int, default=VeinnParams.n, help=f"Words per block: a power of two from {MIN_N} to {MAX_N} (default %(default)s)")
    parser.add_argument("--rounds", type=int, default=VeinnParams.rounds, help=f"Cipher rounds: 1 to {MAX_ROUNDS} (default %(default)s)")
    parser.add_argument("--layers_per_round", type=int, default=VeinnParams.layers_per_round, help=f"Coupling layers per round: 1 to {MAX_LAYERS_PER_ROUND} (default %(default)s)")
    parser.add_argument("--shuffle_stride", type=int, default=VeinnParams.shuffle_stride, help=f"Odd, up to {MAX_SHUFFLE_STRIDE}, and not 1 mod n (default %(default)s)")
    parser.add_argument("--q", type=int, default=VeinnParams.q, help="Prime modulus: 1 mod 65536 and at least 2^28 (default %(default)s)")
def add_input_arguments(parser):
    """Add the plaintext source: a message or a file, not both."""
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--message", help="Text message to encrypt")
    source.add_argument("--in_path", help="Input file path")

def add_seed_arguments(parser):
    """Add the shared seed source: given directly, or held in a keystore."""
    parser.add_argument("--seed", help="Shared secret seed")
    parser.add_argument("--keystore", help="Keystore holding the seed, with --passphrase and --key_name")
    parser.add_argument("--passphrase", help="Keystore passphrase")
    parser.add_argument("--key_name", help="Name of the seed in the keystore")

def seed_from_args(args, seed_lookup):
    """Resolve the seed options, using seed_lookup for the keystore case."""
    keystore_options = (args.keystore, args.passphrase, args.key_name)
    if args.seed and any(option is not None for option in keystore_options):
        raise ValueError("Use either --seed or the keystore options, not both")
    if args.seed:
        return args.seed
    if all(keystore_options):
        return seed_lookup(args.passphrase, args.key_name, args.keystore)
    raise ValueError("A seed is required: use --seed, or --keystore with --passphrase and --key_name")

def main():
    parser = argparse.ArgumentParser(description="VEINN - Vector Encrypted Invertible Neural Network")
    subparsers = parser.add_subparsers(dest="command")

    create_keystore_parser = subparsers.add_parser("create_keystore", help="Create encrypted keystore")
    create_keystore_parser.add_argument("--passphrase", required=True, help="Keystore passphrase")
    create_keystore_parser.add_argument("--keystore_file", default="keystore.json", help="Keystore filename")

    generate_parser = subparsers.add_parser("generate_keypair", help="Generate keypair")
    generate_parser.add_argument("--pubfile", default="public_key.json", help="Public key filename")
    generate_parser.add_argument("--privfile", default="private_key.json", help="Private key filename")
    generate_parser.add_argument("--keystore", default="keystore.json", help="Keystore filename")
    generate_parser.add_argument("--passphrase", help="Keystore passphrase")
    generate_parser.add_argument("--key_name", help="Key name in keystore")
    generate_parser.add_argument("--kem", choices=KEMS, default="kyber", help="Key encapsulation method (default %(default)s)")
    generate_parser.add_argument("--n", type=int, help=f"Ring dimension for --kem veinn: a power of two, at least 32 (default {VeinnParams.n})")
    generate_parser.add_argument("--q", type=int, help=f"Prime modulus for --kem veinn (default {VeinnParams.q})")

    public_encrypt_parser = subparsers.add_parser("public_encrypt", help="Encrypt with public key")
    public_encrypt_parser.add_argument("--pubfile", default="public_key.json", help="Public key file")
    add_input_arguments(public_encrypt_parser)
    public_encrypt_parser.add_argument("--file_type", choices=FILE_TYPES, default="json", help="File type [JSON/BIN]")
    add_cipher_arguments(public_encrypt_parser)
    public_encrypt_parser.add_argument("--seed_len", type=int, default=32, help=f"Seed length in bytes: {MIN_SEED_LEN} to {MAX_SEED_LEN} (default %(default)s)")
    public_encrypt_parser.add_argument("--nonce", help=f"Custom nonce: base64 of {MIN_NONCE_LEN} to {MAX_NONCE_LEN} bytes")
    public_encrypt_parser.add_argument("--out_file", default="enc_pub")
    public_encrypt_parser.add_argument("--mode", choices=CHAINING_MODES, default=DEFAULT_MODE)

    public_decrypt_parser = subparsers.add_parser("public_decrypt", help="Decrypt with private key")
    public_decrypt_parser.add_argument("--keystore", default="keystore.json")
    public_decrypt_parser.add_argument("--privfile", default="private_key.json")
    public_decrypt_parser.add_argument("--encfile", default="enc_pub.json")
    public_decrypt_parser.add_argument("--passphrase")
    public_decrypt_parser.add_argument("--key_name")
    public_decrypt_parser.add_argument("--file_type", choices=FILE_TYPES, default="json")
    public_decrypt_parser.add_argument("--validity_window", type=int, default=VeinnParams.valid, help=f"Maximum message age in seconds: 1 to {MAX_VALIDITY_WINDOW} (default %(default)s)")
    public_decrypt_parser.add_argument("--out_path", default="decrypted.txt", help="File to write the decrypted bytes to (default %(default)s)")

    veinn_encrypt_parser = subparsers.add_parser("veinn_encrypt", help="Encrypt with a shared secret seed")
    add_seed_arguments(veinn_encrypt_parser)
    add_input_arguments(veinn_encrypt_parser)
    veinn_encrypt_parser.add_argument("--file_type", choices=FILE_TYPES, default="json", help="File type [JSON/BIN]")
    add_cipher_arguments(veinn_encrypt_parser)
    veinn_encrypt_parser.add_argument("--nonce", help=f"Custom nonce: base64 of {MIN_NONCE_LEN} to {MAX_NONCE_LEN} bytes")
    veinn_encrypt_parser.add_argument("--out_file", default="enc_pub_veinn")
    veinn_encrypt_parser.add_argument("--mode", choices=CHAINING_MODES, default=DEFAULT_MODE)

    veinn_decrypt_parser = subparsers.add_parser("veinn_decrypt", help="Decrypt with a shared secret seed")
    add_seed_arguments(veinn_decrypt_parser)
    veinn_decrypt_parser.add_argument("--encfile", default="enc_pub_veinn.json")
    veinn_decrypt_parser.add_argument("--file_type", choices=FILE_TYPES, default="json")
    veinn_decrypt_parser.add_argument("--validity_window", type=int, default=VeinnParams.valid, help=f"Maximum message age in seconds: 1 to {MAX_VALIDITY_WINDOW} (default %(default)s)")
    veinn_decrypt_parser.add_argument("--out_path", default="decrypted.txt", help="File to write the decrypted bytes to (default %(default)s)")

    public_veinn_parser = subparsers.add_parser("public_veinn", help="Derive a VEINN key from a seed and show its parameters")
    public_veinn_parser.add_argument("--seed", required=True)
    add_cipher_arguments(public_veinn_parser)

    # parse_args, not parse_known_args: a mistyped option must not silently run with defaults
    args = parser.parse_args()

    try:
        match args.command:
            case "create_keystore":
                create_keystore(args.passphrase, args.keystore_file)
                print(f"Keystore created: {args.keystore_file}")
            case "generate_keypair":
                keypair = generate_keypair(args.kem, args.n, args.q)
                if args.kem == "veinn" and keypair["params"]["n"] < KEM_RECOMMENDED_N:
                    print(f"{bcolors.WARNING}WARNING: n below {KEM_RECOMMENDED_N} may not reach 128-bit Ring-LWE security{bcolors.ENDC}")
                with open(args.pubfile, "w") as f:
                    json.dump(public_key_file(keypair), f)
                if args.keystore and args.passphrase and args.key_name:
                    store_key_in_keystore(args.passphrase, args.key_name, keypair, args.keystore)
                    print(f"{args.kem} keys generated: {args.pubfile} (public), private stored in keystore")
                else:
                    with open(args.privfile, "w") as f:
                        json.dump(keypair, f)
                    print(f"{args.kem} keys generated: {args.pubfile} (public), {args.privfile} (private)")
            case "public_encrypt":
                vp = VeinnParams(
                    n=args.n,
                    rounds=args.rounds,
                    layers_per_round=args.layers_per_round,
                    shuffle_stride=args.shuffle_stride,
                    q=args.q
                )
                nonce = parse_nonce(args.nonce)
                encrypt_with_pub(
                    pubfile=args.pubfile,
                    file_type=args.file_type,
                    message=args.message,
                    in_path=args.in_path,
                    vp=vp,
                    seed_len=args.seed_len,
                    nonce=nonce,
                    out_file=args.out_file,
                    mode=args.mode
                )
            case "public_decrypt":
                decrypt_with_priv(
                    keystore=args.keystore,
                    privfile=args.privfile,
                    encfile=args.encfile,
                    passphrase=args.passphrase,
                    key_name=args.key_name,
                    file_type=args.file_type,
                    validity_window=args.validity_window,
                    out_path=args.out_path
                )
            case "veinn_encrypt":
                vp = VeinnParams(
                    n=args.n,
                    rounds=args.rounds,
                    layers_per_round=args.layers_per_round,
                    shuffle_stride=args.shuffle_stride,
                    q=args.q
                )
                encrypt_with_public_veinn(
                    seed_input=seed_from_args(args, load_or_create_seed),
                    file_type=args.file_type,
                    message=args.message,
                    in_path=args.in_path,
                    vp=vp,
                    out_file=args.out_file,
                    nonce=parse_nonce(args.nonce),
                    mode=args.mode
                )
            case "veinn_decrypt":
                decrypt_with_public_veinn(
                    seed_input=seed_from_args(args, retrieve_seed),
                    file_type=args.file_type,
                    enc_file=args.encfile,
                    validity_window=args.validity_window,
                    out_path=args.out_path
                )
            case "public_veinn":
                vp = VeinnParams(
                    n=args.n,
                    rounds=args.rounds,
                    layers_per_round=args.layers_per_round,
                    shuffle_stride=args.shuffle_stride,
                    q=args.q
                )
                veinn_from_seed(args.seed, vp)
            case _:
                _=os.system("cls") | os.system("clear")
                while True:
                    print(f"{bcolors.WARNING}{bcolors.BOLD}VEINN - Vector Encrypted Invertible Neural Network{bcolors.ENDC}")
                    print(f"{bcolors.GREY}{bcolors.BOLD}(]≡≡≡≡ø‡»{bcolors.OKCYAN}========================================-{bcolors.ENDC}")
                    print("")
                    print(f"{bcolors.BOLD}1){bcolors.ENDC} Create encrypted keystore")
                    print(f"{bcolors.BOLD}2){bcolors.ENDC} Generate keypair (public/private)")
                    print(f"{bcolors.BOLD}3){bcolors.ENDC} Encrypt with recipient public key")
                    print(f"{bcolors.BOLD}4){bcolors.ENDC} Decrypt with private key")
                    print(f"{bcolors.BOLD}5){bcolors.ENDC} Encrypt with a shared secret seed")
                    print(f"{bcolors.BOLD}6){bcolors.ENDC} Decrypt with a shared secret seed")
                    print(f"{bcolors.BOLD}7){bcolors.ENDC} Derive public VEINN from seed")                    
                    print(f"{bcolors.BOLD}0){bcolors.ENDC} Exit")
                    print("")
                    choice = input(f"{bcolors.BOLD}Choice: {bcolors.ENDC}").strip()
                    try:
                        match choice:
                            case "0":
                                break
                            case "1":
                                menu_generate_keystore()                                
                            case "2":
                                menu_generate_keypair()
                            case "3":
                                menu_encrypt_with_pub()
                            case "4":
                                menu_decrypt_with_priv()
                            case "5":
                                menu_encrypt_with_public_veinn()
                            case "6":
                                menu_decrypt_with_public_veinn()
                            case "7":
                                menu_veinn_from_seed()
                            case _:
                                print("Invalid choice")
                    except Exception as e:
                        print(f"{bcolors.FAIL}ERROR:{bcolors.ENDC}", e)
                    _=input(f"{bcolors.OKGREEN}Enter to continue...{bcolors.ENDC}")
                    _=os.system("cls") | os.system("clear")
    except Exception as e:
        print(f"{bcolors.FAIL}ERROR:{bcolors.ENDC}", e)
        sys.exit(1)

if __name__ == "__main__":
    main()