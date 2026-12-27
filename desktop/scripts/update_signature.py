"""Sign and check update files, with nothing to install.

    python3 desktop/scripts/update_signature.py fingerprint            # of MODELANVIL_UPDATER_PUBKEY
    python3 desktop/scripts/update_signature.py verify --pubkey-file KEY.pub FILE...
    python3 desktop/scripts/update_signature.py sign FILE...           # key from TAURI_SIGNING_PRIVATE_KEY
    python3 desktop/scripts/update_signature.py throwaway --out DIR    # a key for a test build

The desktop app's updater accepts minisign signatures. The job that holds the
real update key signs with this file instead of the Tauri command, so that no
downloaded package ever runs where the key can be read. It needs only Python's
standard library and the `openssl` command, version 3 or later, which does the
Ed25519 arithmetic. The files are the same as those of `tauri signer`, which makes the
real key pair.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

# DER around a raw Ed25519 private seed (RFC 8410) and a raw public key.
PRIVATE_DER = bytes.fromhex("302e020100300506032b657004220420")
PUBLIC_DER = bytes.fromhex("302a300506032b6570032100")
# The first openssl on a runner can be too old, or LibreSSL without Ed25519 (macOS), so these are tried too.
OPENSSL = ("openssl", "/opt/homebrew/opt/openssl@3/bin/openssl", "/usr/local/opt/openssl@3/bin/openssl",
           "C:/Program Files/Git/mingw64/bin/openssl.exe", "C:/Program Files/Git/usr/bin/openssl.exe",
           "C:/Program Files/OpenSSL/bin/openssl.exe")


class SignatureError(Exception):
    pass


@dataclass(frozen=True)
class PublicKey:
    key_id: bytes
    raw: bytes

    @property
    def name(self) -> str:
        """The ID minisign prints for a key, such as 3649BDBF35DF5F9E."""
        return self.key_id[::-1].hex().upper()

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the key, in groups people can compare."""
        digest = hashlib.sha256(self.raw).hexdigest().upper()
        return " ".join(digest[i : i + 4] for i in range(0, 64, 4))

    def encoded(self) -> str:
        """The form MODELANVIL_UPDATER_PUBKEY and the app's configuration use."""
        line = base64.b64encode(b"Ed" + self.key_id + self.raw).decode()
        return base64.b64encode(f"untrusted comment: minisign public key: {self.name}\n{line}\n".encode()).decode()


@dataclass(frozen=True)
class PrivateKey:
    seed: bytes
    public: PublicKey


def _payload(text: str, what: str) -> bytes:
    """The bytes on the second line of a minisign file, given as text or as base64 of that text."""
    text = text.strip()
    if not text.startswith("untrusted comment:"):
        try:
            text = base64.b64decode(text, validate=True).decode()
        except ValueError:
            raise SignatureError(f"This is not a {what}.") from None
    try:
        return base64.b64decode(text.splitlines()[1], validate=True)
    except (IndexError, ValueError):
        raise SignatureError(f"This is not a {what}.") from None


def read_public(text: str) -> PublicKey:
    raw = _payload(text, "public key")
    if len(raw) != 42 or raw[:2] != b"Ed":
        raise SignatureError("This is not a public key.")
    return PublicKey(raw[2:10], raw[10:])


def _scrypt(password: str, salt: bytes, operations: int, memory: int) -> bytes:
    """scrypt with the parameters minisign derives from its two limits."""
    operations, block = max(32768, operations), 8
    if operations < memory // 32:
        most, parallel = operations // (block * 4), 1
    else:
        most, parallel = memory // (block * 128), 0
    log = next((n for n in range(1, 63) if 1 << n > most // 2), 63)
    if not parallel:
        parallel = min(0x3FFFFFFF, (operations // 4) >> log) // block
    if log > 22:
        raise SignatureError("The private key asks for too much memory.")
    return hashlib.scrypt(password.encode(), salt=salt, n=1 << log, r=block, p=parallel,
                          maxmem=256 * block * (1 << log) + (1 << 22), dklen=104)


def read_private(text: str, password: str = "") -> PrivateKey:
    raw = _payload(text, "private key")
    if len(raw) != 158 or raw[:2] != b"Ed" or raw[4:6] != b"B2":
        raise SignatureError("This is not a private key.")
    protection, salt, body = raw[2:4], raw[6:38], raw[54:158]
    if protection == b"Sc":
        stream = _scrypt(password, salt, int.from_bytes(raw[38:46], "little"), int.from_bytes(raw[46:54], "little"))
        body = bytes(a ^ b for a, b in zip(body, stream, strict=True))
    elif protection != b"\0\0":
        raise SignatureError("This private key uses a protection this script does not know.")
    key_id, seed, public, checksum = body[:8], body[8:40], body[40:72], body[72:]
    if hashlib.blake2b(b"Ed" + body[:72], digest_size=32).digest() != checksum:
        raise SignatureError("The password does not open this private key.")
    return PrivateKey(seed, PublicKey(key_id, public))


def _openssl(*arguments: str) -> subprocess.CompletedProcess:
    seen = []
    for name in OPENSSL:
        program = shutil.which(name)
        if not program:
            continue
        version = subprocess.run([program, "version"], capture_output=True, text=True).stdout.strip()
        found = re.match(r"OpenSSL (\d+)\.", version)
        if found and int(found[1]) >= 3:
            return subprocess.run([program, *arguments], capture_output=True)
        seen.append(f"{program} is {version or 'not usable'}")
    raise SignatureError("Signing and checking updates needs the openssl command, version 3 or later. "
                         + ("Found: " + "; ".join(seen) if seen else "None was found."))


def _in_files(run, *contents: bytes):
    """Call ``run`` with the paths of private temporary files holding ``contents``."""
    with tempfile.TemporaryDirectory() as folder:  # made with mode 0700
        paths = []
        for index, content in enumerate(contents):
            path = Path(folder) / str(index)
            path.write_bytes(content)
            paths.append(str(path))
        return run(*paths)


def _sign_bytes(key: PrivateKey, message: bytes) -> bytes:
    result = _in_files(lambda private, data: _openssl("pkeyutl", "-sign", "-rawin", "-keyform", "DER", "-inkey", private, "-in", data),
                       PRIVATE_DER + key.seed, message)
    if result.returncode or len(result.stdout) != 64:
        raise SignatureError("openssl could not sign.")
    return result.stdout


def _verify_bytes(key: PublicKey, message: bytes, signature: bytes) -> bool:
    result = _in_files(lambda public, data, given: _openssl("pkeyutl", "-verify", "-rawin", "-pubin", "-keyform", "DER", "-inkey", public,
                                                            "-in", data, "-sigfile", given),
                       PUBLIC_DER + key.raw, message, signature)
    return result.returncode == 0


def _digest(path: Path) -> bytes:
    digest = hashlib.blake2b()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.digest()


def sign_file(path: Path, key: PrivateKey, version: str, *, now: int | None = None) -> Path:
    """Write ``<file>.sig``. The version is signed too, so an old file can't be passed off as a new release."""
    if not re.fullmatch(r"[0-9A-Za-z.+-]+", version):
        raise SignatureError(f"Not a version: {version!r}")
    signature = _sign_bytes(key, _digest(path))
    comment = f"timestamp:{int(time.time()) if now is None else now}\tfile:{path.name}\tversion:{version}"
    text = "\n".join((
        "untrusted comment: signature from tauri secret key",
        base64.b64encode(b"ED" + key.public.key_id + signature).decode(),
        f"trusted comment: {comment}",
        base64.b64encode(_sign_bytes(key, signature + comment.encode())).decode(),
    )) + "\n"
    target = path.with_name(path.name + ".sig")
    target.write_text(base64.b64encode(text.encode()).decode(), encoding="utf-8")
    verify_file(path, key.public, version)  # never hand out a signature the app would refuse
    return target


def verify_file(path: Path, key: PublicKey, version: str | None = None) -> str:
    """Check ``<file>.sig`` and return its signed comment."""
    refused = SignatureError(f"The signature of {path.name} does not match the file and the key {key.name}.")
    try:
        lines = base64.b64decode(path.with_name(path.name + ".sig").read_text(encoding="utf-8")).decode().splitlines()
        raw, final = base64.b64decode(lines[1]), base64.b64decode(lines[3])
        comment = lines[2].removeprefix("trusted comment: ")
    except (OSError, ValueError, IndexError):
        raise refused from None
    if raw[:2] != b"ED" or raw[2:10] != key.key_id or len(raw) != 74:
        raise refused
    if not _verify_bytes(key, _digest(path), raw[10:]) or not _verify_bytes(key, raw[10:] + comment.encode(), final):
        raise refused
    if version is not None and f"version:{version}" not in comment.split("\t"):
        raise SignatureError(f"The signature of {path.name} is not for version {version}.")
    return comment


def throwaway() -> tuple[str, PublicKey]:
    """A key pair for test builds, without a password. Returns the private key file's text."""
    seed = secrets.token_bytes(32)
    result = _in_files(lambda private: _openssl("pkey", "-inform", "DER", "-in", private, "-pubout", "-outform", "DER"), PRIVATE_DER + seed)
    if result.returncode or not result.stdout.startswith(PUBLIC_DER):
        raise SignatureError("openssl could not make a key.")
    public = PublicKey(secrets.token_bytes(8), result.stdout[len(PUBLIC_DER):])
    body = public.key_id + seed + public.raw
    raw = b"Ed" + b"\0\0" + b"B2" + bytes(48) + body + hashlib.blake2b(b"Ed" + body, digest_size=32).digest()
    return f"untrusted comment: throwaway test key\n{base64.b64encode(raw).decode()}\n", public


def private_from(env: dict[str, str]) -> PrivateKey:
    text = env.get("TAURI_SIGNING_PRIVATE_KEY", "")
    if not text.strip():
        raise SignatureError("The secret TAURI_SIGNING_PRIVATE_KEY is not available here.")
    return read_private(text, env.get("TAURI_SIGNING_PRIVATE_KEY_PASSWORD", ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("fingerprint")
    show.add_argument("--pubkey-file")
    check = commands.add_parser("verify")
    check.add_argument("--pubkey-file")
    check.add_argument("--version")
    check.add_argument("files", nargs="+")
    write = commands.add_parser("sign")
    write.add_argument("--version", required=True)
    write.add_argument("files", nargs="+")
    make = commands.add_parser("throwaway")
    make.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command in ("fingerprint", "verify"):
            text = Path(args.pubkey_file).read_text(encoding="utf-8") if args.pubkey_file else os.environ.get("MODELANVIL_UPDATER_PUBKEY", "")
            key = read_public(text)
            if args.command == "fingerprint":
                print(f"Key ID: {key.name}\nSHA-256: {key.fingerprint}")
            for name in getattr(args, "files", []):
                print(f"{name}: {verify_file(Path(name), key, args.version)}")
        elif args.command == "sign":
            key = private_from(dict(os.environ))
            for name in args.files:
                print(sign_file(Path(name), key, args.version))
        else:
            folder = Path(args.out)
            folder.mkdir(parents=True, exist_ok=True)
            private, public = throwaway()
            (folder / "throwaway.key").write_text(private, encoding="utf-8")
            (folder / "throwaway.key.pub").write_text(public.encoded(), encoding="utf-8")
            print(f"Key ID: {public.name}")
    except (SignatureError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
