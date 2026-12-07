"""Sign every Mach-O file in the staged backend for notarization.

    python desktop/scripts/sign_macos.py --identity "Developer ID Application: Name (TEAMID)"

Tauri signs the app's own executable and the bundle, but not binaries that
ship as resources, and notarization rejects an app with any unsigned code.
The bundled Python runtime and its packages carry hundreds of Mach-O files
(.so, .dylib and the interpreter), so this signs each one with the hardened
runtime and a secure timestamp before `tauri build`. The interpreters get
python.entitlements.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DESKTOP = Path(__file__).resolve().parent.parent
BACKEND = DESKTOP / "build" / "backend"
ENTITLEMENTS = DESKTOP / "src-tauri" / "python.entitlements"
# Thin 32/64-bit and fat (universal) Mach-O headers, in either byte order.
MACHO_MAGIC = {
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
}


def is_macho(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as handle:
        header = handle.read(8)
    if header[:4] not in MACHO_MAGIC:
        return False
    if header[:4] == b"\xca\xfe\xba\xbe":
        # Java class files share the fat magic; their next field (version) is
        # large, while a fat header's architecture count is small.
        return int.from_bytes(header[4:8], "big") < 20
    return True


def is_interpreter(path: Path) -> bool:
    return path.parent.name == "bin" and path.name.startswith("python")


def find_code(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if is_macho(path))


def codesign_command(path: Path, identity: str) -> list[str]:
    command = [
        "codesign",
        "--force",
        "--timestamp",
        "--options",
        "runtime",
        "--sign",
        identity,
    ]
    if is_interpreter(path):
        command += ["--entitlements", str(ENTITLEMENTS)]
    return command + [str(path)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--identity", required=True)
    parser.add_argument("--root", default=str(BACKEND))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args(argv)
    files = find_code(Path(args.root))
    if not files:
        print(f"No Mach-O files under {args.root}", file=sys.stderr)
        return 1

    def sign(path: Path) -> tuple[Path, subprocess.CompletedProcess]:
        return path, subprocess.run(
            codesign_command(path, args.identity), capture_output=True, text=True
        )

    failures = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for path, result in pool.map(sign, files):
            if result.returncode:
                failures += 1
                print(f"failed: {path}\n{result.stderr}", file=sys.stderr)
    print(f"Signed {len(files) - failures} of {len(files)} Mach-O files in {args.root}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
