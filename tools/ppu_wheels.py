"""Build the pinned SAIL compiler wheel and install it beside TileScale."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from email.parser import BytesParser
from importlib import metadata
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

COMPILER_URL = "https://github.com/t-head/tilelang-for-sail.git"
COMPILER_REV = "5d919aebc18fb9893a83dbf0d201e09ca19aca6a"
COMPILER_VERSION = f"0.1.15+ppu.1.0.0.git{COMPILER_REV[:8]}"


def package_files(paths: list[str], package: str) -> set[str]:
    files = set()
    for path in paths:
        parts = PurePosixPath(path).parts
        if len(parts) >= 3 and parts[0].endswith(".data") and parts[1] in {"purelib", "platlib"}:
            parts = parts[2:]
        if parts and parts[0] == package:
            files.add("/".join(parts))
    return files


def wheel_info(path: Path) -> tuple[str, str, list[str]]:
    with ZipFile(path) as wheel:
        paths = [entry.filename for entry in wheel.infolist() if not entry.is_dir()]
        (meta,) = [name for name in paths if name.endswith(".dist-info/METADATA") and name.count("/") == 1]
        msg = BytesParser().parsebytes(wheel.read(meta))
    return msg["Name"], msg["Version"], paths


def check_compiler_wheel(path: Path) -> None:
    name, version, paths = wheel_info(path)
    if (name, version) != ("tilelang", COMPILER_VERSION):
        raise ValueError(f"Expected a tilelang {COMPILER_VERSION} compiler wheel, found {name} {version}")
    if package_files(paths, "tilescale"):
        raise ValueError("The compiler wheel includes tilescale. Build a compiler-only wheel before installing.")
    compiler_files = package_files(paths, "tilelang")
    if "tilelang/ppu/language/__init__.py" not in compiler_files or not any(
        PurePosixPath(path).name == "libtilelang.so" for path in compiler_files
    ):
        raise ValueError("The wheel is missing the TileLang PPU dialect or the Linux compiler library.")


def check_installed_compiler() -> None:
    try:
        compiler = metadata.distribution("tilelang")
    except metadata.PackageNotFoundError:
        return
    files = compiler.files
    if files is None or package_files([str(path) for path in files], "tilescale"):
        raise ValueError("Installed tilelang may own tilescale files. Use a clean environment or uninstall tilelang first.")


def checkout_compiler(source: Path) -> None:
    source.mkdir(parents=True, exist_ok=False)
    subprocess.run(["git", "init"], cwd=source, check=True)
    subprocess.run(["git", "fetch", "--depth", "1", COMPILER_URL, COMPILER_REV], cwd=source, check=True)
    subprocess.run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=source, check=True)
    subprocess.run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"], cwd=source, check=True)


def build_compiler(wheel_dir: Path, source: Path | None) -> None:
    with TemporaryDirectory(prefix="tilescale-compiler-") as tmp:
        work = Path(tmp)
        if source is None:
            source = work / "tilelang-for-sail"
            checkout_compiler(source)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        if revision != COMPILER_REV:
            raise ValueError(f"Expected TileLang checkout {COMPILER_REV}, found {revision}")
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=source, check=True)
        env = {
            **os.environ,
            "NO_VERSION_LABEL": "OFF",
            "NO_TOOLCHAIN_VERSION": "OFF",
            "NO_GIT_VERSION": "OFF",
            "TILELANG_BUILD_WHEEL_WITH_DATE": "OFF",
            "USE_PPU": "ON",
        }
        artifacts = work / "dist"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--outdir",
                str(artifacts),
                "--config-setting=cmake.define.USE_PPU=ON",
                "--config-setting=wheel.exclude=tilescale/**",
                f"--config-setting=build-dir={work / 'build'}",
            ],
            cwd=source,
            env=env,
            check=True,
        )
        (compiler,) = artifacts.glob("*.whl")
        check_compiler_wheel(compiler)
        wheel_dir.mkdir(parents=True, exist_ok=True)
        print(shutil.copy2(compiler, wheel_dir / compiler.name), flush=True)


def install(compiler: Path, tilescale: Path) -> None:
    check_compiler_wheel(compiler)
    check_installed_compiler()
    name, _, paths = wheel_info(tilescale)
    if name != "tilescale-for-sail" or not package_files(paths, "tilescale") or package_files(paths, "tilelang"):
        raise ValueError("Expected a tilescale-for-sail wheel that owns tilescale and no tilelang files.")
    subprocess.run([sys.executable, "-m", "pip", "install", str(compiler.resolve()), str(tilescale.resolve())], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    checkout = subcommands.add_parser("checkout-compiler", help="Fetch the pinned TileLang PPU source and its submodules")
    checkout.add_argument("destination", type=Path)
    build = subcommands.add_parser("build-compiler", help="Build TileLang PPU without the bundled TileScale package")
    build.add_argument("--wheel-dir", type=Path, default=Path("wheelhouse"))
    build.add_argument("--source", type=Path, help="Use an existing clean, pinned TileLang checkout with submodules")
    install_cmd = subcommands.add_parser("install", help="Validate and install both wheels in this environment")
    install_cmd.add_argument("--compiler", type=Path, required=True)
    install_cmd.add_argument("--tilescale", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "checkout-compiler":
            checkout_compiler(args.destination)
        elif args.command == "build-compiler":
            build_compiler(args.wheel_dir, args.source)
        else:
            install(args.compiler, args.tilescale)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
