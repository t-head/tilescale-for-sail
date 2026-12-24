import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from tools import ppu_wheels


class WheelOwnershipTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def wheel(self, name, version, files):
        path = self.root / f"{name}-{version}.whl"
        with ZipFile(path, "w") as archive:
            archive.writestr(f"{name}-{version}.dist-info/METADATA", f"Name: {name}\nVersion: {version}\n")
            for filename in files:
                archive.writestr(filename, "")
        return path

    def compiler(self, *extra, version=ppu_wheels.COMPILER_VERSION):
        return self.wheel("tilelang", version, ["tilelang/ppu/language/__init__.py", "tilelang/lib/libtilelang.so", *extra])

    def test_split_wheels_are_installed_together(self):
        compiler = self.compiler()
        tilescale = self.wheel("tilescale-for-sail", "0.1.0", ["tilescale/__init__.py"])
        with (
            patch.object(ppu_wheels.metadata, "distribution", side_effect=ppu_wheels.metadata.PackageNotFoundError),
            patch.object(ppu_wheels.subprocess, "run") as run,
        ):
            ppu_wheels.install(compiler, tilescale)
        run.assert_called_once_with(
            [ppu_wheels.sys.executable, "-m", "pip", "install", str(compiler.resolve()), str(tilescale.resolve())],
            check=True,
        )

    def test_compiler_rejects_combined_wheel_layouts(self):
        for bundled in ("tilescale/__init__.py", "tilelang.data/platlib/tilescale/__init__.py"):
            with self.subTest(bundled=bundled), self.assertRaisesRegex(ValueError, "includes tilescale"):
                ppu_wheels.check_compiler_wheel(self.compiler(bundled))

    def test_compiler_rejects_different_revision(self):
        with self.assertRaisesRegex(ValueError, "Expected a tilelang"):
            ppu_wheels.check_compiler_wheel(self.compiler(version="0.1.15+ppu.1.0.0"))

    def test_existing_combined_install_stops_before_pip(self):
        compiler = self.compiler()
        tilescale = self.wheel("tilescale-for-sail", "0.1.0", ["tilescale/__init__.py"])
        with (
            patch.object(ppu_wheels.metadata, "distribution", return_value=SimpleNamespace(files=["tilescale/__init__.py"])),
            patch.object(ppu_wheels.subprocess, "run") as run,
            self.assertRaisesRegex(ValueError, "Installed tilelang may own tilescale"),
        ):
            ppu_wheels.install(compiler, tilescale)
        run.assert_not_called()
