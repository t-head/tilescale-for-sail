"""Offline tests for PPU SDK 2.2/2.3 header and builtin compatibility."""

from __future__ import annotations

from collections import namedtuple
from contextlib import nullcontext
import importlib
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import tilescale
from tilescale.ppu._sdk_compat import API_BUILTIN_HEADER, INCLUDE_DIR, api_builtin_source

_ROOT_HEADER_MACROS = (
    ("TS_PPU_DRIVER_TYPES_HEADER", "hggc_driver_types.h", "driver_types.h"),
    ("TS_PPU_HOST_DEFINES_HEADER", "hggc_host_defines.h", "host_defines.h"),
    ("TS_PPU_VECTOR_TYPES_HEADER", "hggc_vector_types.h", "vector_types.h"),
    ("TS_PPU_VECTOR_FUNCTIONS_HEADER", "hggc_vector_functions.h", "vector_functions.h"),
)

_BUILTIN_MACROS = (
    ("TS_PPU_BF162FLOAT", "__hg_bfloat162float", "__bfloat162float", 1),
    ("TS_PPU_BF1622FLOAT2", "__hg_bfloat1622float2", "__bfloat1622float2", 1),
    ("TS_PPU_BF162BF162", "__hg_bfloat162bfloat162", "__bfloat162bfloat162", 1),
    ("TS_PPU_BF16_AS_SHORT", "__hg_bfloat16_as_short", "__bfloat16_as_short", 1),
    ("TS_PPU_BF16_AS_USHORT", "__hg_bfloat16_as_ushort", "__bfloat16_as_ushort", 1),
    ("TS_PPU_SHORT_AS_BF16", "__hg_short_as_bfloat16", "__short_as_bfloat16", 1),
    ("TS_PPU_USHORT_AS_BF16", "__hg_ushort_as_bfloat16", "__ushort_as_bfloat16", 1),
    ("TS_PPU_DOUBLE2BF16", "__hg_double2bfloat16", "__double2bfloat16", 1),
    ("TS_PPU_FLOAT2BF16", "__hg_float2bfloat16", "__float2bfloat16", 1),
    ("TS_PPU_FLOAT2BF16_RN", "__hg_float2bfloat16_rn", "__float2bfloat16_rn", 1),
    ("TS_PPU_FLOAT2BF16_RD", "__hg_float2bfloat16_rd", "__float2bfloat16_rd", 1),
    ("TS_PPU_FLOAT2BF16_RU", "__hg_float2bfloat16_ru", "__float2bfloat16_ru", 1),
    ("TS_PPU_FLOAT2BF16_RZ", "__hg_float2bfloat16_rz", "__float2bfloat16_rz", 1),
    ("TS_PPU_FLOAT2BF162_RN", "__hg_float2bfloat162_rn", "__float2bfloat162_rn", 1),
    ("TS_PPU_FLOAT22BF162_RN", "__hg_float22bfloat162_rn", "__float22bfloat162_rn", 1),
    ("TS_PPU_FLOATS2BF162_RN", "__hg_floats2bfloat162_rn", "__floats2bfloat162_rn", 2),
    ("TS_PPU_LL2BF16_RN", "__hg_ll2bfloat16_rn", "__ll2bfloat16_rn", 1),
    ("TS_PPU_ULL2BF16_RN", "__hg_ull2bfloat16_rn", "__ull2bfloat16_rn", 1),
    ("TS_PPU_HALVES2BF162", "__hg_halves2bfloat162", "__halves2bfloat162", 2),
    ("TS_PPU_LOW2BF16", "__hg_low2bfloat16", "__low2bfloat16", 1),
    ("TS_PPU_HIGH2BF16", "__hg_high2bfloat16", "__high2bfloat16", 1),
    ("TS_PPU_LOW2BF162", "__hg_low2bfloat162", "__low2bfloat162", 1),
    ("TS_PPU_HIGH2BF162", "__hg_high2bfloat162", "__high2bfloat162", 1),
    ("TS_PPU_LOWS2BF162", "__hg_lows2bfloat162", "__lows2bfloat162", 2),
    ("TS_PPU_HIGHS2BF162", "__hg_highs2bfloat162", "__highs2bfloat162", 2),
    ("TS_PPU_MAKE_BF162", "__hg_make_bfloat162", "make_bfloat162", 2),
    ("TS_PPU_MBARRIER_INIT", "__hggc_mbarrier_init", "__mbarrier_init", 2),
    ("TS_PPU_MBARRIER_INVAL", "__hggc_mbarrier_inval", "__mbarrier_inval", 1),
    ("TS_PPU_MBARRIER_ARRIVE", "__hggc_mbarrier_arrive", "__mbarrier_arrive", 1),
    ("TS_PPU_MBARRIER_ARRIVE_AND_DROP", "__hggc_mbarrier_arrive_and_drop", "__mbarrier_arrive_and_drop", 1),
    ("TS_PPU_MBARRIER_TEST_WAIT", "__hggc_mbarrier_test_wait", "__mbarrier_test_wait", 2),
    ("TS_PPU_MBARRIER_TEST_WAIT_PARITY", "__hggc_mbarrier_test_wait_parity", "__mbarrier_test_wait_parity", 2),
    ("TS_PPU_MBARRIER_TRY_WAIT", "__hggc_mbarrier_try_wait", "__mbarrier_try_wait", 2),
    ("TS_PPU_MBARRIER_TRY_WAIT_PARITY", "__hggc_mbarrier_try_wait_parity", "__mbarrier_try_wait_parity", 2),
    ("TS_PPU_MBARRIER_MAXIMUM_COUNT", "__hggc_mbarrier_maximum_count", "__mbarrier_maximum_count", 1),
    ("TS_PPU_MBARRIER_TOKEN_PENDING_COUNT", "__hggc_mbarrier_token_pending_count", "__mbarrier_token_pending_count", 1),
    ("TS_PPU_PIPELINE_ARRIVE_ON", "__hggc_pipeline_arrive_on", "__pipeline_arrive_on", 1),
    ("TS_PPU_PIPELINE_COMMIT", "__hggc_pipeline_commit", "__pipeline_commit", 0),
    ("TS_PPU_PIPELINE_MEMCPY_ASYNC", "__hggc_pipeline_memcpy_async", "__pipeline_memcpy_async", 3),
    ("TS_PPU_PIPELINE_WAIT_PRIOR", "__hggc_pipeline_wait_prior", "__pipeline_wait_prior", 1),
)

_LEGACY_ROOT_HEADERS_RE = re.compile(
    r"\b(?:"
    r"channel_descriptor\.h|driver_functions\.h|driver_types\.h|host_defines\.h|"
    r"sanitizer(?:_(?:barrier|callbacks|driver_cbid|memory|patching|result|runtime_cbid|stream))?\.h|"
    r"surface_types\.h|texture_types\.h|vector_functions\.hpp?|vector_types\.h|hggc_texture_types\.h"
    r")\b"
)

_LEGACY_CCCL_CG_RE = re.compile(
    r"#\s*include\s*[<\"](?:cub/|thrust/|cooperative_groups(?:\.h|/))"
    r"|(?<!sail::)\b(?:cub|thrust|cooperative_groups)::"
    r"|\busing\s+namespace\s+(?:cub|thrust|cooperative_groups)\b"
)

_LEGACY_BF16_BUILTINS_RE = re.compile(
    r"\b(?:"
    r"__(?:bfloat1622float2|bfloat162bfloat162|bfloat162char_rz|bfloat162float|"
    r"bfloat162(?:int|ll|short|uint|ull|ushort)_(?:rd|rn|ru|rz)|bfloat162uchar_rz|"
    r"bfloat16_as_(?:short|ushort)|double2bfloat16|float22bfloat162_rn|"
    r"float2bfloat16(?:2_rn|_rd|_rn|_ru|_rz)?|floats2bfloat162_rn|halves2bfloat162|"
    r"high2bfloat162?|highs2bfloat162|(?:int|ll|short|uint|ull|ushort)2bfloat16_(?:rd|rn|ru|rz)|"
    r"internal_bfloat162float|internal_float2bfloat16|low2bfloat162?|lows2bfloat162|"
    r"(?:short|ushort)_as_bfloat16)|make_bfloat162"
    r")\b"
)

_LEGACY_MISC_SDK_RE = re.compile(
    r"\b(?:"
    r"CACHE_PREFER_(?:EQUAL|NONE|SHARED)|FUNC_SHMEM_LIMIT_(?:DEFAULT|OPT"
    r"IN)|"
    r"OCC_LIMIT_(?:BARRIERS|BLOCKS|REGISTERS|SHARED_MEMORY|WARPS)|"
    r"PARTITIONED_GC_(?:NOT_SUPPORTED|OFF|ON|ON_STRICT|SUPPORTED)|"
    r"SHAREDMEM_CARVEOUT_(?:DEFAULT|HALF|MAX_SHARED)|"
    r"__mbarrier_(?:arrive|arrive_and_drop|init|inval|maximum_count|"
    r"test_wait|test_wait_parity|token_pending_count|try_wait|try_wait_parity)|"
    r"__pipeline_(?:arrive_on|commit|memcpy_async|wait_prior)|"
    r"SANITIZER_(?!HGGC_)[A-Z0-9_]+|Sanitizer(?!Hggc)(?:Result|PatchResult|Callback\w*|_\w+)|"
    r"sanitizer(?!Hggc)(?:Get|Alloc|Free|Memcpy|Memset|Enable|Subscribe|Unsubscribe|AddPatches|Patch|Set|Unpatch|Stream)\w*|"
    r"mtgp32_init_by_str|textureReference|"
    r"(?:__)?THRUST_[A-Z0-9_]+|CUB_[A-Z0-9_]+|CubDebug(?:Exit)?|_CubLog"
    r")\b"
)

_SCANNED_SUFFIXES = {".h", ".hpp", ".cuh", ".cpp", ".cu", ".hg", ".py"}


class TestPpuSdkCompat(unittest.TestCase):
    @staticmethod
    def _find_cxx_compiler() -> str | None:
        for candidate in ("g++", "clang++", "c++"):
            path = shutil.which(candidate)
            if path is not None:
                return path
        return None

    def _run_cxx(self, cxx: str, args: list[str], source: str) -> str:
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH", "OBJCPLUS_INCLUDE_PATH")
        }
        proc = subprocess.run(
            [cxx, "-nostdinc", "-nostdinc++", *args, "-"],
            input=source,
            text=True,
            capture_output=True,
            check=False,
            env=env,
        )
        if proc.returncode != 0:
            self.fail(f"{cxx} {' '.join(args)} failed (rc={proc.returncode}):\n{proc.stderr}")
        return proc.stdout

    def test_api_builtin_selector_and_wrapper_compilation(self):
        pkg_root = Path(tilescale.__file__).resolve().parent
        header = pkg_root / "ppu" / "include" / "api_builtin.h"
        self.assertTrue(header.is_file(), f"Missing packaged header: {header}")
        self.assertEqual(header, API_BUILTIN_HEADER)

        cxx = self._find_cxx_compiler()
        if cxx is None:
            self.skipTest("No C++ compiler available for preprocessor checks")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_inc = tmp_path / "empty_inc"
            empty_inc.mkdir()
            sail_inc = tmp_path / "sail_inc"
            (sail_inc / "sail").mkdir(parents=True)
            (sail_inc / "sail" / "cooperative_groups.h").write_text("// stub\n", encoding="utf-8")

            selector_cases = (
                ("hgcc-2.2-beats-has-include", ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=2"], sail_inc, 1),
                ("hgcc-2.3-no-sail-header", ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=3"], empty_inc, 0),
                ("hgcc-3.0-future-major", ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=3", "-D__HGGCCC_VER_MINOR__=0"], empty_inc, 0),
                (
                    "ppu-nvcc-2.3",
                    ["-D__NVCC__=1", "-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=3"],
                    empty_inc,
                    0,
                ),
                (
                    "ppu-nvcc-2.2",
                    ["-D__NVCC__=1", "-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=2"],
                    sail_inc,
                    1,
                ),
                ("nvidia-nvcc-ignores-sail", ["-D__NVCC__=1"], sail_inc, 1),
                ("host-fallback-without-sail", [], empty_inc, 1),
                ("host-fallback-with-sail", [], sail_inc, 0),
                (
                    "explicit-override-modern",
                    ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=2", "-DTS_PPU_USE_LEGACY_SDK_API=0"],
                    empty_inc,
                    0,
                ),
                (
                    "explicit-override-legacy",
                    ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=3", "-DTS_PPU_USE_LEGACY_SDK_API=1"],
                    sail_inc,
                    1,
                ),
            )
            selector_probe = "#include <api_builtin.h>\nSELECTOR_VALUE=TS_PPU_USE_LEGACY_SDK_API\n"
            for name, defines, extra_inc, expected in selector_cases:
                with self.subTest(selector=name):
                    out = self._run_cxx(cxx, ["-x", "c++", "-E", "-P", f"-I{INCLUDE_DIR}", f"-I{extra_inc}", *defines], selector_probe)
                    match = re.search(r"SELECTOR_VALUE\s*=\s*(\d+)", out)
                    self.assertIsNotNone(match, f"Missing SELECTOR_VALUE in output:\n{out}")
                    assert match is not None
                    self.assertEqual(int(match.group(1)), expected)

            # Compile every root-header macro and all 40 builtin dispatch wrappers under both SDK modes,
            # while verifying raw legacy builtin names are never defined as macros and double inline embedding
            # compiles cleanly under -Werror (catching #pragma once in main file).
            for mode, defines, use_modern in (
                ("sdk-2.3", ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=3"], True),
                ("sdk-2.2", ["-D__HGGCCC__=1", "-D__HGGCCC_VER_MAJOR__=2", "-D__HGGCCC_VER_MINOR__=2"], False),
            ):
                with self.subTest(compile_mode=mode):
                    stub_inc = tmp_path / f"stubs_{mode}"
                    stub_inc.mkdir()
                    include_lines = []
                    assert_lines = []
                    for idx, (hdr_macro, modern_hdr, legacy_hdr) in enumerate(_ROOT_HEADER_MACROS):
                        expected_hdr = modern_hdr if use_modern else legacy_hdr
                        sentinel = f"TS_STUB_HDR_{idx}"
                        (stub_inc / expected_hdr).write_text(f"#define {sentinel} 1\n", encoding="utf-8")
                        include_lines.append(f"#include {hdr_macro}")
                        assert_lines.append(f'static_assert({sentinel} == 1, "{hdr_macro}");')

                    decl_lines = []
                    call_lines = []
                    no_redef_lines = []
                    for macro, modern_fn, legacy_fn, arity in _BUILTIN_MACROS:
                        target_fn = modern_fn if use_modern else legacy_fn
                        params = ", ".join(f"int a{i}" for i in range(arity))
                        args = ", ".join(str(i) for i in range(arity))
                        decl_lines.append(f"int {target_fn}({params});")
                        call_lines.append(f"  acc += {macro}({args});")
                        no_redef_lines.append(f'#ifdef {legacy_fn}\n#error "raw legacy macro redefined: {legacy_fn}"\n#endif')

                    tu_source = "\n".join(
                        [
                            api_builtin_source(),
                            api_builtin_source(),
                            "#include <api_builtin.h>",
                            *no_redef_lines,
                            *include_lines,
                            *assert_lines,
                            *decl_lines,
                            "int exercise_wrappers() {",
                            "  int acc = 0;",
                            *call_lines,
                            "  return acc;",
                            "}",
                        ]
                    )
                    self._run_cxx(
                        cxx,
                        ["-x", "c++", "-std=c++17", "-fsyntax-only", "-Werror", f"-I{INCLUDE_DIR}", f"-I{stub_inc}", *defines],
                        tu_source,
                    )

    def test_no_unguarded_legacy_sdk_symbols(self):
        pkg_root = Path(tilescale.__file__).resolve().parent
        targets = [p for p in sorted(pkg_root.rglob("*")) if p.is_file() and p.suffix in _SCANNED_SUFFIXES]

        repo_root = Path(__file__).resolve().parents[4]
        packet_hg = repo_root / "examples" / "ppu" / "fusion" / "distributed" / "packet.hg"
        if packet_hg.is_file():
            targets.append(packet_hg)

        violations = []
        for path in targets:
            if path.resolve() == API_BUILTIN_HEADER.resolve():
                continue
            text = path.read_text(encoding="utf-8")
            for label, pattern in (
                ("root-header", _LEGACY_ROOT_HEADERS_RE),
                ("cccl-cg", _LEGACY_CCCL_CG_RE),
                ("bf16-builtin", _LEGACY_BF16_BUILTINS_RE),
                ("sdk-misc", _LEGACY_MISC_SDK_RE),
            ):
                for match in pattern.finditer(text):
                    line_no = text.count("\n", 0, match.start()) + 1
                    violations.append(f"{path}:{line_no} [{label}] {match.group(0)}")
        self.assertEqual(violations, [], "\n".join(violations))

    @staticmethod
    def _load_leaf_module(rel_path: str, package: str):
        pkg_root = Path(tilescale.__file__).resolve().parent
        module_path = pkg_root / rel_path
        spec = importlib.util.spec_from_file_location(f"{package}.{module_path.stem}", module_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = package
        spec.loader.exec_module(mod)
        return mod

    @staticmethod
    def _optional_deps_context():
        stubs = {}
        if importlib.util.find_spec("torch") is None:
            torch_stub = Mock()
            torch_stub.Tensor = object
            stubs["torch"] = torch_stub
            stubs["torch.distributed"] = torch_stub.distributed
        return patch.dict(sys.modules, stubs) if stubs else nullcontext()

    def test_inline_jit_sources_preprocess_across_sdks(self):
        # Load leaf modules directly so this test stays offline without triton or tilelang.
        pkg_stubs = {
            "tilescale.ppu.ep16": SimpleNamespace(__path__=[]),
            "tilescale.ppu.ep16.qwen45": SimpleNamespace(__path__=[]),
            "tilescale.ppu.ep64": SimpleNamespace(__path__=[]),
        }
        with patch.dict(sys.modules, {k: v for k, v in pkg_stubs.items() if k not in sys.modules}):
            device_mod = self._load_leaf_module("ppu/ep16/qwen45/device.py", "tilescale.ppu.ep16.qwen45")
            w4a4_mod = self._load_leaf_module("ppu/ep64/w4a4_intrinsics.py", "tilescale.ppu.ep64")

        cxx = self._find_cxx_compiler()
        if cxx is None:
            self.skipTest("No C++ compiler available for preprocessor checks")

        with tempfile.TemporaryDirectory() as tmp:
            stub_inc = Path(tmp)
            (stub_inc / "hggc_bf16.h").write_text("// stub\n", encoding="utf-8")

            for name, source in (("PACK_INPUT", device_mod.PACK_INPUT), ("MXFP4_SOURCE", w4a4_mod.MXFP4_SOURCE)):
                with self.subTest(source=name, sdk="2.3"):
                    expanded_23 = self._run_cxx(
                        cxx,
                        [
                            "-x",
                            "c++",
                            "-E",
                            "-P",
                            f"-I{stub_inc}",
                            "-D__HGGCCC__=1",
                            "-D__HGGCCC_VER_MAJOR__=2",
                            "-D__HGGCCC_VER_MINOR__=3",
                        ],
                        source,
                    )
                    self.assertIn("__hg_float2bfloat162_rn(", expanded_23)
                    self.assertIn("__hg_float2bfloat16(", expanded_23)
                    self.assertIn("__hg_bfloat162float(", expanded_23)
                    self.assertNotIn("TS_PPU_", expanded_23)
                    self.assertIsNone(_LEGACY_BF16_BUILTINS_RE.search(expanded_23))

                with self.subTest(source=name, sdk="2.2"):
                    expanded_22 = self._run_cxx(
                        cxx,
                        [
                            "-x",
                            "c++",
                            "-E",
                            "-P",
                            f"-I{stub_inc}",
                            "-D__HGGCCC__=1",
                            "-D__HGGCCC_VER_MAJOR__=2",
                            "-D__HGGCCC_VER_MINOR__=2",
                        ],
                        source,
                    )
                    self.assertIn("__float2bfloat162_rn(", expanded_22)
                    self.assertIn("__float2bfloat16(", expanded_22)
                    self.assertIn("__bfloat162float(", expanded_22)
                    self.assertNotIn("TS_PPU_", expanded_22)
                    self.assertNotIn("__hg_", expanded_22)

    def test_compile_helpers_include_and_fingerprint_compat_header(self):
        # MegaMoE routed._library fingerprints api_builtin.h and omits /sail include dirs.
        routed_captured = {}

        def fake_routed_fp(compiler, flags, files, *sources):
            routed_captured["flags"] = list(flags)
            routed_captured["files"] = [Path(f).resolve() for f in files]
            return "feedface" * 8

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            fake_so = cache_dir / "megamoe" / ("feedface" * 3)[:20] / "routed.so"
            fake_so.parent.mkdir(parents=True)
            fake_so.write_bytes(b"")

            jit_stub = SimpleNamespace(fingerprint=fake_routed_fp)
            pkg_stubs = {
                "tilescale.ppu.megamoe": SimpleNamespace(__path__=[]),
                "tilescale.ppu.megamoe.contract": SimpleNamespace(validate_inputs=Mock()),
                "tilescale.ppu.megamoe.config": SimpleNamespace(MegaMoEConfig=object, Schedule=object, select_schedule=Mock()),
                "tilescale.ppu.jit": jit_stub,
            }
            with (
                self._optional_deps_context(),
                patch.dict(sys.modules, {**{k: v for k, v in pkg_stubs.items() if k not in sys.modules}, "tilescale.ppu.jit": jit_stub}),
                patch.dict("os.environ", {"TILELANG_CACHE_DIR": str(cache_dir)}),
            ):
                routed_mod = self._load_leaf_module("ppu/megamoe/routed.py", "tilescale.ppu.megamoe")
                config_cls = namedtuple(
                    "Config", ("hidden", "intermediate", "local_experts", "ep_size", "top_k", "activation_clamp", "capacity")
                )
                schedule_cls = namedtuple("Schedule", ("backend", "uses_process_group", "tile_rows", "blocks"))
                config = config_cls(128, 64, 1, 1, 1, 1.0, 8)
                schedule = schedule_cls("tiny", False, 0, 1)
                with patch.object(routed_mod.ctypes, "CDLL", return_value=Mock()):
                    routed_mod._library(config, schedule)

        self.assertIn(API_BUILTIN_HEADER.resolve(), routed_captured["files"])
        self.assertFalse(any(arg.rstrip("/").endswith("/sail") for arg in routed_captured["flags"]))

        # Verify shape.h itself pulls in ../include/api_builtin.h via real preprocessing.
        cxx = self._find_cxx_compiler()
        if cxx is not None:
            pkg_root = Path(tilescale.__file__).resolve().parent
            megamoe_dir = pkg_root / "ppu" / "megamoe"
            with tempfile.TemporaryDirectory() as tmp:
                stub_inc = Path(tmp)
                (stub_inc / "hggc").mkdir()
                for stub in ("hggc/atomic", "hggc_runtime.h", "hggc_bf16.h", "stdint.h"):
                    (stub_inc / stub).write_text("// stub\n", encoding="utf-8")
                probe = (
                    '#include "shape.h"\n'
                    "#ifndef TS_PPU_API_BUILTIN_H\n"
                    '#error "shape.h did not include api_builtin.h"\n'
                    "#endif\n"
                    "SHAPE_BF16=TS_PPU_FLOAT2BF16(x)\n"
                )
                out = self._run_cxx(
                    cxx,
                    [
                        "-x",
                        "c++",
                        "-E",
                        "-P",
                        f"-I{megamoe_dir}",
                        f"-I{stub_inc}",
                        "-D__HGGCCC__=1",
                        "-D__HGGCCC_VER_MAJOR__=2",
                        "-D__HGGCCC_VER_MINOR__=3",
                    ],
                    probe,
                )
                self.assertIn("SHAPE_BF16=__hg_float2bfloat16(x)", out)

        # Native runtime build_library passes -I<INCLUDE_DIR> without /sail and fingerprints api_builtin.h.
        captured = {}

        def fake_fingerprint(compiler, flags, files, *sources):
            captured["flags"] = list(flags)
            captured["files"] = [Path(f).resolve() for f in files]
            return "deadbeef" * 8

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            fake_so = cache_dir / "tilescale" / ("deadbeef" * 8) / "stream.so"
            fake_so.parent.mkdir(parents=True)
            fake_so.write_bytes(b"")

            with (
                self._optional_deps_context(),
                patch.dict("os.environ", {"TILELANG_CACHE_DIR": str(cache_dir)}),
            ):
                _runtime = importlib.import_module("tilescale.ppu.kernels.native._runtime")

                with (
                    patch.object(_runtime, "fingerprint", side_effect=fake_fingerprint),
                    patch.object(_runtime.ct, "CDLL", return_value=Mock()),
                ):
                    _runtime.build_library("stream.hg")

        self.assertIn(f"-I{INCLUDE_DIR}", captured["flags"])
        self.assertIn(API_BUILTIN_HEADER.resolve(), captured["files"])
        self.assertFalse(any(arg.rstrip("/").endswith("/sail") for arg in captured["flags"]))

        # Prefill compile_module passes -I<INCLUDE_DIR> without /sail and fingerprints api_builtin.h.
        prefill_captured = {}

        def fake_prefill_fp(compiler, flags, files, *sources):
            prefill_captured["flags"] = list(flags)
            prefill_captured["files"] = [Path(f).resolve() for f in files]
            return "cafebabe" * 8

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_dir = tmp_path / "cache"
            fake_so = cache_dir / "megamoe" / ("cafebabe" * 3) / "prefill.so"
            fake_so.parent.mkdir(parents=True)
            fake_so.write_bytes(b"")

            jit_stub = SimpleNamespace(fingerprint=fake_prefill_fp)
            pkg_stubs = {
                "tilescale.ppu.megamoe": SimpleNamespace(__path__=[]),
                "tilescale.ppu.megamoe.prefill": SimpleNamespace(__path__=[], stages=SimpleNamespace()),
            }
            with (
                patch.dict(sys.modules, {**{k: v for k, v in pkg_stubs.items() if k not in sys.modules}, "tilescale.ppu.jit": jit_stub}),
                patch.dict("os.environ", {"TILELANG_CACHE_DIR": str(cache_dir)}),
            ):
                prefill_build = self._load_leaf_module("ppu/megamoe/prefill/build.py", "tilescale.ppu.megamoe.prefill")
                prefill_build.compile_module(Path("hgcc"), tmp_path / "dg_inc", "int x;\n", [])

        self.assertIn(f"-I{INCLUDE_DIR}", prefill_captured["flags"])
        self.assertIn(API_BUILTIN_HEADER.resolve(), prefill_captured["files"])
        self.assertFalse(any(arg.rstrip("/").endswith("/sail") for arg in prefill_captured["flags"]))


if __name__ == "__main__":
    unittest.main()
