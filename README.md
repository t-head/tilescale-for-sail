# TileScale for SAIL PPU

TileScale provides distributed operators, communication primitives, and MegaMoE kernels for SAIL PPUs. This repository ships the `tilescale` Python package. The [TileLang PPU compiler](https://github.com/t-head/tilelang-for-sail) is built and installed separately.

## Install

Use Python 3.10 or newer with SAIL SDK and the matching SAIL builds of PyTorch 2.13 or newer and Triton. Start with a clean environment that has access to those vendor packages.

```sh
source /usr/local/PPU_SDK/envsetup.sh
python -m pip install build
python tools/ppu_wheels.py build-compiler --wheel-dir wheelhouse
python -m build --wheel --outdir wheelhouse
python tools/ppu_wheels.py install --compiler wheelhouse/tilelang-*.whl --tilescale wheelhouse/tilescale_for_sail-*.whl
```

The compiler build pins [TileLang commit `5d919ae`](https://github.com/t-head/tilelang-for-sail/tree/5d919aebc18fb9893a83dbf0d201e09ca19aca6a), which includes the peer-addressing and system-fence support. Use `build-compiler --source /path/to/tilelang` to build from a clean checkout of that commit with its submodules initialized.

Use the installer above to validate both wheels before pip writes any files. Older combined TileLang wheels own the `tilescale` files and can overwrite or uninstall them. The compiler-only build excludes that package, and the installer rejects a combined wheel or an existing TileLang install that owns those files. If the check fails on an older environment, use a fresh environment or uninstall the combined wheel before installing either split wheel.

## Test and run examples

```sh
python -m pip install 'pytest>=9,<10'
python -m pytest -q testing/python/ppu/tilescale testing/python/ppu/language
```

- [PPU setup and test guide](docs/get_started/TileScale.md)
- [Distributed fusion examples and TP8 benchmarks](examples/ppu/fusion/distributed/README.md)
- [MegaMoE, including the EP32 example](examples/ppu/fusion/megamoe/README.md)

The [CI workflow](.github/workflows/ci.yml) runs focused tests against the installed wheels. [TileLang PPU Regression](.github/workflows/tilelang-ppu-regression.yml) also runs the pinned upstream TileLang suite with this repository's TileScale tests and examples. It uses the original per-board skip lists and JUnit summary. The manual workflow accepts a JSON array of board types.

See [LICENSE](LICENSE) and [third-party notices](THIRDPARTYNOTICES.txt) for attribution.
