# StatPro

**Citation:** Elazab, A. (2026). *StatPro: Statistical workflow for agricultural and biological data*.

StatPro is a Tkinter-based statistical workflow for agricultural and biological data. It includes data editing, assumption screening, transformations, one-way and factorial analyses, rank-based methods, ART, fixed-effect and mixed-model inference, CR2/HTZ cluster-robust inference, post-hoc comparisons, compact-letter displays, figures and Excel exports.

## Citation

If you use StatPro in academic work, please cite:

> Elazab, A. (2026). StatPro: A Tkinter-based statistical analysis toolkit for agricultural and biological experimental data. [Software]. https://github.com/elazabemah-commits/StatPro

## Installation

Use Python 3.12 and install the pinned runtime dependencies:

```bash
python -m pip install -r StatPro_requirements.txt
```

Tkinter is normally supplied by Python. On Debian/Ubuntu systems it may be installed with:

```bash
sudo apt-get install python3-tk
```

## Running the GUI

```bash
python StatPro.py
```

## Running certification tests

```bash
python -m compileall -q .
python -c "import StatPro_engine, StatPro_export, StatPro_selftest"
python StatPro_property_tests.py
python StatPro_selftest.py
python StatPro_validation.py report
python StatPro_run_all_tests.py --no-gui
```

The GUI smoke test can be run under a virtual display:

```bash
xvfb-run -a python StatPro_gui_smoke.py
```

For full local development certification, install the optional certification
tools and run the complete suite:

```bash
python StatPro_install_dev_tools.py
python StatPro_run_all_tests.py --no-gui
ruff check .
mypy --config-file mypy.ini StatPro_types.py StatPro_verify_manifest.py
```

## Architecture

- `StatPro.py` assembles the Tkinter interface from tab mixins.
- `StatPro_engine.py` is the compatibility facade.
- `StatPro_engine_common.py` contains shared numerical and identity utilities.
- `StatPro_engine_diagnostics.py` contains residual diagnostics and transformations.
- `StatPro_engine_rank.py` contains one-way parametric and rank post-hoc methods.
- `StatPro_engine_cld.py` contains compact-letter display logic.
- `StatPro_engine_linear.py` contains fixed-effect designs and Type III inference.
- `StatPro_engine_mixed.py` contains REML, Kenward-Roger and mixed fallbacks.
- `StatPro_engine_cr2.py` contains CR2/HTZ cluster-robust inference.
- `StatPro_engine_art.py` contains aligned rank transform methods.
- `StatPro_engine_oneway.py` contains automatic one-way routing and selection adjustment.
- `StatPro_engine_twosample.py` contains explicitly paired two-sample inference.
- `StatPro_export.py` writes reproducible workbooks and summary charts.
- `StatPro_selftest.py`, `StatPro_validation.py`, `StatPro_property_tests.py` and `StatPro_run_all_tests.py` provide the test layers.

## Reproducibility

`StatPro_manifest.json` records package versions, Python version, certification status and SHA-256 hashes. Verify file integrity with:

```bash
python StatPro_verify_manifest.py
```

## Scientific scope

External fixture comparisons are spot checks of selected published examples, not a universal certification of all possible designs. Games–Howell, Dunn Bonferroni, and Conover–Iman now have printed external tables in `StatPro_validation.py`. Missing or non-estimable inference remains missing rather than being interpreted as non-significance.

## Release signature verification

The release includes a dedicated self-signed StatPro release key and detached
OpenPGP signatures for the manifest and ZIP checksum:

```bash
python StatPro_verify_release.py
```

The public key is distributed as `StatPro_release_key.asc`. Treat it as a
release-integrity key; establish out-of-band trust before relying on it for
third-party authentication.

Current release key fingerprint (key rotated 2026-12-08):

```
90C952644E5C889DAC3987FA892CB7E88CFCEB8F
```

Verify any distributed copy of `StatPro_release_key.asc` against this fingerprint
before running `StatPro_verify_release.py`.

## License

See [LICENSE](LICENSE). Copyright (c) 2026. All rights reserved unless otherwise granted.
