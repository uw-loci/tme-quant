# Validation Tests

Reference parity checks against historical MATLAB outputs live in
`pycurvelets-core/tests/`. CurveLab-backed pipeline checks are opt-in because
they require the optional `pycurvelets-fdct` backend (FFTW + CurveLab via
`bash bin/install.sh` with CurveLab extracted under `../utils/`).

Run the relative-angle reference check:

```bash
uv run pytest pycurvelets-core/tests/test_relative_angles.py -v
```

Run the CurveLab / FDCT curvelet parity checks (requires `pycurvelets-fdct`):

```bash
TMEQ_RUN_CURVELETS=1 uv run pytest -v \
    pycurvelets-core/tests/test_get_ct.py \
    pycurvelets-core/tests/test_new_curv.py \
    pycurvelets-core/tests/test_process_image.py
uv run pytest pycurvelets-fdct -v
```

For the git-only SHG–HE registration and tumor annotation MATLAB parity suites,
see [MATLAB_PARITY.md](MATLAB_PARITY.md).
