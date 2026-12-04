# pycurvelets-fdct

FDCT backend for [pycurvelets-core](../pycurvelets-core/README.md). It wraps CurveLab's 2D wrapping transform through `curvelops` and registers itself as `fdct` in the `pycurvelets.backends` entry-point group.

This is the transform MATLAB CurveAlign uses. The core tests that compare against those references pin `backend="fdct"`.

Building it needs FFTW 2.1.5 and CurveLab on the machine. `FFTW` and `FDCT` must point at those installs. From a tme-quant checkout, `bash bin/install.sh` builds them, writes `uv.toml` so `uv` forwards `FFTW` and `FDCT` to the `curvelops` build, and installs this project when CurveLab is present under `../utils/`. Without CurveLab, that script installs core and UDCT only. See [../doc/INSTALL.md](../doc/INSTALL.md).

After `bin/install.sh` has written `uv.toml` (or with `extra-build-variables` configured in `uv.toml`):

```bash
uv pip install -e ./pycurvelets-core -e ./pycurvelets-fdct
```

In a plain `pip` environment with `FFTW` and `FDCT` exported:

```bash
python -m pip install -e ./pycurvelets-core -e ./pycurvelets-fdct
```

`fdct` is the default when more than one backend is installed. Pick it explicitly with `backend="fdct"` or `TMEQ_CURVELET_BACKEND=fdct`.
