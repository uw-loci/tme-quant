"""Disk-free process_image results and the file helper that persists them.

These tests stub the curvelet backend so they run without CurveLab.
"""

from io import StringIO

import numpy as np
import pandas as pd
import pytest
from pycurvelets.models import (
    AdvancedAnalysisOptions,
    BoundaryParameters,
    FiberAnalysisParameters,
    ImageInputParameters,
    OutputControlParameters,
)
from pycurvelets.process_image import (
    process_image,
    process_image_to_files,
    save_process_image_results,
)


def _fibers():
    return pd.DataFrame(
        {
            "center_row": [4.0, 8.0],
            "center_col": [5.0, 9.0],
            "angle": [15.0, 40.0],
        }
    )


def _install_curvelet_stubs(monkeypatch):
    import pycurvelets.process_image as process_image_module

    def fake_get_ct(img, curve_cp, feature_cp):
        density = pd.DataFrame({"distance_to_nearest_2_fibers": [1.0, 2.0]})
        alignment = pd.DataFrame({"alignment_mean": [0.2, 0.4]})
        return _fibers(), density, alignment, object()

    monkeypatch.setattr(process_image_module, "get_ct", fake_get_ct)
    monkeypatch.setattr(
        process_image_module,
        "generate_reconstruction",
        lambda **kwargs: np.zeros(kwargs["img"].shape, dtype=np.float32),
    )


def _run(tmp_path, **output_flags):
    image = np.zeros((16, 16), dtype=np.float64)
    output_params = OutputControlParameters(
        output_directory=str(tmp_path / "should-not-be-created"),
        make_feature_file=True,
        **output_flags,
    )
    return process_image(
        image_params=ImageInputParameters(img=image, img_name="sample"),
        fiber_params=FiberAnalysisParameters(fiber_mode=0, keep=0.05),
        output_params=output_params,
        advanced_options=AdvancedAnalysisOptions(),
    )


def test_process_image_returns_tables_and_writes_nothing(tmp_path, monkeypatch):
    _install_curvelet_stubs(monkeypatch)

    results = _run(tmp_path, make_map=True, make_overlay=True)

    assert results["image_name"] == "sample"
    assert results["fib_feat_df"] is results["tables"]["fiber_features"]
    assert list(results["tables"]) == [
        "histogram",
        "fiber_features",
        "heatmap_values",
    ]
    assert list(results["tables"]["histogram"].columns) == ["bin_center", "count"]
    assert list(results["tables"]["heatmap_values"].columns) == ["angle"]
    assert set(results["images"]) == {"reconstruction", "overlay", "heatmap"}
    assert not (tmp_path / "should-not-be-created").exists()
    assert list(tmp_path.iterdir()) == []


def test_process_image_to_files_requires_a_directory():
    image = np.zeros((4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="output_directory"):
        process_image_to_files(
            image_params=ImageInputParameters(img=image, img_name="sample"),
            fiber_params=FiberAnalysisParameters(),
            output_params=OutputControlParameters(),
        )


def test_save_process_image_results_matches_legacy_files(tmp_path):
    histogram = pd.DataFrame({"bin_center": [2.5, 7.5], "count": [3, 4]})
    heatmap_values = pd.DataFrame({"angle": [10.0, 20.0], "distance": [1.5, np.nan]})
    features = pd.DataFrame({"fiber_key": [0], "center_row": [1.25]})
    summary = pd.DataFrame({"name": ["roi"], "number_of_fibers": [1]})
    roi_one = pd.DataFrame({"angle_to_boundary_edge": [1.0]})
    roi_two = pd.DataFrame({"angle_to_boundary_edge": [2.0]})
    results = {
        "image_name": "sample_s2",
        "images": {
            "reconstruction": np.zeros((2, 3), dtype=np.float32),
            "overlay": np.zeros((2, 3, 3), dtype=np.uint8),
        },
        "tables": {
            "histogram": histogram,
            "heatmap_values": heatmap_values,
            "fiber_features": features,
            "boundary_summary": summary,
            "boundary_measurements": pd.concat([roi_one, roi_two], ignore_index=True),
        },
        "boundary_roi_details": {2: roi_two, 1: roi_one},
    }

    saved = save_process_image_results(results, tmp_path)

    assert saved["image_paths"]["reconstruction"].endswith(
        "sample_s2_reconstructed.tiff"
    )
    assert saved["image_paths"]["overlay"].endswith("sample_s2_overlay.tiff")
    hist_path = tmp_path / "sample_s2_hist.csv"
    values_path = tmp_path / "sample_s2_values.csv"
    workbook_path = tmp_path / "sample_s2_BoundaryMeasurements.xlsx"
    assert hist_path.is_file()
    assert values_path.is_file()
    assert (tmp_path / "sample_s2_FiberFeatures.xlsx").is_file()
    assert workbook_path.is_file()

    expected_hist = StringIO()
    np.savetxt(
        expected_hist,
        histogram.to_numpy(dtype=float),
        delimiter=",",
        fmt="%.6f",
    )
    assert hist_path.read_text() == expected_hist.getvalue()

    expected_values = StringIO()
    np.savetxt(expected_values, heatmap_values.to_numpy(dtype=float), delimiter=",")
    assert values_path.read_text() == expected_values.getvalue()

    features_loaded = pd.read_excel(
        tmp_path / "sample_s2_FiberFeatures.xlsx", sheet_name="Fiber Features"
    )
    assert features_loaded["center_row"].tolist() == [1.25]
    workbook = pd.ExcelFile(workbook_path)
    assert workbook.sheet_names == [
        "Boundary Summary",
        "ROI 1 Details",
        "ROI 2 Details",
    ]


def test_save_process_image_results_rejects_a_blank_directory():
    with pytest.raises(ValueError, match="output_directory"):
        save_process_image_results({"image_name": "sample"}, "   ")


def test_boundary_tables_stay_in_memory(tmp_path, monkeypatch):
    import pycurvelets.process_image as process_image_module

    _install_curvelet_stubs(monkeypatch)

    class _InlinePool:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def starmap(self, func, iterable):
            return [func(*args) for args in iterable]

    measurements = pd.DataFrame(
        {
            "angle_to_boundary_edge": [12.0],
            "angle_to_boundary_center": [13.0],
            "angle_to_center_line": [14.0],
            "fiber_center_row": [4.0],
            "fiber_center_col": [5.0],
            "fiber_angle_list": [15.0],
            "distance_list": [6.0],
            "boundary_point_col": [1.0],
            "boundary_point_row": [2.0],
        }
    )

    def fake_single_roi(
        roi_index, roi_coords, fiber_structure, distance_threshold, img_shape
    ):
        summary_row = {
            "ROI_id": roi_index + 1,
            "center_row": 3.0,
            "center_col": 4.0,
            "orientation": 20.0,
            "area": 9.0,
        }
        return roi_index, measurements, summary_row

    def fake_boundary(coordinates, img, obj, dist_thresh, min_dist):
        frame = pd.DataFrame(
            {
                "nearest_boundary_distance": [6.0, 7.0],
                "nearest_region_distance": [0.0, 0.0],
                "nearest_boundary_angle": [30.0, 40.0],
                "extension_point_distance": [1.0, 1.0],
                "extension_point_angle": [2.0, 2.0],
                "boundary_point_col": [1.0, 2.0],
                "boundary_point_row": [3.0, 4.0],
            }
        )
        return None, None, 0, frame

    monkeypatch.setattr(process_image_module, "Pool", _InlinePool)
    monkeypatch.setattr(process_image_module, "process_single_roi", fake_single_roi)
    monkeypatch.setattr(process_image_module, "get_tif_boundary", fake_boundary)

    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[2:6, 2:6] = 1
    results = process_image(
        image_params=ImageInputParameters(img=np.zeros((16, 16)), img_name="sample"),
        fiber_params=FiberAnalysisParameters(fiber_mode=0, keep=0.05),
        output_params=OutputControlParameters(
            make_feature_file=True,
            make_map=True,
            make_overlay=False,
            make_associations=False,
        ),
        boundary_params=BoundaryParameters(
            coordinates={"ROI_1": np.array([[2.0, 2.0], [2.0, 6.0], [6.0, 6.0]])},
            tif_boundary=3,
            boundary_img=mask,
        ),
        advanced_options=AdvancedAnalysisOptions(exclude_fibers_in_mask=False),
    )

    assert 1 in results["boundary_roi_details"]
    assert results["tables"]["boundary_summary"]["number_of_fibers"].tolist() == [1]
    assert list(results["tables"]["heatmap_values"].columns) == ["angle", "distance"]
    assert list(tmp_path.iterdir()) == []
