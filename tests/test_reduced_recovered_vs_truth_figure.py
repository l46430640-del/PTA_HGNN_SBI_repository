import numpy as np

from pta_sbi_hgnn.reduced_recovered_vs_truth_figure import _build_benchmark_model


def test_build_benchmark_model_predicts_expected_shape():
    result = {
        "model": {
            "x_mean": [0.0, 0.0],
            "x_scale": [1.0, 1.0],
            "y_mean": [0.0],
            "y_scale": [1.0],
            "weights": [[2.0], [3.0], [1.0]],
        }
    }
    model = _build_benchmark_model(result)
    features = np.asarray([[1.0, 2.0], [0.5, -1.0]], dtype=float)
    prediction = model.predict(features)
    assert prediction.shape == (2, 1)
    np.testing.assert_allclose(prediction[:, 0], np.asarray([9.0, -1.0]))
