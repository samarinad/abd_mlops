import pickle

import numpy as np

import model_utils


def test_saved_pipeline_gives_same_predictions(prepared, fitted_pipeline, tmp_path):
    X_test = prepared[2]
    model_path = tmp_path / "nested_folder" / "model.pkl"

    model_utils.save_model(fitted_pipeline, str(model_path))
    with open(model_path, "rb") as f:
        restored = pickle.load(f)

    assert model_path.is_file()
    np.testing.assert_array_equal(restored.predict(X_test), fitted_pipeline.predict(X_test))
