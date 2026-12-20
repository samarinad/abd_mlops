import numpy as np

import model_utils


def test_pipeline_has_expected_structure(prepared, fitted_pipeline):
    X_train = prepared[0]
    preprocessor = fitted_pipeline.named_steps["preprocessor"]

    assert list(fitted_pipeline.named_steps) == ["preprocessor", "model"]
    assert [name for name, _, _ in preprocessor.transformers] == ["num", "cat"]

    numeric_columns = preprocessor.transformers[0][2]
    categorical_columns = preprocessor.transformers[1][2]
    assert len(numeric_columns) == 7
    assert categorical_columns == ["neighbourhood_cleansed", "property_type", "room_type"]
    assert set(numeric_columns) | set(categorical_columns) == set(X_train.columns)


def test_pipeline_returns_one_prediction_per_row(prepared, fitted_pipeline):
    X_test = prepared[2]

    predictions = fitted_pipeline.predict(X_test)

    assert predictions.shape == (len(X_test),)
    assert np.isfinite(predictions).all()


def test_pipeline_handles_missing_values_and_unknown_category(prepared, fitted_pipeline):
    X_test = prepared[2]
    sample = X_test.head(3).copy()
    sample.iloc[0, sample.columns.get_loc("bathrooms")] = np.nan
    sample.iloc[1, sample.columns.get_loc("neighbourhood_cleansed")] = "Район-которого-не-было-в-обучении"

    predictions = fitted_pipeline.predict(sample)

    assert predictions.shape == (3,)
    assert np.isfinite(predictions).all()


def test_preprocessor_output_has_no_missing_values(prepared, fitted_pipeline):
    X_train, X_val, X_test = prepared[:3]
    preprocessor = fitted_pipeline.named_steps["preprocessor"]

    transformed = preprocessor.transform(X_test)

    onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    expected_columns = 7 + sum(len(categories) for categories in onehot.categories_)
    assert transformed.shape == (len(X_test), expected_columns)
    assert not np.isnan(transformed).any()


def test_preprocessing_is_learned_only_on_train(prepared, fitted_pipeline):
    X_train = prepared[0]
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    numeric_columns = preprocessor.transformers[0][2]

    expected_medians = X_train[numeric_columns].median().to_numpy()
    np.testing.assert_allclose(imputer.statistics_, expected_medians)


def test_build_pipeline_passes_model_params(prepared):
    X_train = prepared[0]

    pipeline = model_utils.build_pipeline(X_train, n_estimators=7, max_depth=3, min_samples_leaf=2)
    model = pipeline.named_steps["model"]

    assert model.n_estimators == 7
    assert model.max_depth == 3
    assert model.min_samples_leaf == 2


def test_evaluate_returns_mae_and_r2(prepared, fitted_pipeline):
    X_test, y_test = prepared[2], prepared[5]

    metrics = model_utils.evaluate(fitted_pipeline, X_test, y_test)

    assert set(metrics) == {"mae", "r2"}
    assert metrics["mae"] >= 0
