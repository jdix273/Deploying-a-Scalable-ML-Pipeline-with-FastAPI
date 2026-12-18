import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from ml.data import apply_label, process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)


@pytest.fixture
def sample_data():
    """Provide a small, labeled dataset for independent tests."""
    return pd.DataFrame(
        {
            "age": [22, 25, 28, 31, 45, 48, 52, 55],
            "workclass": ["Private"] * 4 + ["Self-emp"] * 4,
            "salary": ["<=50K"] * 4 + [">50K"] * 4,
        }
    )


@pytest.fixture
def trained_bundle(sample_data):
    """Fit preprocessing and a model using the sample dataset."""
    X, y, encoder, lb = process_data(
        sample_data,
        categorical_features=["workclass"],
        label="salary",
        training=True,
    )
    model = train_model(X, y)
    return model, X, y, encoder, lb


def test_train_model_is_fitted(trained_bundle):
    """Training must return a fitted classifier."""
    model, _, _, _, _ = trained_bundle
    check_is_fitted(model)


def test_inference_returns_binary_predictions(trained_bundle):
    """Return one binary prediction for every input row."""
    model, X, _, _, _ = trained_bundle
    predictions = inference(model, X)

    assert predictions.shape == (len(X),)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_untrained_model_rejects_inference(trained_bundle):
    """An unfitted classifier must not produce predictions."""
    model, X, _, _, _ = trained_bundle
    untrained_model = type(model)()

    with pytest.raises(NotFittedError):
        inference(untrained_model, X)


def test_save_load_preserves_predictions(trained_bundle, tmp_path):
    """Saving and loading must preserve model predictions."""
    model, X, _, _, _ = trained_bundle
    path = tmp_path / "artifacts" / "model.pkl"

    save_model(model, path)
    restored_model = load_model(path)

    np.testing.assert_array_equal(
        inference(model, X),
        inference(restored_model, X),
    )


def test_preprocessing_handles_unknown_category(trained_bundle):
    """An unseen category must work with the fitted encoder."""
    _, X_train, _, encoder, lb = trained_bundle
    new_data = pd.DataFrame(
        {"age": [35], "workclass": ["Never-seen"]}
    )
    original_categories = [
        values.copy() for values in encoder.categories_
    ]

    X, y, returned_encoder, _ = process_data(
        new_data,
        categorical_features=["workclass"],
        training=False,
        encoder=encoder,
        lb=lb,
    )

    assert X.shape == (1, X_train.shape[1])
    assert y.size == 0
    assert returned_encoder is encoder
    assert np.isfinite(X).all()
    np.testing.assert_array_equal(X[0, 1:], 0)

    for before, after in zip(
        original_categories, encoder.categories_
    ):
        np.testing.assert_array_equal(before, after)


def test_compute_model_metrics_known_values():
    """Metrics must match a manually calculated example."""
    y = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 0, 1])

    precision, recall, f1 = compute_model_metrics(y, predictions)

    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)


def test_slice_metrics_match_selected_rows(
    sample_data, trained_bundle
):
    """Slice evaluation must use only rows in the selected group."""
    model, _, _, encoder, lb = trained_bundle
    selected = sample_data.loc[
        sample_data["workclass"] == "Private"
    ]
    X, y, _, _ = process_data(
        selected,
        categorical_features=["workclass"],
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )
    expected = compute_model_metrics(y, inference(model, X))

    actual = performance_on_categorical_slice(
        sample_data,
        "workclass",
        "Private",
        ["workclass"],
        "salary",
        encoder,
        lb,
        model,
    )

    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "prediction, expected",
    [(0, "<=50K"), (1, ">50K")],
)
def test_apply_label(prediction, expected):
    """Binary predictions must map to the correct income labels."""
    assert apply_label(np.array([prediction])) == expected
