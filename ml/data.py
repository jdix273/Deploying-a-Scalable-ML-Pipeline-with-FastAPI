import numpy as np
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder


def process_data(
    X,
    categorical_features=None,
    label=None,
    training=True,
    encoder=None,
    lb=None,
):
    """Encode categorical features and optionally encode income labels.

    Fit the encoders on training data. Reuse those fitted encoders when
    processing test data or API inputs.

    Returns the processed features, labels, encoder, and label binarizer.
    """
    if categorical_features is None:
        categorical_features = []

    X = X.copy()

    if label is not None:
        y = X[label]
        X = X.drop(columns=[label])
    else:
        y = np.array([])

    X_categorical = X[categorical_features].values
    X_continuous = X.drop(columns=categorical_features).values

    if training:
        encoder = OneHotEncoder(
            sparse_output=False,
            handle_unknown="ignore",
        )
        X_categorical = encoder.fit_transform(X_categorical)

        lb = LabelBinarizer()
        if label is not None:
            y = lb.fit_transform(y).ravel()
    else:
        if encoder is None:
            raise ValueError("A fitted encoder is required for inference.")

        X_categorical = encoder.transform(X_categorical)

        if label is not None:
            if lb is None:
                raise ValueError(
                    "A fitted label binarizer is required for labeled data."
                )
            y = lb.transform(y).ravel()

    X = np.concatenate([X_continuous, X_categorical], axis=1)

    return X, y, encoder, lb


def apply_label(inference):
    """Convert a binary prediction into an income category."""
    if inference[0] == 1:
        return ">50K"
    if inference[0] == 0:
        return "<=50K"

    raise ValueError("The prediction must be either 0 or 1.")
