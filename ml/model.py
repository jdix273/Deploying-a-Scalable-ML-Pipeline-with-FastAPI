from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from ml.data import process_data


def train_model(X_train, y_train):
    """Train and return a reproducible random forest classifier."""
    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """Calculate precision, recall, and F1 for the >50K class."""
    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)
    fbeta = fbeta_score(y, preds, beta=1, zero_division=0)

    return precision, recall, fbeta


def inference(model, X):
    """Return predictions from a trained model."""
    return model.predict(X)


def save_model(model, path):
    """Save a compressed model or encoder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


def load_model(path):
    """Load a trusted model or encoder."""
    return joblib.load(path)


def performance_on_categorical_slice(
    data,
    column_name,
    slice_value,
    categorical_features,
    label,
    encoder,
    lb,
    model,
):
    """Calculate precision, recall, and F1 for one feature value."""
    data_slice = data.loc[data[column_name] == slice_value]

    if data_slice.empty:
        raise ValueError(
            f"No rows found for {column_name}={slice_value!r}."
        )

    X_slice, y_slice, _, _ = process_data(
        data_slice,
        categorical_features=categorical_features,
        label=label,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    preds = inference(model, X_slice)

    return compute_model_metrics(y_slice, preds)
