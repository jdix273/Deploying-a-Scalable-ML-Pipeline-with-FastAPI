from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)


def main():
    """Train, save, and evaluate the Census income model."""
    project_path = Path(__file__).resolve().parent
    data_path = project_path / "data" / "census.csv"

    data = pd.read_csv(data_path, skipinitialspace=True)
    data.columns = data.columns.str.strip()

    for column in data.select_dtypes(include="object").columns:
        data[column] = data[column].str.strip()

    print(f"Loaded {len(data):,} rows and {len(data.columns)} columns.")
    print("Income label counts:")
    print(data["salary"].value_counts())

    train, test = train_test_split(
        data,
        test_size=0.20,
        random_state=42,
        stratify=data["salary"],
    )

    cat_features = [
        "workclass",
        "education",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "native-country",
    ]

    X_train, y_train, encoder, lb = process_data(
        train,
        categorical_features=cat_features,
        label="salary",
        training=True,
    )

    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=cat_features,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )

    model = train_model(X_train, y_train)

    model_dir = project_path / "model"
    model_path = model_dir / "model.pkl"

    save_model(model, model_path)
    save_model(encoder, model_dir / "encoder.pkl")
    save_model(lb, model_dir / "lb.pkl")
    print(f"Saved model and encoders to {model_dir}")

    model = load_model(model_path)
    preds = inference(model, X_test)

    precision, recall, f1 = compute_model_metrics(y_test, preds)
    print(
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | F1: {f1:.4f}"
    )

    slice_path = project_path / "slice_output.txt"

    with slice_path.open("w", encoding="utf-8") as output:
        for column in cat_features:
            for slice_value in sorted(test[column].dropna().unique()):
                count = int((test[column] == slice_value).sum())

                precision, recall, f1 = performance_on_categorical_slice(
                    data=test,
                    column_name=column,
                    slice_value=slice_value,
                    categorical_features=cat_features,
                    label="salary",
                    encoder=encoder,
                    lb=lb,
                    model=model,
                )

                output.write(
                    f"{column}: {slice_value}, Count: {count:,}\n"
                    f"Precision: {precision:.4f} | "
                    f"Recall: {recall:.4f} | F1: {f1:.4f}\n\n"
                )

    print(f"Saved slice metrics to {slice_path}")


if __name__ == "__main__":
    main()
