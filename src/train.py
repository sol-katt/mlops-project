import os
import pickle
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

from src.data import read_data
from src.pipeline import build_pipeline, FEATURES, TARGET


def main():
    print("Loading data from S3...")

    df = read_data()

    print(f"Dataset shape: {df.shape}")

    data = df[
        df[TARGET].notna() & (df[TARGET] > 0)
    ].copy()

    X = data[FEATURES]
    y = data[TARGET]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(
            X, y, groups=data["listing_id"]
        )
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print(f"Train shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")

    pipeline = build_pipeline()

    print("Training model...")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"RMSE: {root_mean_squared_error(y_test, predictions):.2f}")
    print(f"R2: {r2_score(y_test, predictions):.4f}")

    model_path = Path(
        os.getenv("MODEL_PATH", "artifacts/model.pkl")
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Model saved to {model_path}")
    print("Training completed successfully")


if __name__ == "__main__":
    main()
