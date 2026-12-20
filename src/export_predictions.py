from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.data import read_data
from src.pipeline import build_pipeline, FEATURES, TARGET


def main():
    df = read_data()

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
        splitter.split(X, y, groups=data["listing_id"])
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    results = pd.DataFrame({
        "prediction": pipeline.predict(X_test),
        "actual": y_test.to_numpy(),
        "accommodates": X_test["accommodates"].to_numpy()
    })

    baseline = results[
        results["accommodates"] <= 2
    ]

    current = results[
        results["accommodates"] > 2
    ]

    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    baseline.to_csv(
        output_dir / "baseline.csv",
        index=False
    )

    current.to_csv(
        output_dir / "current.csv",
        index=False
    )

    print(f"Baseline: {len(baseline)} objects")
    print(f"Current: {len(current)} objects")
    print("CSV files saved to data/")


if __name__ == "__main__":
    main()
