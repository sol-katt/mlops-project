from io import BytesIO
from unittest.mock import MagicMock

import pandas as pd

from src.data import read_data


def test_read_data_from_s3(monkeypatch, sample_data):
    csv_bytes = sample_data.to_csv(index=False).encode()

    mock_s3 = MagicMock()

    mock_s3.get_object.return_value = {
        "Body": BytesIO(csv_bytes)
    }

    monkeypatch.setattr(
        "src.data.boto3.client",
        lambda *args, **kwargs: mock_s3
    )

    monkeypatch.setattr(
        "src.data.load_dotenv",
        lambda *args, **kwargs: None
    )

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.com")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test.csv")

    result = read_data()

    pd.testing.assert_frame_equal(result, sample_data)

    mock_s3.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="test.csv"
    )
