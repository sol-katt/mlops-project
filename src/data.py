import os

import boto3
import pandas as pd
from dotenv import load_dotenv


def read_data():
    load_dotenv()

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["AWS_DEFAULT_REGION"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"]
    )

    response = s3.get_object(
        Bucket=os.environ["S3_BUCKET"],
        Key=os.environ["S3_KEY"]
    )

    try:
        return pd.read_csv(response["Body"])
    finally:
        response["Body"].close()
