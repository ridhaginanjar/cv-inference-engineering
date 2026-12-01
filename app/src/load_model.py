import boto3
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

r2 = boto3.client(
  service_name="s3",
  endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
  aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
  aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
  region_name="auto"
)

bucket="mobile-net-v4"
prefix="mobile-net-v4"

BASE_DIR=Path(__file__).resolve().parent.parent.parent
MODEL_DIR= BASE_DIR / "model"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

paginator = r2.get_paginator("list_objects_v2")
for page in paginator.paginate(
  Bucket="mobile-net-v4",
  Prefix="mobile-net-v4",
):
  for obj in page.get("Contents", []):
    key = obj["Key"]

    if key.endswith("/"):
      continue
    
    print(key)
    
    model_path = MODEL_DIR / Path(key).name

    r2.download_file(
      Bucket="mobile-net-v4",
      Key=key,
      Filename=str(model_path)
    )

print("Succed!")