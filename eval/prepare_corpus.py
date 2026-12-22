import argparse
import json
import time
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://127.0.0.1:8001")
    parser.add_argument("--data-dir", required=True, type=Path)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    
    with httpx.Client(timeout=60) as client:
        batch_response = client.post(f"{args.api_url}/api/upload-batches")
        batch_response.raise_for_status()
        batch_id = batch_response.json()["batch_id"]
        fixtures = sorted(Path(__file__).with_name("fixtures").glob("*.docx"))
        if not fixtures:
            raise RuntimeError("No synthetic DOCX fixtures found")
        files = [("files", (path.name, path.read_bytes(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")) for path in fixtures]
        upload = client.post(f"{args.api_url}/api/upload-batches/{batch_id}/files", files=files)
        upload.raise_for_status()
        result = upload.json()
        if len(result.get("accepted", [])) != len(fixtures):
            raise RuntimeError(f"Synthetic fixture upload was incomplete: {json.dumps(result)}")
        print(f"Uploaded {len(fixtures)} synthetic resumes; waiting for indexing")
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            status_response = client.get(f"{args.api_url}/api/upload-batches/{batch_id}")
            status_response.raise_for_status()
            status = status_response.json()
            if status.get("indexed", 0) == len(fixtures):
                print("All synthetic resumes are indexed")
                return
            if status.get("failed", 0):
                raise RuntimeError(f"Synthetic resume indexing failed: {json.dumps(status)}")
            time.sleep(3)
        raise TimeoutError(f"Timed out waiting for indexing: {json.dumps(status)}")


if __name__ == "__main__":
    main()
