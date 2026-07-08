import os
import io
import pytest
import uuid
from unittest.mock import patch, MagicMock
from httpx import AsyncClient
from src.ingestion.inference import infer_schema, infer_column_type
from src.auth.models import UserRole

@pytest.fixture
def dummy_csv_content() -> bytes:
    """Fixture to generate a small mock CSV file content."""
    return (
        "id,name,age,is_active,created_at\n"
        "1,Alice,25,True,2023-01-01 10:00:00\n"
        "2,Bob,30,False,2023-01-02 11:00:00\n"
        "3,Charlie,,True,2023-01-03 12:00:00\n"
    ).encode("utf-8")

def test_schema_inference_logic(tmp_path, dummy_csv_content):
    """Test schema inference engine on a temporary CSV file."""
    # Write mock CSV to temporary file
    csv_file = tmp_path / "test.csv"
    csv_file.write_bytes(dummy_csv_content)
    
    schema = infer_schema(str(csv_file))
    
    assert schema["num_rows"] == 3
    assert schema["num_cols"] == 5
    assert "id" in schema["columns"]
    assert "name" in schema["columns"]
    assert "age" in schema["columns"]
    assert "is_active" in schema["columns"]
    assert "created_at" in schema["columns"]

    # Verify column roles
    assert schema["columns"]["id"]["role"] == "numerical"
    assert schema["columns"]["name"]["role"] == "categorical"
    assert schema["columns"]["age"]["role"] == "numerical"
    assert schema["columns"]["age"]["null_count"] == 1
    assert schema["columns"]["is_active"]["role"] == "boolean"
    assert schema["columns"]["created_at"]["role"] == "datetime"

@pytest.mark.asyncio
@patch("src.ingestion.router.process_dataset_task.delay")
async def test_dataset_upload_success(mock_delay, client: AsyncClient, dummy_csv_content):
    """Test successful dataset upload endpoint execution."""
    # 1. Register and Login a test Analyst user
    email = "analyst_ingest@example.com"
    password = "securepassword123"
    
    await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "role": "analyst"}
    )
    
    login_resp = await client.post(
        "/api/v1/auth/login",
        data={"username": email, "password": password}
    )
    token = login_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 2. Upload file
    files = {"file": ("data.csv", io.BytesIO(dummy_csv_content), "text/csv")}
    upload_resp = await client.post(
        "/api/v1/datasets/upload",
        files=files,
        headers=headers
    )
    
    assert upload_resp.status_code == 202
    res = upload_resp.json()
    assert res["status"] == "processing"
    assert "session_id" in res
    assert "dataset_id" in res
    assert res["file_name"] == "data.csv"
    
    # Verify Celery delay was triggered
    mock_delay.assert_called_once()

    # 3. Retrieve Ingestion status
    session_id = res["session_id"]
    status_resp = await client.get(
        f"/api/v1/datasets/status/{session_id}",
        headers=headers
    )
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "processing"
    assert status_resp.json()["file_name"] == "data.csv"

@pytest.mark.asyncio
async def test_dataset_upload_invalid_format(client: AsyncClient):
    """Test that uploading unsupported formats returns 400 Bad Request."""
    email = "analyst_invalid@example.com"
    password = "securepassword123"
    await client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "analyst"})
    login_resp = await client.post("/api/v1/auth/login", data={"username": email, "password": password})
    token = login_resp.json()["access_token"]

    files = {"file": ("data.txt", io.BytesIO(b"raw text content"), "text/plain")}
    resp = await client.post(
        "/api/v1/datasets/upload",
        files=files,
        headers={"Authorization": f"Bearer {token}"}
    )
    assert resp.status_code == 400
    assert "Unsupported file format" in resp.json()["detail"]

@pytest.mark.asyncio
async def test_dataset_upload_size_limit(client: AsyncClient):
    """Test that files exceeding size limits return 413 Payload Too Large."""
    email = "analyst_large@example.com"
    password = "securepassword123"
    await client.post("/api/v1/auth/register", json={"email": email, "password": password, "role": "analyst"})
    login_resp = await client.post("/api/v1/auth/login", data={"username": email, "password": password})
    token = login_resp.json()["access_token"]

    # Generate a large content payload (greater than 100MB would be too slow in tests, so we patch MAX_FILE_SIZE to 10 bytes)
    with patch("src.ingestion.router.MAX_FILE_SIZE", 10):
        files = {"file": ("large_data.csv", io.BytesIO(b"a" * 20), "text/csv")}
        resp = await client.post(
            "/api/v1/datasets/upload",
            files=files,
            headers={"Authorization": f"Bearer {token}"}
        )
        assert resp.status_code == 413
        assert "exceeds maximum upload size limit" in resp.json()["detail"]
