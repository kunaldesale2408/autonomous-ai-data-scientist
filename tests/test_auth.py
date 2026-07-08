import pytest
from httpx import AsyncClient
from src.auth.models import UserRole

@pytest.mark.asyncio
async def test_auth_flow(client: AsyncClient):
    """Test standard register, login, refresh, and current user flows."""
    email = "viewer@example.com"
    password = "securepassword123"

    # 1. Register a new user (Viewer role)
    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "role": "viewer"}
    )
    assert register_response.status_code == 201
    assert register_response.json()["email"] == email
    assert register_response.json()["role"] == "viewer"

    # Try registering user with the same email (should fail)
    duplicate_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password}
    )
    assert duplicate_response.status_code == 400

    # 2. Login (retrieve access & refresh tokens)
    login_response = await client.post(
        "/api/v1/auth/login",
        data={"username": email, "password": password}
    )
    assert login_response.status_code == 200
    tokens = login_response.json()
    assert "access_token" in tokens
    assert "refresh_token" in tokens
    
    access_token = tokens["access_token"]
    refresh_token = tokens["refresh_token"]

    # 3. Retrieve current user details (/me)
    me_response = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access_token}"}
    )
    assert me_response.status_code == 200
    assert me_response.json()["email"] == email

    # 4. Refresh token flow
    refresh_response = await client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh_token}
    )
    assert refresh_response.status_code == 200
    assert "access_token" in refresh_response.json()

@pytest.mark.asyncio
async def test_role_based_access_control(client: AsyncClient):
    """Verify RBAC permissions for Admin, Analyst, and Viewer roles."""
    admin_email = "admin@example.com"
    analyst_email = "analyst@example.com"
    viewer_email = "viewer2@example.com"
    password = "securepassword123"

    # Register three users with different roles
    await client.post("/api/v1/auth/register", json={"email": admin_email, "password": password, "role": "admin"})
    await client.post("/api/v1/auth/register", json={"email": analyst_email, "password": password, "role": "analyst"})
    await client.post("/api/v1/auth/register", json={"email": viewer_email, "password": password, "role": "viewer"})

    # Retrieve tokens for all three users
    async def get_token(email: str) -> str:
        resp = await client.post("/api/v1/auth/login", data={"username": email, "password": password})
        return resp.json()["access_token"]

    admin_token = await get_token(admin_email)
    analyst_token = await get_token(analyst_email)
    viewer_token = await get_token(viewer_email)

    # Assertions on Admin endpoint
    # - Admin should pass
    resp = await client.get("/api/v1/admin-only", headers={"Authorization": f"Bearer {admin_token}"})
    assert resp.status_code == 200
    # - Analyst should fail (403)
    resp = await client.get("/api/v1/admin-only", headers={"Authorization": f"Bearer {analyst_token}"})
    assert resp.status_code == 403
    # - Viewer should fail (403)
    resp = await client.get("/api/v1/admin-only", headers={"Authorization": f"Bearer {viewer_token}"})
    assert resp.status_code == 403

    # Assertions on Analyst endpoint
    # - Admin should pass
    resp = await client.get("/api/v1/analyst-only", headers={"Authorization": f"Bearer {admin_token}"})
    assert resp.status_code == 200
    # - Analyst should pass
    resp = await client.get("/api/v1/analyst-only", headers={"Authorization": f"Bearer {analyst_token}"})
    assert resp.status_code == 200
    # - Viewer should fail (403)
    resp = await client.get("/api/v1/analyst-only", headers={"Authorization": f"Bearer {viewer_token}"})
    assert resp.status_code == 403

    # Assertions on Viewer endpoint
    # - Admin should pass
    resp = await client.get("/api/v1/viewer-only", headers={"Authorization": f"Bearer {admin_token}"})
    assert resp.status_code == 200
    # - Analyst should pass
    resp = await client.get("/api/v1/viewer-only", headers={"Authorization": f"Bearer {analyst_token}"})
    assert resp.status_code == 200
    # - Viewer should pass
    resp = await client.get("/api/v1/viewer-only", headers={"Authorization": f"Bearer {viewer_token}"})
    assert resp.status_code == 200
