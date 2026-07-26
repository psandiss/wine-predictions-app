import pytest 
from httpx import ASGITransport, AsyncClient
from wine_project.app import app

@pytest.mark.asyncio
async def test_train_endpoint():
  async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
    response = await client.get("/train")
    assert response.status_code == 200
    json_response = response.json()
    assert "accuracy" in json_response
    assert isinstance(json_response["accuracy"], float)