import json
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

print("--- Testing GET /health ---")
response = client.get("/health")
print(f"Status: {response.status_code}")
print(json.dumps(response.json(), indent=2))

print("\n--- Testing POST /recommend (Warm User 120) ---")
response = client.post("/recommend", json={"user_id": 120})
print(f"Status: {response.status_code}")
print(json.dumps(response.json(), indent=2))

print("\n--- Testing GET /similar/0 (Restaurant 0) ---")
response = client.get("/similar/0")
print(f"Status: {response.status_code}")
print(json.dumps(response.json(), indent=2))
