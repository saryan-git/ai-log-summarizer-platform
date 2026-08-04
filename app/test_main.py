import pytest
from fastapi.testclient import TestClient
import main
from main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["service"] == "ai-log-summarizer"

def test_summarize_empty_log_returns_400():
    response = client.post("/summarize", json={"log": ""})
    assert response.status_code == 400

def test_summarize_whitespace_log_returns_400():
    response = client.post("/summarize", json={"log": "   "})
    assert response.status_code == 400

def test_summarize_no_token_returns_500():
    # TEMPORARILY OVERRIDE THE APP VARIABLE
    original_token = main.HF_API_TOKEN
    main.HF_API_TOKEN = None
    
    response = client.post("/summarize", json={"log": "Some log content here"})
    assert response.status_code == 500
    
    # RESTORE IT AFTER THE TEST
    main.HF_API_TOKEN = original_token
