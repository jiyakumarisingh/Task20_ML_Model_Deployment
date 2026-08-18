import requests


BASE_URL = "http://127.0.0.1:5000"


def test_health():
    response = requests.get(
        f"{BASE_URL}/health"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_prediction():
    payload = {
        "age": 30,
        "employment_type": "Private",
        "education": "Graduate",
        "annual_income": 50000,
        "experience_years": 5,
        "credit_score": 700,
        "existing_loans": 1
    }

    response = requests.post(
        f"{BASE_URL}/predict",
        json=payload
    )

    assert response.status_code == 200

    data = response.json()

    assert "prediction" in data
    assert "probability" in data
    assert "latency_ms" in data


def test_invalid_input():
    payload = {
        "age": 15,
        "employment_type": "Private",
        "education": "Graduate",
        "annual_income": 50000,
        "experience_years": 5,
        "credit_score": 700,
        "existing_loans": 1
    }

    response = requests.post(
        f"{BASE_URL}/predict",
        json=payload
    )

    assert response.status_code == 422

    data = response.json()

    assert data["error"] == "Input validation failed"