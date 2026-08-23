import backend
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


@pytest.fixture
def client(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
    backend.Base.metadata.create_all(bind=engine)
    sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def get_test_db():
        database = sessions()
        try:
            yield database
        finally:
            database.close()

    backend.app.dependency_overrides[backend.get_db] = get_test_db
    with TestClient(backend.app) as test_client:
        yield test_client
    backend.app.dependency_overrides.clear()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_index_and_ask(client):
    response = client.post("/api/v1/documents/url", json={"url": "https://example.com"})
    assert response.status_code in {201, 400}

    document = client.post("/api/v1/documents/upload", files={"file": ("guide.txt", b"Annual leave is approved by the manager. Requests should be submitted two weeks ahead.", "text/plain")})
    assert document.status_code == 201
    answer = client.post("/api/v1/ask", json={"question": "Who approves annual leave?"})
    assert answer.status_code == 200
    assert answer.json()["citations"]
    assert "manager" in answer.json()["answer"]


def test_rejects_unsupported_file(client):
    response = client.post("/api/v1/documents/upload", files={"file": ("script.exe", b"bad", "application/octet-stream")})
    assert response.status_code == 415
