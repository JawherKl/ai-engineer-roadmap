from fastapi.testclient import TestClient
from pathlib import Path
from app.api import create_app
from app.agent import EnterpriseAgent
from app.providers import ExtractiveAnswerer
from app.retrieval import LocalKeywordRetriever

HERE = Path(__file__).resolve().parents[1]

def test_api_chat_and_approval_flow():
    agent = EnterpriseAgent(LocalKeywordRetriever(HERE / "knowledge_base"), ExtractiveAnswerer())
    client = TestClient(create_app(agent))
    headers = {"X-Tenant-ID":"tenant-a", "X-User-ID":"agent-a", "X-Roles":"customer,support"}
    response = client.post("/v1/chat", headers=headers, json={"message":"How long are audit events retained?"})
    assert response.status_code == 200 and response.json()["citations"]
    ticket = client.post("/v1/chat", headers=headers, json={"message":"Open a support ticket: export failed"}).json()
    action_id = ticket["pending_action"]["id"]
    approved = client.post(f"/v1/actions/{action_id}/approve", headers=headers)
    assert approved.status_code == 200 and approved.json()["result"]["ticket_id"].startswith("SUP-")

def test_api_prevents_cross_principal_approval():
    agent = EnterpriseAgent(LocalKeywordRetriever(HERE / "knowledge_base"), ExtractiveAnswerer())
    client = TestClient(create_app(agent))
    h1 = {"X-Tenant-ID":"tenant-a", "X-User-ID":"user-a", "X-Roles":"support"}
    h2 = {"X-Tenant-ID":"tenant-b", "X-User-ID":"user-a", "X-Roles":"support"}
    pending = client.post("/v1/chat", headers=h1, json={"message":"Open a support ticket: need assistance"}).json()
    response = client.post(f"/v1/actions/{pending['pending_action']['id']}/approve", headers=h2)
    assert response.status_code == 403
