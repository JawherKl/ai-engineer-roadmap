from pathlib import Path
from app.agent import EnterpriseAgent
from app.providers import ExtractiveAnswerer
from app.retrieval import LocalKeywordRetriever
from app.tools import Principal

HERE = Path(__file__).resolve().parents[1]

def make_agent():
    return EnterpriseAgent(LocalKeywordRetriever(HERE / "knowledge_base"), ExtractiveAnswerer())

def test_rag_answer_has_sources():
    result = make_agent().chat("How long are audit events retained?", Principal("t", "u"))
    assert result["route"] == "rag_answer"
    assert result["citations"]
    assert "security_and_audit.md" in result["answer"]

def test_unknown_question_abstains():
    result = make_agent().chat("Who won the lunar robotics championship?", Principal("t", "u"))
    assert result["route"] == "rag_abstain"

def test_ticket_request_requires_human_approval():
    result = make_agent().chat("Please open a support ticket: export is failing", Principal("t", "u", ("support",)))
    assert result["requires_approval"] is True
    assert result["pending_action"]["id"]

def test_status_uses_read_only_tool():
    result = make_agent().chat("Is the service operational?", Principal("t", "u"))
    assert result["route"] == "read_only_tool"
