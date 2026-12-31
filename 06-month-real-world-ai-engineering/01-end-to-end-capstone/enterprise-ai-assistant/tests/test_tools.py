import pytest
from app.tools import Principal, PendingActionStore, ToolRegistry

def test_ticket_needs_approval_and_creates_only_after():
    principal = Principal("tenant-a", "user-a", ("customer", "support"))
    tools = ToolRegistry()
    pending = tools.prepare_write("create_support_ticket", principal, {"description": "CSV export broken"})
    assert pending["id"]
    with pytest.raises(PermissionError): tools.pending.consume(pending["id"], Principal("tenant-a", "user-b", ("support",)))
    ticket = tools.approve(pending["id"], principal)
    assert ticket["ticket_id"].startswith("SUP-")

def test_cross_tenant_approval_denied():
    principal = Principal("tenant-a", "user-a", ("support",))
    tools = ToolRegistry()
    pending = tools.prepare_write("create_support_ticket", principal, {"description": "Need help"})
    with pytest.raises(PermissionError): tools.approve(pending["id"], Principal("tenant-b", "user-a", ("support",)))

def test_write_tool_role_required():
    tools = ToolRegistry()
    with pytest.raises(PermissionError):
        tools.prepare_write("create_support_ticket", Principal("t", "u", ("customer",)), {"description":"help"})

def test_tool_allowlist_blocks_unknown():
    tools = ToolRegistry()
    with pytest.raises(PermissionError):
        tools.execute_read("run_shell", Principal("t", "u"), {})
