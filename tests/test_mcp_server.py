"""Tests for FastMCP JSON-RPC server and tools."""

from memristor_crossbar.server import MemristorCrossbarMCPServer


def test_mcp_simulate_memristor() -> None:
    server = MemristorCrossbarMCPServer()
    res = server.simulate_memristor_dynamics(model_type="vteam", voltages=[0.5, 1.0, -0.8], dt=1e-3)
    assert res["model"] == "vteam"
    assert res["steps"] == 3
    assert "min_resistance_ohm" in res


def test_mcp_solve_crossbar_mvm() -> None:
    server = MemristorCrossbarMCPServer()
    weights = [[0.5, -0.2], [-0.1, 0.8]]
    inputs = [1.0, 0.5]
    res = server.solve_crossbar_mvm(weights, inputs, r_wire=0.5, selector_type="ohmic")
    assert res["dimensions"] == [2, 2]
    assert "snr_db" in res
    assert "relative_error" in res


def test_mcp_analyze_sneak_paths() -> None:
    server = MemristorCrossbarMCPServer()
    res = server.analyze_sneak_paths(array_size=4, r_wire=1.0, selector_type="ohmic")
    assert res["array_size"] == "4x4"
    assert "sneak_ratio" in res
    assert "read_margin_ua" in res


def test_mcp_audit_codebase() -> None:
    server = MemristorCrossbarMCPServer()
    res = server.audit_codebase()
    assert "passed" in res
    assert "scanned_files" in res
    assert res["scanned_files"] > 0


def test_mcp_jsonrpc_dispatch() -> None:
    server = MemristorCrossbarMCPServer()
    req = {
        "jsonrpc": "2.0",
        "id": "1",
        "method": "tools/list",
        "params": {},
    }
    resp = server.handle_request(req)
    assert resp["jsonrpc"] == "2.0"
    assert resp["id"] == "1"
    assert "tools" in resp["result"]
    assert len(resp["result"]["tools"]) >= 4
