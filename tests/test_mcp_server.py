"""Tests for FastMCP JSON-RPC server and tools."""

import io
import json
import sys

from memristor_crossbar.server import MemristorCrossbarMCPServer, run_stdio_server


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


def _run_stdio(monkeypatch, *lines: str) -> list[dict]:
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(line + "\n" for line in lines)))
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    run_stdio_server()
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_stdio_error_responses_keep_the_request_id(monkeypatch) -> None:
    responses = _run_stdio(
        monkeypatch,
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "analyze_sneak_paths",
                "params": {"array_size": 4, "bias_scheme": "quarter"},
            }
        ),
        json.dumps(
            {"jsonrpc": "2.0", "id": "b", "method": "solve_crossbar_mvm", "params": {"bogus": 1}}
        ),
        json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/list"}),
    )
    assert [r["id"] for r in responses] == [7, "b", 9]
    assert responses[0]["error"]["code"] == -32603
    assert "quarter" in responses[0]["error"]["message"]
    assert responses[1]["error"]["code"] == -32602
    assert "tools" in responses[2]["result"]


def test_stdio_reports_parse_and_request_errors(monkeypatch) -> None:
    responses = _run_stdio(
        monkeypatch,
        "not json",
        "[1, 2]",
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": [1]}),
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": None}),
    )
    assert responses[0] == {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": -32700, "message": responses[0]["error"]["message"]},
    }
    assert responses[1]["id"] is None
    assert responses[1]["error"]["code"] == -32600
    assert responses[2]["id"] == 3
    assert responses[2]["error"]["code"] == -32602
    assert responses[3]["id"] == 4
    assert "tools" in responses[3]["result"]


def test_wrong_tool_arguments_are_invalid_params() -> None:
    server = MemristorCrossbarMCPServer()
    unknown = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "analyze_sneak_paths",
            "params": {"array_size": 4, "size": 8},
        }
    )
    missing = server.handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "solve_crossbar_mvm", "params": {"inputs": [1.0]}}
    )
    stray = server.handle_request(
        {"jsonrpc": "2.0", "id": 3, "method": "audit_codebase", "params": {"path": "."}}
    )

    for resp, word in ((unknown, "size"), (missing, "weights"), (stray, "path")):
        assert resp["error"]["code"] == -32602
        assert resp["error"]["message"].startswith("Invalid params: ")
        assert word in resp["error"]["message"]
    assert [r["id"] for r in (unknown, missing, stray)] == [1, 2, 3]


def test_stdio_keeps_nan_and_infinity_out_of_the_protocol(monkeypatch) -> None:
    raw = io.StringIO(
        '{"jsonrpc": "2.0", "id": 1, "method": "simulate_memristor_dynamics",'
        ' "params": {"voltages": [NaN]}}\n'
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "simulate_memristor_dynamics",
                # Finite but extreme drive overflows the linear drift state to NaN.
                "params": {
                    "model_type": "linear_drift",
                    "voltages": [1e308, 1e308, -1e308],
                    "dt": 1e300,
                },
            }
        )
        + "\n"
    )
    monkeypatch.setattr(sys, "stdin", raw)
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    run_stdio_server()

    def strict(name: str) -> None:
        raise AssertionError(f"response holds {name}")

    responses = [json.loads(line, parse_constant=strict) for line in out.getvalue().splitlines()]
    assert responses[0]["id"] is None
    assert responses[0]["error"]["code"] == -32700
    assert "NaN" in responses[0]["error"]["message"]
    assert responses[1]["id"] == 2
    assert responses[1]["error"]["code"] == -32603
    assert "not JSON serialisable" in responses[1]["error"]["message"]


def test_simulate_rejects_an_empty_pulse_train() -> None:
    server = MemristorCrossbarMCPServer()
    res = server.simulate_memristor_dynamics(model_type="vteam", voltages=[])
    assert res == {"error": "voltages must hold at least one value"}
