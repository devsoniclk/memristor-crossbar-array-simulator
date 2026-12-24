"""JSON-RPC 2.0 stdio FastMCP Server for Memristor Crossbar Array Simulator.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from typing import Any

import numpy as np

from memristor_crossbar.audit import audit_repository
from memristor_crossbar.devices import (
    LinearIonDriftModel,
    StanfordPKUModel,
    VTEAMModel,
)
from memristor_crossbar.mvm import AnalogMVMEngine
from memristor_crossbar.selectors import (
    NonLinearSelector,
    OhmicSelector,
    TransistorSelector,
)
from memristor_crossbar.sneak_path import SneakPathAnalyzer
from memristor_crossbar.solver import KirchhoffNodalSolver


class MemristorCrossbarMCPServer:
    """FastMCP Server providing memristor crossbar simulation tools for AI agents."""

    def simulate_memristor_dynamics(
        self,
        model_type: str = "vteam",
        voltages: list[float] | None = None,
        dt: float = 1e-4,
    ) -> dict[str, Any]:
        """Simulate single-device non-linear switching dynamics over a pulse sequence."""
        if voltages is None:
            t = np.linspace(0, 2 * np.pi, 50)
            v_arr = 1.2 * np.sin(t)
        else:
            v_arr = np.asarray(voltages, dtype=np.float64)
            if v_arr.size == 0:
                return {"error": "voltages must hold at least one value"}

        mtype = model_type.lower()
        if mtype == "vteam":
            device = VTEAMModel()
        elif mtype == "linear_drift":
            device = LinearIonDriftModel()
        elif mtype == "stanford_pku":
            device = StanfordPKUModel()
        else:
            return {"error": f"Unsupported model type: {model_type}"}

        currents, resistances, _states = device.simulate_pulse_train(v_arr, dt)

        return {
            "model": mtype,
            "steps": len(v_arr),
            "initial_resistance_ohm": float(resistances[0]),
            "final_resistance_ohm": float(resistances[-1]),
            "min_resistance_ohm": float(np.min(resistances)),
            "max_resistance_ohm": float(np.max(resistances)),
            "sample_currents": [float(c) for c in currents[:10]],
            "sample_resistances": [float(r) for r in resistances[:10]],
        }

    def solve_crossbar_mvm(
        self,
        weights: list[list[float]],
        inputs: list[float],
        r_wire: float = 1.0,
        selector_type: str = "ohmic",
        dac_bits: int | None = None,
        adc_bits: int | None = None,
    ) -> dict[str, Any]:
        """Execute analog Matrix-Vector Multiplication with wire parasitics and quantization."""
        w_mat = np.asarray(weights, dtype=np.float64)
        x_vec = np.asarray(inputs, dtype=np.float64)

        stype = selector_type.lower()
        if stype == "ohmic":
            sel = OhmicSelector()
        elif stype in {"1s1r", "nonlinear"}:
            sel = NonLinearSelector()
        elif stype in {"1t1r", "transistor"}:
            sel = TransistorSelector()
        else:
            return {"error": f"Unknown selector type: {selector_type}"}

        solver = KirchhoffNodalSolver(r_row=r_wire, r_col=r_wire, selector=sel)
        engine = AnalogMVMEngine(solver=solver, dac_bits=dac_bits, adc_bits=adc_bits)

        _y_est, metrics = engine.compute_mvm(w_mat, x_vec)

        return {
            "dimensions": list(w_mat.shape),
            "relative_error": float(metrics.relative_error),
            "mae": float(metrics.mae),
            "snr_db": float(metrics.snr_db),
            "pearson_r": float(metrics.pearson_r),
            "max_ir_drop_v": float(metrics.max_ir_drop_v),
            "ideal_output": [float(v) for v in metrics.ideal_output],
            "actual_output": [float(v) for v in metrics.actual_output],
        }

    def analyze_sneak_paths(
        self,
        array_size: int = 16,
        r_wire: float = 1.0,
        selector_type: str = "ohmic",
        bias_scheme: str = "half",
    ) -> dict[str, Any]:
        """Evaluate sneak-path current leakage and read margins across a crossbar array."""
        stype = selector_type.lower()
        if stype == "ohmic":
            sel = OhmicSelector()
        elif stype in {"1s1r", "nonlinear"}:
            sel = NonLinearSelector()
        elif stype in {"1t1r", "transistor"}:
            sel = TransistorSelector()
        else:
            return {"error": f"Unknown selector type: {selector_type}"}

        analyzer = SneakPathAnalyzer(r_row=r_wire, r_col=r_wire)
        result = analyzer.analyze_crosspoint(
            m=array_size,
            n=array_size,
            target_row=0,
            target_col=0,
            target_is_hrs=True,
            selector=sel,
            bias_scheme=bias_scheme,
        )

        return {
            "array_size": f"{array_size}x{array_size}",
            "bias_scheme": bias_scheme,
            "selector": selector_type,
            "target_current_ua": float(result.i_target * 1e6),
            "total_bitline_current_ua": float(result.i_total_bitline * 1e6),
            "sneak_current_ua": float(result.i_sneak * 1e6),
            "sneak_ratio": float(result.sneak_ratio),
            "read_margin_ua": float(result.read_margin * 1e6),
            "is_readable": result.is_readable,
        }

    def audit_codebase(self, target_path: str | None = None) -> dict[str, Any]:
        """Execute Section 10 autonomous QA gate security and secret audit."""
        root = (
            target_path
            if target_path
            else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        )
        report = audit_repository(root)
        return {
            "passed": report.passed,
            "scanned_files": report.scanned_files,
            "secret_findings": report.secret_findings,
            "syntax_errors": report.syntax_errors,
            "license_ok": report.license_ok,
            "details": report.details,
        }

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Dispatch JSON-RPC 2.0 request."""
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return _error_response(req_id, -32602, "Invalid params: expected a JSON object")

        tools = {
            "simulate_memristor_dynamics": self.simulate_memristor_dynamics,
            "solve_crossbar_mvm": self.solve_crossbar_mvm,
            "analyze_sneak_paths": self.analyze_sneak_paths,
            "audit_codebase": self.audit_codebase,
        }
        if method in tools:
            tool = tools[method]
            try:
                inspect.signature(tool).bind(**params)
            except TypeError as e:
                return _error_response(req_id, -32602, f"Invalid params: {e}")
            res = tool(**params)
        elif method == "tools/list":
            res = {
                "tools": [
                    {
                        "name": "simulate_memristor_dynamics",
                        "description": "Simulate single-device non-linear switching dynamics over a pulse sequence",
                    },
                    {
                        "name": "solve_crossbar_mvm",
                        "description": "Execute analog Matrix-Vector Multiplication with wire parasitics and quantization",
                    },
                    {
                        "name": "analyze_sneak_paths",
                        "description": "Evaluate sneak-path current leakage and read margins across a crossbar array",
                    },
                    {
                        "name": "audit_codebase",
                        "description": "Audit source tree for Section 10 security, secrets, and code integrity",
                    },
                ]
            }
        else:
            return _error_response(req_id, -32601, f"Method {method} not found")

        return {"jsonrpc": "2.0", "id": req_id, "result": res}


def _error_response(req_id: Any, code: int, message: str) -> dict[str, Any]:
    """Build a JSON-RPC 2.0 error response for the request with ``req_id``."""
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _reject_constant(name: str) -> Any:
    """Refuse NaN and Infinity, which Python's json accepts but JSON does not allow."""
    raise ValueError(f"{name} is not valid JSON")


def _handle_line(server: MemristorCrossbarMCPServer, line: str) -> dict[str, Any]:
    """Parse one JSON-RPC request line and return the response to send back."""
    try:
        req = json.loads(line, parse_constant=_reject_constant)
    except ValueError as e:
        return _error_response(None, -32700, f"Parse error: {e}")
    if not isinstance(req, dict):
        return _error_response(None, -32600, "Invalid Request: expected a JSON object")

    try:
        return server.handle_request(req)
    except Exception as e:  # noqa: BLE001
        return _error_response(req.get("id"), -32603, str(e))


_default_server = MemristorCrossbarMCPServer()


def simulate_memristor_dynamics(
    model_type: str = "vteam",
    voltages: list[float] | None = None,
    dt: float = 1e-4,
) -> dict[str, Any]:
    return _default_server.simulate_memristor_dynamics(
        model_type=model_type, voltages=voltages, dt=dt
    )


def solve_crossbar_mvm(
    weights: list[list[float]],
    inputs: list[float],
    r_wire: float = 1.0,
    selector_type: str = "ohmic",
    dac_bits: int | None = None,
    adc_bits: int | None = None,
) -> dict[str, Any]:
    return _default_server.solve_crossbar_mvm(
        weights=weights,
        inputs=inputs,
        r_wire=r_wire,
        selector_type=selector_type,
        dac_bits=dac_bits,
        adc_bits=adc_bits,
    )


def analyze_sneak_paths(
    array_size: int = 16,
    r_wire: float = 1.0,
    selector_type: str = "ohmic",
    bias_scheme: str = "half",
) -> dict[str, Any]:
    return _default_server.analyze_sneak_paths(
        array_size=array_size,
        r_wire=r_wire,
        selector_type=selector_type,
        bias_scheme=bias_scheme,
    )


def audit_codebase(target_path: str | None = None) -> dict[str, Any]:
    return _default_server.audit_codebase(target_path=target_path)


def run_stdio_server() -> None:
    """Stdio JSON-RPC loop handling tool execution."""
    server = MemristorCrossbarMCPServer()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        resp = _handle_line(server, line)
        try:
            payload = json.dumps(resp, allow_nan=False)
        except (TypeError, ValueError) as e:
            payload = json.dumps(
                _error_response(resp.get("id"), -32603, f"Result is not JSON serialisable: {e}")
            )
        sys.stdout.write(payload + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_server()
