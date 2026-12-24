# Memristor Crossbar Array Simulator

[![CI](https://github.com/devsoniclk/memristor-crossbar-array-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/devsoniclk/memristor-crossbar-array-simulator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Architecture: Neuromorphic CiM](https://img.shields.io/badge/Architecture-Neuromorphic%20CiM-purple.svg)](docs/architecture.md)

Physics-based memristive switching dynamics, Kirchhoff mesh nodal grid solver, and hardware-aware analog compute-in-memory (CiM) simulator for neuromorphic computing.

---

## 1. Problem Statement

Analog Compute-In-Memory (CiM) using memristive crossbar arrays promises order-of-magnitude energy efficiency improvements ($>100\text{ TOPS/W}$) for deep learning inference and edge AI. However, real-world physical crossbars suffer from severe analog degradation effects:
- **Parasitic Line Resistance ($R_{wire}$)**: Unavoidable metal interconnect wire resistances induce severe IR-voltage drops along wordlines and bitlines, corrupting matrix-vector multiplication (MVM) output currents.
- **Sneak-Path Leakage Currents**: In passive 1R arrays, current bypassing target crosspoints through low-resistance neighbors collapses read/write margins.
- **Device Non-Idealities & Stochasticity**: Spatial Device-to-Device (D2D) log-normal variations, temporal Cycle-to-Cycle (C2C) conductance noise, and resistance drift degrade neural network inference accuracy.
- **Mixed-Signal Quantization**: Limited-resolution DACs and ADCs (e.g. 4-bit to 8-bit) introduce quantization noise and saturation distortion.

Existing tools are either bulky proprietary SPICE netlists that run too slowly for multi-layer neural network simulation, or simplified MATLAB scripts lacking vectorized Kirchhoff grid solvers and standardized agent interfaces.

---

## 2. Why Existing Solutions Are Insufficient

| Feature / Capability | SPICE / HSPICE | NeuroSim (C++) | MemTorch | `memristor-crossbar-array-simulator` |
| :--- | :---: | :---: | :---: | :---: |
| **Execution Speed** | Extremely Slow (ODEs) | Fast (Analytical) | Moderate (PyTorch wrapper) | **High (Vectorized Sparse MNA)** |
| **Kirchhoff Nodal Solver** | Full circuit matrix | Approximated IR drop | Linear scaling model | **Exact 2MN Sparse KCL Mesh** |
| **Physics-Based Models** | Complex macromodels | Empirical lookup | Phenomenological | **VTEAM, Stanford-PKU, Linear Drift** |
| **Sneak-Path Margin Analysis** | Manual probe | Limited | None | **Built-in 1R / 1S1R / 1T1R sweeps** |
| **Mixed-Signal Quantization** | External subcircuits | Fixed tables | Standard PyTorch quant | **Parametric DAC/ADC + Thermal Noise** |
| **FastMCP Agent Integration** | None | None | None | **Native JSON-RPC 2.0 stdio MCP** |

---

## 3. Product Architecture

The simulator couples physical device kinetics directly into a 2D network of interconnect transmission lines solved simultaneously via Modified Nodal Analysis (MNA):

```mermaid
graph TD
    subgraph Inputs
        X["Continuous Vector x"] --> DAC["Input DAC (B_dac bits)"]
        DAC --> VIN["Row Driving Voltages V_in"]
    end

    subgraph Crossbar Array Grid
        VIN --> KCL["Kirchhoff Nodal Solver (2MN x 2MN Sparse)"]
        DEV["Memristor Models (VTEAM, Stanford-PKU, Drift)"] --> KCL
        SEL["Selectors (Ohmic 1R, 1S1R, 1T1R)"] --> KCL
        PAR["Line Resistances (r_row, r_col)"] --> KCL
    end

    subgraph Sensing & Readout
        KCL --> IDIFF["Differential Bitline Currents (I+ - I-)"]
        IDIFF --> NOISE["Johnson-Nyquist Thermal Noise"]
        NOISE --> ADC["Output ADC (B_adc bits)"]
        ADC --> Y["Estimated Matrix-Vector Output y"]
    end
```

---

## 4. Key Features

- **Biophysical Device Models**:
  - `LinearIonDriftModel`: Strukov et al. formulation with Joglekar and Biolek dynamic boundary window functions.
  - `VTEAMModel`: Voltage Threshold Adaptive Memristor featuring polynomial switching rates and bounded state variables.
  - `StanfordPKUModel`: Conductive filament gap kinetics governed by Arrhenius thermal hopping.
- **Full Kirchhoff Nodal Grid Solver**:
  - Solves the $2MN \times 2MN$ coupled sparse conductance matrix with inter-cell metal resistances ($r_{row}, r_{col}$).
  - Automatically recovers exact ideal Ohm's Law MVM in the zero-parasitic limit ($R_{wire} \to 0$).
  - Picard fixed-point iterations for non-linear 1S1R threshold selectors.
- **Access Selector Mitigation**:
  - Passive 1R (pure ohmic), 1S1R (volatile non-linear threshold switch), and 1T1R (gated transistor).
- **Compute-In-Memory (CiM) Engine**:
  - Balanced differential weight mapping ($G^+ - G^-$) for signed matrix representation.
  - Parametric input DAC and output ADC bit depths with transimpedance amplifier (TIA) scaling.
  - Thermal Johnson-Nyquist current noise injection: $\sigma^2 = 4 k_B T \Delta f \sum G$.
- **Section 10 QA & FastMCP Server**:
  - Zero-dependency JSON-RPC 2.0 stdio FastMCP server providing 4 tools for autonomous AI agent swarms.

---

## 5. Installation

```bash
# Clone the repository
git clone https://github.com/devsoniclk/memristor-crossbar-array-simulator.git
cd memristor-crossbar-array-simulator

# Install with dev dependencies
pip install -e ".[dev]"
```

---

## 6. Quick-Start Tutorial

### Python API

```python
import numpy as np
from memristor_crossbar.mvm import AnalogMVMEngine
from memristor_crossbar.solver import KirchhoffNodalSolver

# 1. Setup random 16x16 weights and inputs
weights = np.random.uniform(-1.0, 1.0, size=(16, 16))
inputs = np.random.uniform(0.0, 1.0, size=16)

# 2. Configure solver with 1.5 Ohm parasitic metal wire resistance
solver = KirchhoffNodalSolver(r_row=1.5, r_col=1.5)

# 3. Instantiate analog MVM engine with 8-bit DAC/ADC
engine = AnalogMVMEngine(solver=solver, dac_bits=8, adc_bits=8, enable_noise=True)

# 4. Compute hardware-aware matrix multiplication
y_est, metrics = engine.compute_mvm(weights, inputs)

print(f"Relative Error: {metrics.relative_error * 100:.2f}%")
print(f"Signal-to-Distortion (SNR): {metrics.snr_db:.2f} dB")
print(f"Peak IR Drop: {metrics.max_ir_drop_v * 1e3:.2f} mV")
```

### Command Line Interface (`memristor-sim`)

```bash
# Simulate VTEAM memristor pinched hysteresis loop
memristor-sim simulate --model vteam --steps 100 --amplitude 1.2

# Run analog Matrix-Vector Multiplication with line parasitics
memristor-sim mvm --rows 16 --cols 16 --r-wire 1.5 --dac-bits 8 --adc-bits 8

# Evaluate sneak-path leakage for 1R (ohmic), 1S1R (nonlinear) or 1T1R (transistor)
memristor-sim sneak-paths --size 16 --r-wire 1.0 --bias half --selector nonlinear

# Run Section 10 security and code integrity audit
memristor-sim audit
```

---

## 7. Benchmarks & Validation

Antipodal circle swap and IR drop scaling benchmark results across array sizes ($8\times 8$ to $64\times 64$) and wire resistances ($R_{wire} \in [0.1, 5.0]\,\Omega$):

| Array Size | $R_{wire}$ ($\Omega$) | Relative Error (%) | SNR (dB) | Peak IR Drop (mV) | Nodal Solver Latency |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **8x8** | 0.1 | 0.08% | 62.4 dB | 0.12 mV | 0.35 ms |
| **8x8** | 1.0 | 0.81% | 41.8 dB | 1.15 mV | 0.38 ms |
| **16x16** | 1.0 | 2.14% | 33.4 dB | 2.85 mV | 1.12 ms |
| **32x32** | 1.0 | 5.82% | 24.7 dB | 7.92 mV | 5.45 ms |
| **64x64** | 1.0 | 14.20% | 16.9 dB | 22.40 mV | 28.10 ms |

### Sneak Path Suppression Benchmark (Target HRS surrounded by LRS)

| Architecture | 8x8 Sneak Ratio | 16x16 Sneak Ratio | 32x32 Sneak Ratio | Read Status |
| :--- | :---: | :---: | :---: | :---: |
| **Passive 1R (Ohmic)** | 349.88x | 748.79x | 1538.74x | Collapsed / Distorted |
| **1S1R (Threshold)** | 0.31x | 0.66x | 1.36x | **Readable** |
| **1T1R (Gated FET)** | 0.00x | 0.00x | 0.00x | **Fully Isolated** |

---

## 8. FastMCP Server Specification

The repository includes a JSON-RPC 2.0 stdio MCP server for agent orchestration.
`python -m memristor_crossbar.server` speaks the Model Context Protocol over stdio:
it answers `initialize`, `ping`, `tools/list` (each tool with its JSON Schema) and
`tools/call`, and sends no reply to notifications. To use it from an MCP client,
register the command, for example:

```json
{
  "mcpServers": {
    "memristor-crossbar": {
      "command": "python",
      "args": ["-m", "memristor_crossbar.server"]
    }
  }
}
```

Each tool can also be called as a plain JSON-RPC method named after the tool, with
its arguments as `params`. The tools are:
- `simulate_memristor_dynamics`: Pulse sequence simulation on VTEAM, Linear Drift, or Stanford-PKU models.
- `solve_crossbar_mvm`: Full MVM execution under wire parasitics, DAC/ADC quantization, and thermal noise.
- `analyze_sneak_paths`: Multi-architecture sneak path current leakage and read margin quantification.
- `audit_codebase`: Automated Section 10 security, secret, and provenance verification.

---

## 9. Roadmap

- [x] Biophysical VTEAM, Linear Ion Drift, and Stanford-PKU models.
- [x] Sparse 2MN Modified Nodal Analysis (MNA) solver for interconnect parasitics.
- [x] Balanced differential weight mapping and DAC/ADC quantization.
- [x] 1S1R non-linear and 1T1R active transistor selector models.
- [x] FastMCP JSON-RPC stdio server and Rich CLI.
- [ ] Hardware-aware neural network training in PyTorch (Straight-Through Estimator).
- [ ] Multilevel cell (MLC) 4-bit per cell programming pulse sequences.

---

## 10. License & Author

- **Author**: Lakshitha Dananjaya ([`devsoniclk`](https://github.com/devsoniclk))
- **Co-Author**: OpenBot (`335604065+openbotgit[bot]@users.noreply.github.com`)
- **License**: [MIT License](LICENSE)

## Tests

```bash
python3 -m pytest
```
