# Architecture Specification: Memristor Crossbar Array Simulator

## 1. Physical Layer: Memristive Switching Kinetics

The simulator models two-terminal non-volatile and volatile resistance switching devices using three established biophysical formulations:

### Linear Ion Drift (Strukov et al., HP Labs)
Models boundary velocity of the doped TiO2-x conductive front under electric field:
$$\frac{dx}{dt} = \mu_v \frac{R_{on}}{D^2} i(t) f(x)$$
Where $f(x)$ is a boundary window function (Joglekar or Biolek) preventing unphysical state saturation at $x \in \{0, 1\}$.

### Voltage Threshold Adaptive Memristor (VTEAM)
Piecewise polynomial switching dynamics with distinct positive/negative voltage thresholds ($v_{on}, v_{off}$):
$$\frac{dw}{dt} = \begin{cases}
k_{on} \left(\frac{v(t)}{v_{on}} - 1\right)^{\alpha_{on}}, & v(t) \ge v_{on} \\
k_{off} \left(\frac{v(t)}{v_{off}} - 1\right)^{\alpha_{off}}, & v(t) \le v_{off} \\
0, & v_{off} < v(t) < v_{on}
\end{cases}$$

### Stanford-PKU Gap Kinetics Model
Filamentary transition dynamics governed by oxygen vacancy hopping and Arrhenius thermal activation:
$$\frac{dg}{dt} = -v_0 \exp\left(-\frac{E_a}{k_B T}\right) \sinh\left(\frac{\gamma a_0 q V}{t_{ox} k_B T}\right)$$

---

## 2. Electro-Physical Grid Layer: Modified Nodal Analysis (MNA)

In an $M \times N$ crossbar array with finite interconnect line resistances ($r_{row}, r_{col}$), the mesh node voltages satisfy Kirchhoff's Current Law:

```mermaid
graph TD
    subgraph Wordline Node i,j
        WL_in["V_WL(i, j-1)"] -->|r_row| WL["V_WL(i, j)"]
        WL -->|r_row| WL_out["V_WL(i, j+1)"]
    end
    WL -->|G_cell(i,j)| BL["V_BL(i, j)"]
    subgraph Bitline Node i,j
        BL_in["V_BL(i-1, j)"] -->|r_col| BL
        BL -->|r_col| BL_out["V_BL(i+1, j)"]
    end
```

The system forms a $2MN \times 2MN$ symmetric positive-definite sparse linear matrix equation:
$$A \cdot V = b$$

Solved via sparse LU factorization (`scipy.sparse.linalg.spsolve`), with Picard fixed-point iterations for non-linear 1S1R threshold selectors.

---

## 3. Analog Compute-In-Memory (CiM) Inference Pipeline

1. **Weight Quantization & Mapping**: Real-valued matrices $W \in [-W_{max}, W_{max}]$ mapped into balanced differential conductance pairs:
   $$W_{ij} = \kappa \cdot (G_{ij}^+ - G_{ij}^-)$$
2. **DAC Conversion**: Continuous inputs $x$ mapped to voltage pulses $V_{dac} \in [0, V_{read}]$.
3. **KCL Solution**: Simultaneous evaluation of positive and negative crossbars under parasitic IR drop.
4. **Differential Sensed Current**: $I_{diff}[j] = I^+[j] - I^-[j]$.
5. **ADC Conversion & Noise**: Transimpedance amplifier sensing with thermal Johnson-Nyquist noise and $B_{adc}$-bit quantization.
