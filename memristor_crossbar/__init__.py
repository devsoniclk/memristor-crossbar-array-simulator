"""Memristor Crossbar Array Simulator.

Physics-based memristive switching dynamics, Kirchhoff mesh nodal grid solver,
and hardware-aware analog compute-in-memory (CiM) simulator.
"""

from memristor_crossbar.devices import (
    BiolekWindow,
    JoglekarWindow,
    LinearIonDriftModel,
    MemristorDevice,
    StanfordPKUModel,
    VTEAMModel,
)
from memristor_crossbar.mvm import (
    AnalogMVMEngine,
    DifferentialMapping,
    MVMMetrics,
)
from memristor_crossbar.selectors import (
    NonLinearSelector,
    OhmicSelector,
    SelectorDevice,
    TransistorSelector,
)
from memristor_crossbar.simulator import CrossbarArray
from memristor_crossbar.solver import KirchhoffNodalSolver, NodalSolution

__version__ = "0.1.0"
__all__ = [
    "AnalogMVMEngine",
    "BiolekWindow",
    "CrossbarArray",
    "DifferentialMapping",
    "JoglekarWindow",
    "KirchhoffNodalSolver",
    "LinearIonDriftModel",
    "MVMMetrics",
    "MemristorDevice",
    "NodalSolution",
    "NonLinearSelector",
    "OhmicSelector",
    "SelectorDevice",
    "StanfordPKUModel",
    "TransistorSelector",
    "VTEAMModel",
]
