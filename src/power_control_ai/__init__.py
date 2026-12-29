"""Power Control AI - Production-grade simulation & advisory control kernel.

Simulation / advisory / HIL testing only. Not certified for direct real-grid
protection relay or SCADA actuation without utility safety engineering.
"""

from .audit import AuditLogger
from .config import GridConfig
from .controller import PowerControlAI
from .models import (
    ActionType,
    ControlAction,
    ControlDecision,
    GeneratorUnit,
    GridState,
    Severity,
    TelemetryStatus,
)
from .safety import SafetyInterlock, SafetyResult
from .simulator import GridSimulator, SimulationResult, SimulationStep, get_scenario

__all__ = [
    "ActionType",
    "AuditLogger",
    "ControlAction",
    "ControlDecision",
    "GeneratorUnit",
    "GridConfig",
    "GridSimulator",
    "GridState",
    "PowerControlAI",
    "SafetyInterlock",
    "SafetyResult",
    "Severity",
    "SimulationResult",
    "SimulationStep",
    "TelemetryStatus",
    "get_scenario",
]

__version__ = "1.0.0"
