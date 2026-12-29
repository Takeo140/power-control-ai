"""Traffic Signal AI - Practical urban traffic signal control kernel & simulator.

Simulation / HIL testing / operator advisory use only. Not certified for
direct actuation of live public traffic signal controllers.
"""

from .audit import AuditLogger
from .config import IntersectionConfig
from .controller import CorridorCoordinator, TrafficSignalAI
from .models import (
    Approach,
    ApproachTelemetry,
    ControlDecision,
    ControlMode,
    IntersectionState,
    Phase,
    Severity,
    SignalStage,
    TelemetryStatus,
)
from .safety import SafetyInterlock, SafetyResult
from .simulator import (
    SimulationResult,
    SimulationStep,
    TrafficSimulator,
    compare_fixed_vs_ai,
    get_scenario,
)

__all__ = [
    "Approach",
    "ApproachTelemetry",
    "AuditLogger",
    "ControlDecision",
    "ControlMode",
    "CorridorCoordinator",
    "IntersectionConfig",
    "IntersectionState",
    "Phase",
    "SafetyInterlock",
    "SafetyResult",
    "Severity",
    "SignalStage",
    "SimulationResult",
    "SimulationStep",
    "TelemetryStatus",
    "TrafficSignalAI",
    "TrafficSimulator",
    "compare_fixed_vs_ai",
    "get_scenario",
]

__version__ = "1.0.0"
