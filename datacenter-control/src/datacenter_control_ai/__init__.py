"""Data Center Control AI - Practical compute, power, and cooling control kernel.

Simulation / digital-twin / advisory use only. Not certified for direct
actuation of live BMS/DCIM, PDU breakers, or production power/thermal equipment.
"""

from .audit import AuditLogger
from .config import DataCenterConfig
from .controller import DataCenterControlAI
from .ml import OnlineThermalDemandForecaster, QLearningCoolingAgent, train_datacenter_agent
from .models import (
    ActionType,
    ControlAction,
    ControlDecision,
    DataCenterState,
    ServerRackState,
    Severity,
    TelemetryStatus,
)
from .safety import SafetyInterlock, SafetyResult
from .simulator import (
    DataCenterSimulator,
    SimulationResult,
    SimulationStep,
    compare_static_vs_ai,
    get_scenario,
)

__all__ = [
    "ActionType",
    "AuditLogger",
    "ControlAction",
    "ControlDecision",
    "DataCenterConfig",
    "DataCenterControlAI",
    "DataCenterSimulator",
    "DataCenterState",
    "OnlineThermalDemandForecaster",
    "QLearningCoolingAgent",
    "train_datacenter_agent",
    "SafetyInterlock",
    "SafetyResult",
    "ServerRackState",
    "Severity",
    "SimulationResult",
    "SimulationStep",
    "TelemetryStatus",
    "compare_static_vs_ai",
    "get_scenario",
]

__version__ = "2.0.0"
