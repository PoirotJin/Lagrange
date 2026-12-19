"""Lagrange (HumaLab) Core v1.4: Modular Manager-Based GPU Environment, Actuators & Bucketed Multi-Graph Runtime."""

from .actuators import ActuatorSim2RealCfg, ExternalPushCfg, ExternalPushScheduler, Sim2RealActuatorBank
from .capabilities import (
    MJWarpCapabilities,
    StepResult,
    collect_provenance,
    file_sha256,
    resolve_backend_and_device,
)
from .managers import (
    CommandManager,
    EventManager,
    EventTermCfg,
    ObservationManager,
    ObservationTermCfg,
    RewardManager,
    RewardTermCfg,
    TerminationManager,
    TerminationTermCfg,
    UniformVelocityCommand,
)
from .sim_env import HumaLabManagerEnv, ManagerEnvCfg
from .bucketed_env import BucketSpec, HumaLabBucketedEnv

__all__ = [
    "MJWarpCapabilities",
    "StepResult",
    "resolve_backend_and_device",
    "collect_provenance",
    "file_sha256",
    "ActuatorSim2RealCfg",
    "ExternalPushCfg",
    "ExternalPushScheduler",
    "Sim2RealActuatorBank",
    "ObservationTermCfg",
    "ObservationManager",
    "RewardTermCfg",
    "RewardManager",
    "TerminationTermCfg",
    "TerminationManager",
    "EventTermCfg",
    "EventManager",
    "CommandManager",
    "UniformVelocityCommand",
    "ManagerEnvCfg",
    "HumaLabManagerEnv",
    "BucketSpec",
    "HumaLabBucketedEnv",
]
