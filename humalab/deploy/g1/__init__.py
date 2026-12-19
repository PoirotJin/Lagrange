"""Unitree G1 (23-DoF & 29-DoF) Deployment & Cross-Backend Validation Stack."""

from humalab.deploy.g1.exporter import export_g1_policy_bundle, load_exported_g1_policy
from humalab.deploy.g1.hw_safety import G1SafetyCfg, G1SafetyController, HardwareTelemetryCheck
from humalab.deploy.g1.obs_contract import (
    UNITREE_G1_23DOF_SDK_JOINT_ORDER,
    UNITREE_G1_23DOF_SDK_MOTOR_IDS,
    UNITREE_G1_29DOF_SDK_JOINT_ORDER,
    build_g1_obs_numpy,
    build_obs_layout,
    compute_gait_phase_obs,
    layout_has_privileged_terms,
)
from humalab.deploy.g1.spec import (
    ALLOWED_REAL_OVERRIDES,
    G1DeploySpec,
    G1RealOverlayCfg,
    build_g1_deploy_spec,
    validate_real_overlay_diff,
    write_unitree_mjlab_deploy_yaml,
)
from humalab.deploy.g1.unitree_sdk_bridge import (
    G1BridgeCfg,
    G1HardwareBridge,
    G1LowStateFrame,
    MockLoopbackTransport,
    UnitreeSDK2Transport,
)

__all__ = [
    "ALLOWED_REAL_OVERRIDES",
    "G1BridgeCfg",
    "G1DeploySpec",
    "G1HardwareBridge",
    "G1LowStateFrame",
    "G1RealOverlayCfg",
    "G1SafetyCfg",
    "G1SafetyController",
    "HardwareTelemetryCheck",
    "MockLoopbackTransport",
    "UNITREE_G1_23DOF_SDK_JOINT_ORDER",
    "UNITREE_G1_23DOF_SDK_MOTOR_IDS",
    "UNITREE_G1_29DOF_SDK_JOINT_ORDER",
    "UnitreeSDK2Transport",
    "build_g1_deploy_spec",
    "build_g1_obs_numpy",
    "build_obs_layout",
    "compute_gait_phase_obs",
    "export_g1_policy_bundle",
    "layout_has_privileged_terms",
    "load_exported_g1_policy",
    "validate_real_overlay_diff",
    "write_unitree_mjlab_deploy_yaml",
]
