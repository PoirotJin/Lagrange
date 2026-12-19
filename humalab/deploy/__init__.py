"""Decoupled Sim-to-Real deployment packages for Lagrange-trained policies.

Zero reverse dependencies: `humalab/` core NEVER imports `humalab.deploy`,
and `humalab.deploy` NEVER requires third-party RL libraries (`rsl_rl`, `skrl`) at robot runtime.
"""
