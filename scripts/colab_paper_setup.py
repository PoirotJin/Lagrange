"""Full Fresh-Runtime Colab H100/G4/A100 Setup:
1. Base Python (MJWarp 4.1.0 + MuJoCo 4.1.0 + mjlab + Genesis + Newton + rsl-rl/skrl/SB3 + HumaLab v1.3)
2. Isolated /content/venv_mjw3 (MJWarp 3.9.0.1 + MuJoCo 3.9.0, sharing exact torch/CUDA/rsl-rl/warp-lang)
3. Isolated /content/venv_isaac (Python 3.10 + Isaac Sim 4.5 + IsaacLab v2.1.0 + rsl-rl-lib)
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def run(cmd: str, check: bool = True) -> int:
    print(f"\n>>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {cmd}")
    return rc


def main() -> None:
    run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    run("free -h && df -h /content && python3 --version")

    Path("/content/exp_paper").mkdir(parents=True, exist_ok=True)
    Path("/content/cache_mjw4").mkdir(exist_ok=True)
    Path("/content/cache_mjw3").mkdir(exist_ok=True)
    Path("/content/humalab_v13").mkdir(exist_ok=True)

    run("tar -xzf /content/humalab_v13.tar.gz -C /content/humalab_v13")
    run("pip install -q uv")

    # 1. Base MJWarp 4.1.0 stack + external pip-installable stacks
    run(
        "uv pip install --system --quiet "
        "mujoco==4.1.0 mujoco-core==4.1.0 mujoco-warp==4.1.0 warp-lang "
        "rsl-rl-lib skrl stable-baselines3 gymnasium imageio imageio-ffmpeg pytest tensordict "
        "mjlab mjviser mediapy viser tqdm tensorboard tyro trimesh omegaconf scipy prettytable"
    )
    run("uv pip install --system --quiet genesis-world || true", check=False)
    run("uv pip install --system --quiet newton || true", check=False)
    # Re-pin exact 4.1.0 in system env after optional deps
    run("uv pip install --system --quiet --reinstall --no-deps mujoco==4.1.0 mujoco-core==4.1.0 mujoco-warp==4.1.0")
    run("uv pip install --system --quiet --no-deps -e /content/humalab_v13")

    # 2. Isolated MJWarp 3.9.0.1 venv sharing system torch/CUDA/rsl-rl/skrl/warp-lang bit-for-bit!
    run("rm -rf /content/venv_mjw3 && uv venv --system-site-packages /content/venv_mjw3")
    run(
        "uv pip install --python /content/venv_mjw3/bin/python --quiet --reinstall --no-deps "
        "mujoco==3.9.0 mujoco-warp==3.9.0.1"
    )
    run("uv pip install --python /content/venv_mjw3/bin/python --quiet --no-deps -e /content/humalab_v13")

    # Export exact freeze diff
    run("uv pip freeze --system > /content/exp_paper/freeze_mjw4.txt")
    run("uv pip freeze --python /content/venv_mjw3/bin/python > /content/exp_paper/freeze_mjw3.txt")
    run("diff -u /content/exp_paper/freeze_mjw4.txt /content/exp_paper/freeze_mjw3.txt > /content/exp_paper/freeze_diff.txt || true", check=False)

    # Verify BOTH MJWarp environments + XML resolution + pytest
    run(
        'WARP_CACHE_PATH=/content/cache_mjw4 python3 -c "'
        'import torch, mujoco, mujoco_warp, warp, rsl_rl, skrl, humalab, mjlab.tasks; '
        'from humalab.assets.robots import resolve_asset_xml; '
        'print(\'MJW4 OK:\', torch.__version__, mujoco.__version__, mujoco_warp.__version__, warp.__version__); '
        'print(\'G1:\', resolve_asset_xml([\'unitree_g1/xmls/g1.xml\'])); '
        'print(\'GO1:\', resolve_asset_xml([\'unitree_go1/xmls/go1.xml\']))"'
    )
    run(
        'WARP_CACHE_PATH=/content/cache_mjw3 /content/venv_mjw3/bin/python -c "'
        'import torch, mujoco, mujoco_warp, warp, rsl_rl, skrl, humalab; '
        'print(\'MJW3 OK:\', torch.__version__, mujoco.__version__, mujoco_warp.__version__, warp.__version__)"'
    )
    run("cd /content/humalab_v13 && WARP_CACHE_PATH=/content/cache_mjw4 python3 -m pytest -q tests/")
    run("cd /content/humalab_v13 && WARP_CACHE_PATH=/content/cache_mjw3 /content/venv_mjw3/bin/python -m pytest -q tests/")

    # 3. Isolated Python 3.10 IsaacLab (PhysX 5) venv on H100/G4/A100
    rc_is = run(
        "rm -rf /content/venv_isaac && uv venv --python 3.10 /content/venv_isaac && "
        "uv pip install --python /content/venv_isaac/bin/python --quiet torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 && "
        "uv pip install --python /content/venv_isaac/bin/python --quiet 'isaacsim[all,extscache]==4.5.0' --extra-index-url https://pypi.nvidia.com && "
        "rm -rf /content/IsaacLab && git clone --depth 1 -b v2.1.0 https://github.com/isaac-sim/IsaacLab.git /content/IsaacLab && "
        "uv pip install --python /content/venv_isaac/bin/python --quiet rsl-rl-lib && "
        "uv pip install --python /content/venv_isaac/bin/python --quiet --no-deps -e /content/IsaacLab/source/isaaclab -e /content/IsaacLab/source/isaaclab_assets -e /content/IsaacLab/source/isaaclab_rl -e /content/IsaacLab/source/isaaclab_tasks",
        check=False,
    )
    print(f"ISAACLAB_SETUP_RC={rc_is}", flush=True)
    print("\n=== COLAB SETUP COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
