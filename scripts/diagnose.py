from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    print("ROBOARM X environment diagnostics")
    print(f"Platform: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]} ({platform.machine()})")
    failures = 0
    for module in ("numpy", "scipy", "PySide6", "pybullet", "matplotlib"):
        try:
            loaded = importlib.import_module(module)
            version = getattr(loaded, "__version__", "available")
            print(f"[OK] {module}: {version}")
        except Exception as exc:
            failures += 1
            print(f"[MISSING] {module}: {exc}")

    try:
        from roboarm_x.config.robot_specs import industrial_6dof
        from roboarm_x.hardware.pybullet_backend import PyBulletBackend
        from roboarm_x.robotics.robot_model import RobotModel

        backend = PyBulletBackend(RobotModel(industrial_6dof()))
        backend.connect()
        backend.step(12)
        states = backend.read_joint_states()
        image = backend.render(320, 240)
        print(f"[OK] PyBullet model: {len(states)} arm joints")
        print(f"[OK] TinyRenderer frame: {image.shape}")
        backend.disconnect()
    except Exception as exc:
        failures += 1
        print(f"[FAILED] PyBullet integration smoke test: {exc}")

    try:
        from roboarm_x.ai.ollama_client import OllamaClient

        client = OllamaClient()
        print(f"[INFO] Ollama local endpoint: {'available' if client.is_available() else 'not running (optional)'}")
    except Exception as exc:
        print(f"[INFO] Ollama check skipped: {exc}")

    print(f"\nDiagnostic result: {failures} required check(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
