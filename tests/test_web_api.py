from fastapi.testclient import TestClient

from roboarm_x.web.server import app

client = TestClient(app)
HEADERS = {"X-Session-Id": "pytest-session"}


def test_web_health_and_static_assets():
    r = client.get("/", headers=HEADERS)
    assert r.status_code == 200
    assert "ROBOARM X" in r.text

    logo = client.get("/assets/logo.png")
    assert logo.status_code == 200
    assert logo.headers["content-type"].startswith("image/png")

    js = client.get("/static/studio.js")
    assert js.status_code == 200

    health = client.get("/api/health", headers=HEADERS)
    assert health.status_code == 200
    assert health.json()["status"] == "ok"


def test_web_robots_fk_ik_and_physics_flow():
    robots = client.get("/api/robots", headers=HEADERS).json()
    assert "Industrial 6-DOF" in robots["presets"]

    sel = client.post("/api/robots/select", json={"preset": "Planar 2-Link"}, headers=HEADERS)
    assert sel.status_code == 200
    assert sel.json()["spec"]["dof"] == 2

    ik = client.post("/api/ik", json={"target_xyz": [0.42, 0.20, 0.22], "mode": "auto"}, headers=HEADERS)
    assert ik.status_code == 200
    assert ik.json()["reachable"] is True
    assert ik.json()["position_error"] < 1e-4

    sync = client.post(
        "/api/physics/sync",
        json={"targets": ik.json()["positions"], "gripper_open": True, "direct": True},
        headers=HEADERS,
    )
    assert sync.status_code == 200
    assert len(sync.json()["positions"]) == 2


def test_web_path_control_workspace_and_ai_validator():
    client.post("/api/robots/select", json={"preset": "Industrial 6-DOF"}, headers=HEADERS)

    path = client.post(
        "/api/path",
        json={
            "kind": "circle",
            "current_positions": [0.2, -1.2, 1.1, 0.0, 0.4, 0.0],
            "target_xyz": [0.55, 0.0, 0.35],
            "radius": 0.08,
            "plane": "XY",
            "samples": 24,
        },
        headers=HEADERS,
    )
    assert path.status_code == 200
    assert len(path.json()["joint_waypoints"]) == 24

    ctrl = client.post(
        "/api/control/experiment",
        json={"controller": "PID", "kp": 4.5, "ki": 0.4, "kd": 0.25, "speed_scale": 1.0},
        headers=HEADERS,
    )
    assert ctrl.status_code == 200
    assert ctrl.json()["rms_joint_error"] > 0

    ws = client.post("/api/workspace", headers=HEADERS)
    assert ws.status_code == 200
    assert len(ws.json()["points"]) == 2000

    ok_ai = client.post("/api/ai/command", json={"text": "Set joint 2 to -30 degrees"}, headers=HEADERS)
    assert ok_ai.status_code == 200
    assert ok_ai.json()["command"]["action"] == "set_joint"

    bad_ai = client.post("/api/ai/command", json={"text": "Set joint 2 to 999 degrees"}, headers=HEADERS)
    assert bad_ai.status_code == 400


def test_web_custom_designer_and_box_grasp_lift_release():
    custom = {
        "name": "Designed 3-DOF",
        "description": "Custom arm test",
        "has_dual_jaw_gripper": True,
        "joints": [
            {"name": "j1", "kind": "revolute", "axis": [0, 0, 1], "lower": -3.14, "upper": 3.14, "link_length": 0.25, "mass": 1.5, "max_velocity": 2.0, "max_force": 80.0},
            {"name": "j2", "kind": "revolute", "axis": [0, 1, 0], "lower": -2.2, "upper": 2.2, "link_length": 0.25, "mass": 1.2, "max_velocity": 2.0, "max_force": 80.0},
            {"name": "j3", "kind": "revolute", "axis": [0, 1, 0], "lower": -2.2, "upper": 2.2, "link_length": 0.20, "mass": 1.0, "max_velocity": 2.0, "max_force": 80.0},
        ],
    }
    sel = client.post("/api/robots/select", json={"custom_spec": custom}, headers=HEADERS)
    assert sel.status_code == 200
    assert sel.json()["spec"]["name"] == "Designed 3-DOF"

    # Switch back to Industrial 6-DOF, move gripper over cube (0.48, -0.25, 0.055), close to grasp, lift, and release
    client.post("/api/robots/select", json={"preset": "Industrial 6-DOF"}, headers=HEADERS)
    ik_grasp = client.post("/api/ik", json={"target_xyz": [0.425, -0.25, 0.15], "mode": "dls"}, headers=HEADERS).json()
    client.post("/api/physics/sync", json={"targets": ik_grasp["positions"], "gripper_open": True, "direct": True}, headers=HEADERS)
    held_sync = client.post("/api/physics/sync", json={"targets": ik_grasp["positions"], "gripper_open": False, "steps": 6}, headers=HEADERS).json()
    assert held_sync["demo_objects"]
    assert held_sync["demo_objects"][0]["held"] is True

    ik_lift = client.post("/api/ik", json={"target_xyz": [0.425, -0.25, 0.42], "initial_positions": ik_grasp["positions"], "mode": "dls"}, headers=HEADERS).json()
    lift_sync = client.post("/api/physics/sync", json={"targets": ik_lift["positions"], "gripper_open": False, "direct": True, "steps": 6}, headers=HEADERS).json()
    assert lift_sync["demo_objects"][0]["position"][2] > 0.25

    drop_sync = client.post("/api/physics/sync", json={"targets": ik_lift["positions"], "gripper_open": True, "steps": 6}, headers=HEADERS).json()
    assert drop_sync["demo_objects"][0]["held"] is False
