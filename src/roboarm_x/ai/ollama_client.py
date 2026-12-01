from __future__ import annotations

import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen

from roboarm_x.ai.command_validator import CommandValidationError, CommandValidator
from roboarm_x.robotics.robot_model import RobotModel


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    """Local-only Ollama client. It does not call cloud endpoints or use API keys."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", model: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model or os.getenv("ROBOARM_OLLAMA_MODEL", "qwen2.5:3b")

    def is_available(self) -> bool:
        try:
            with urlopen(f"{self.base_url}/api/tags", timeout=1.5) as response:
                return response.status == 200
        except (URLError, TimeoutError, OSError):
            return False

    def interpret_command(self, text: str, robot: RobotModel) -> dict:
        if not text.strip():
            raise OllamaError("Enter a command first.")
        if not self.is_available():
            raise OllamaError(
                "Ollama is not responding at 127.0.0.1:11434. Start Ollama and pull the configured local model."
            )
        joint_description = "\n".join(
            f"{index + 1}. {joint.name}: {joint.kind}, limits [{joint.lower:.4f}, {joint.upper:.4f}]"
            for index, joint in enumerate(robot.spec.joints)
        )
        system_prompt = (
            "You are the command interpreter for a robotics simulator. Return exactly one JSON object, "
            "without markdown. Never claim the robot has moved. Do not invent joint indices. "
            "Supported schemas: {\"action\":\"set_joint\",\"joint\":1,\"value\":30,\"unit\":\"degrees\"}; "
            "{\"action\":\"gripper\",\"state\":\"open\"}; {\"action\":\"reset\"}. "
            "Only select a single joint command per response. If the request is ambiguous or unsafe, "
            "return {\"action\":\"invalid\"}. For prismatic joints use metres or millimetres."
        )
        prompt = f"Robot: {robot.spec.name}\nJoint list:\n{joint_description}\nUser command: {text}"
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": 0.0},
        }
        request = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=40) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise OllamaError(f"Local Ollama request failed: {exc}") from exc
        try:
            model_output = json.loads(body["message"]["content"])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise OllamaError("Ollama did not return valid JSON.") from exc
        try:
            return CommandValidator.validate(model_output, robot)
        except CommandValidationError as exc:
            raise OllamaError(f"Command rejected by the safety validator: {exc}") from exc
