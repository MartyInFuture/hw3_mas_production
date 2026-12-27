import json
from datetime import datetime, timezone
from pathlib import Path

from guardrails import output_guardrail

MAX_OUTPUT_LENGTH = 500


class TrajectoryLogger:
    """Створює записи траєкторії від імені одного агента."""

    def __init__(self, agent_name: str):
        self.agent_name = agent_name

    def record(self, node: str, output: str, tool_calls: list[dict] | None = None) -> dict:
        return {
            "agent_name": self.agent_name,
            "node": node,
            "output": output_guardrail(output)[:MAX_OUTPUT_LENGTH],
            "tool_calls": [{"name": call["name"], "args": call["args"]} for call in tool_calls or []],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


def save_json(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
