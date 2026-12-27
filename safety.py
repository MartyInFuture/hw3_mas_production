import asyncio
import json
from itertools import groupby

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from state import AgentState, new_state
from trajectory_logger import TrajectoryLogger

MAX_STEPS = 10
MAX_REPEATS = 3
TIMEOUT_SECONDS = 120


def current_turn(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Повідомлення після останнього запиту: старі запити не мають вважатися зацикленням."""
    turn_start = max((i for i, message in enumerate(messages) if isinstance(message, HumanMessage)), default=0)
    return messages[turn_start:]


def has_loop(messages: list[AnyMessage]) -> bool:
    signatures = [
        (call["name"], json.dumps(call["args"], sort_keys=True))
        for message in current_turn(messages) if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    return any(len(list(group)) >= MAX_REPEATS for _, group in groupby(signatures))


def stop_reason(state: AgentState) -> str | None:
    if has_loop(state["messages"]):
        return "loop_detected"
    if state["step_count"] >= MAX_STEPS:
        return "max_steps"
    return None


async def run_agent(agent: CompiledStateGraph, messages: list[AnyMessage], timeout: float = TIMEOUT_SECONDS) -> dict:
    try:
        return await asyncio.wait_for(agent.ainvoke(new_state(messages)), timeout)
    except TimeoutError:
        answer = f"Виконання зупинено: перевищено ліміт {timeout} с."
        return {
            "messages": [AIMessage(answer)],
            "trajectory": [TrajectoryLogger(agent.name).record("timeout", answer)],
            "completed": True,
        }
