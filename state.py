import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    plan: list[str]
    current_step: int
    results: list[str]
    step_count: int
    trajectory: Annotated[list[dict], operator.add]
    completed: bool


def new_state(messages: list[AnyMessage]) -> AgentState:
    return {
        "messages": messages,
        "plan": [],
        "current_step": 0,
        "results": [],
        "step_count": 0,
        "trajectory": [],
        "completed": False,
    }
