"""Демонстрація: запити до різних агентів, відновлення після «краху», approve / edit / reject."""
import asyncio
from pathlib import Path
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph

from llm import create_llm
from mas_langgraph import ask, final_answer, open_mas, pending_approval, resume
from observability import enable_tracing
from trajectory_logger import save_json

TRAJECTORY_PATH = Path(__file__).parent / "trajectory.json"

QUERIES = [
    "Які саморізи є в інвентарі?",
    "Стіна 4×2.5 м, два шари фарби, витрата 10 м² на літр, літр коштує 250 грн. Порахуй фарбу і склади кошторис.",
    "Як підібрати кріплення для полиці на порожнисту цеглу?",
]
HITL_SCENARIOS = [
    ("Видали з інвентарю саморізи 4×30 мм", {"action": "edit", "args": {"name": "Саморіз 4×50 мм"}}),
    ("Видали з інвентарю рулетку", {"action": "reject"}),
]


def show(title: str, state: dict) -> None:
    answer = final_answer(state) or f"Граф чекає підтвердження: {pending_approval(state)}"
    print(f"\n=== {title}\nАгент: {state['current_agent']}\n{answer}")


async def demo_agents(app: CompiledStateGraph, run_id: str) -> list[dict]:
    trajectory = []
    for number, query in enumerate(QUERIES, 1):
        state = await ask(app, query, f"{run_id}-query-{number}")
        show(query, state)
        trajectory += state["trajectory"]
    return trajectory


async def demo_hitl(app: CompiledStateGraph, run_id: str) -> list[dict]:
    trajectory = []
    for number, (query, decision) in enumerate(HITL_SCENARIOS, 1):
        thread_id = f"{run_id}-hitl-{number}"
        await ask(app, query, thread_id)
        state = await resume(app, decision, thread_id)
        show(f"{query} -> {decision}", state)
        trajectory += state["trajectory"]
    return trajectory


async def main() -> None:
    enable_tracing()
    llm = create_llm()
    run_id = uuid4().hex[:6]
    crash_thread = f"{run_id}-crash"

    async with open_mas(llm) as app:
        trajectory = await demo_agents(app, run_id)
        state = await ask(app, "Видали з інвентарю молоток", crash_thread)
        print("\n=== «Крах»: граф чекає підтвердження, закриваємо систему\n", pending_approval(state))

    async with open_mas(llm) as app:
        state = await resume(app, {"action": "approve"}, crash_thread)
        show("Відновлено з SQLite, approve", state)
        trajectory += state["trajectory"] + await demo_hitl(app, run_id)

    save_json(TRAJECTORY_PATH, trajectory)


if __name__ == "__main__":
    asyncio.run(main())
