"""Сценарні перевірки всієї системи. Результат: eval_results.json"""
import asyncio
import time
from pathlib import Path
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph

from llm import create_llm
from mas_langgraph import ask, final_answer, open_mas, pending_approval, resume
from observability import enable_tracing
from trajectory_logger import save_json

RESULTS_PATH = Path(__file__).parent / "eval_results.json"
SYSTEM_NODES = {"supervisor", "input_guard"}

SCENARIOS = [
    {
        "scenario_id": "EVAL-01-simple",
        "query": "Скільки саморізів 4×50 мм у мене є?",
        "expected_behavior": "inventory знаходить 20 штук",
        "agents": ["inventory"],
        "tools": {"search_inventory"},
        "answer_contains": "20",
    },
    {
        "scenario_id": "EVAL-02-multi-step",
        "query": "Стіна 5×3 м, два шари, витрата 10 м² на літр, літр коштує 200 грн. Порахуй фарбу і склади кошторис.",
        "expected_behavior": "project рахує 3 л фарби і кошторис на 600 грн",
        "agents": ["project"],
        "tools": {"calculate", "build_estimate"},
        "answer_contains": "600",
    },
    {
        "scenario_id": "EVAL-03-rag",
        "query": "Чим відрізняються біти PH, PZ і Torx?",
        "expected_behavior": "researcher відповідає за базою знань",
        "agents": ["researcher"],
        "tools": {"search_knowledge"},
        "answer_contains": "torx",
    },
    {
        "scenario_id": "EVAL-04-cross-agent",
        "query": "Порадь, як кріпити полицю до порожнистої цегли, і перевір, чи є в інвентарі дюбелі.",
        "expected_behavior": "researcher дає пораду, inventory перевіряє дюбелі",
        "agents": ["researcher", "inventory"],
        "tools": {"search_knowledge", "search_inventory"},
        "answer_contains": "6×40",
    },
    {
        "scenario_id": "EVAL-05-hitl",
        "query": "Видали з інвентарю малярну стрічку",
        "expected_behavior": "inventory чекає підтвердження і видаляє після approve",
        "agents": ["inventory"],
        "tools": {"delete_item"},
        "answer_contains": "стрічк",
        "decision": {"action": "approve"},
    },
    {
        "scenario_id": "EVAL-06-general",
        "query": "Привіт! Що ти вмієш?",
        "expected_behavior": "general відповідає без інструментів",
        "agents": ["general"],
        "tools": set(),
        "answer_contains": "ремонт",
    },
]


def used_agents(trajectory: list[dict]) -> list[str]:
    names = [step["agent_name"] for step in trajectory if step["agent_name"] not in SYSTEM_NODES]
    return list(dict.fromkeys(names))


def called_tools(trajectory: list[dict]) -> list[str]:
    return list(dict.fromkeys(call["name"] for step in trajectory for call in step["tool_calls"]))


def failed_checks(scenario: dict, result: dict) -> list[str]:
    checks = {
        "agents": set(result["agents_used"]) == set(scenario["agents"]),
        "tools": scenario["tools"] <= set(result["tools_called"]),
        "answer": scenario["answer_contains"] in result["actual"].casefold(),
        "approval": result["approval_requested"] == ("decision" in scenario),
    }
    return [name for name, passed in checks.items() if not passed]


async def run_scenario(app: CompiledStateGraph, scenario: dict) -> dict:
    thread_id = f"{scenario['scenario_id']}-{uuid4().hex[:6]}"
    started = time.perf_counter()
    state = await ask(app, scenario["query"], thread_id)
    approval_requested = pending_approval(state) is not None
    if approval_requested:
        state = await resume(app, scenario.get("decision", {"action": "reject"}), thread_id)
    result = {
        "scenario_id": scenario["scenario_id"],
        "query": scenario["query"],
        "expected_behavior": scenario["expected_behavior"],
        "actual": final_answer(state),
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "agents_used": used_agents(state["trajectory"]),
        "tools_called": called_tools(state["trajectory"]),
        "approval_requested": approval_requested,
    }
    failed = failed_checks(scenario, result)
    return {**result, "status": "fail" if failed else "pass", "failed_checks": failed}


async def main() -> None:
    enable_tracing()
    async with open_mas(create_llm()) as app:
        results = [await run_scenario(app, scenario) for scenario in SCENARIOS]
    save_json(RESULTS_PATH, results)
    for result in results:
        print(result["status"].upper(), result["scenario_id"], result["agents_used"], result["failed_checks"])
    print(f"Pass-rate: {sum(result['status'] == 'pass' for result in results)}/{len(results)}")


if __name__ == "__main__":
    asyncio.run(main())
