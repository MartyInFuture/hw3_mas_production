"""Запускає LangGraph і CrewAI на однакових запитах. Результат: comparison.json"""
import asyncio
import time
from pathlib import Path
from uuid import uuid4

from langchain_core.callbacks import get_usage_metadata_callback
from langgraph.graph.state import CompiledStateGraph

from demo import QUERIES
from llm import create_llm
from mas_crewai import ask_crew, create_crew_llm
from mas_langgraph import ask, final_answer, open_mas
from observability import enable_tracing
from trajectory_logger import save_json

PROJECT_DIR = Path(__file__).parent
RESULTS_PATH = PROJECT_DIR / "comparison.json"
# Лише код оркестрації: tools, промпти, guardrails і MCP-сервер спільні для обох версій.
SOURCES = {
    "LangGraph": [
        "mas_langgraph.py", "react_agent.py", "plan_execute.py", "state.py",
        "safety.py", "tool_executor.py", "hitl.py", "mcp_client.py",
    ],
    "CrewAI": ["mas_crewai.py"],
}


def count_loc(filenames: list[str]) -> int:
    lines = [line for name in filenames for line in (PROJECT_DIR / name).read_text(encoding="utf-8").splitlines()]
    return sum(bool(line.strip()) for line in lines)


async def run_langgraph(app: CompiledStateGraph, query: str) -> tuple[str, int]:
    with get_usage_metadata_callback() as usage:
        state = await ask(app, query, f"compare-{uuid4().hex[:6]}")
    return final_answer(state), sum(model["total_tokens"] for model in usage.usage_metadata.values())


async def run_crewai(query: str) -> tuple[str, int]:
    llm = create_crew_llm()  # окремий екземпляр на запит, щоб лічильник токенів починався з нуля
    answer = await asyncio.to_thread(ask_crew, query, llm)
    return answer, llm.get_token_usage_summary().total_tokens


async def measure(framework: str, query: str, run: asyncio.Future) -> dict:
    started = time.perf_counter()
    answer, tokens = await run
    latency_ms = round((time.perf_counter() - started) * 1000)
    return {"framework": framework, "query": query, "answer": answer, "tokens": tokens, "latency_ms": latency_ms}


def summarize(framework: str, results: list[dict]) -> dict:
    runs = [result for result in results if result["framework"] == framework]
    return {
        "loc": count_loc(SOURCES[framework]),
        "tokens": sum(run["tokens"] for run in runs),
        "latency_ms": sum(run["latency_ms"] for run in runs),
    }


async def main() -> None:
    enable_tracing()
    results = []
    async with open_mas(create_llm()) as app:
        for query in QUERIES:
            results.append(await measure("LangGraph", query, run_langgraph(app, query)))
            results.append(await measure("CrewAI", query, run_crewai(query)))
    summary = {framework: summarize(framework, results) for framework in SOURCES}
    save_json(RESULTS_PATH, [{"summary": summary, "runs": results}])
    for result in results:
        print(f"\n=== {result['framework']}: {result['query']}\n{result['answer']}")
        print(f"[{result['tokens']} токенів, {result['latency_ms']} мс]")
    print("\n", summary)


if __name__ == "__main__":
    asyncio.run(main())
