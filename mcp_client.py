import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import NamedTuple

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

SERVER_NAME = "inventory"
SERVER_PATH = Path(__file__).parent / "mcp_server.py"


class InventoryServer(NamedTuple):
    tools: list[BaseTool]
    safety_rules: str
    answer_template: str


@asynccontextmanager
async def connect_inventory_server() -> AsyncIterator[InventoryServer]:
    client = MultiServerMCPClient({
        SERVER_NAME: {"command": sys.executable, "args": [str(SERVER_PATH)], "transport": "stdio"},
    })
    # Одна сесія на весь час роботи: інакше кожен виклик піднімав би новий процес зі скинутим інвентарем.
    async with client.session(SERVER_NAME) as session:
        rules = await session.read_resource("safety://rules")
        template = await session.get_prompt("project_answer", {"style": "short"})
        yield InventoryServer(
            tools=await load_mcp_tools(session),
            safety_rules=rules.contents[0].text,
            answer_template=template.messages[0].content.text,
        )
