"""Тести MCP-сервера. Запуск: python -m pytest test_mcp_server.py -v"""
import json
from copy import deepcopy

import pytest
from mcp.server.fastmcp.exceptions import ToolError

import mcp_server
from mcp_server import mcp

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def isolated_inventory(monkeypatch):
    monkeypatch.setattr(mcp_server, "inventory", deepcopy(mcp_server.inventory))


async def call_tool(tool_name: str, **args) -> dict:
    [content] = await mcp.call_tool(tool_name, args)
    return json.loads(content.text)


async def test_all_tools_are_registered_with_descriptions():
    tools = {tool.name: tool.description for tool in await mcp.list_tools()}
    assert set(tools) == {"search_inventory", "add_item", "update_quantity", "delete_item", "get_contractor"}
    assert all(tools.values())


async def test_search_finds_items_by_part_of_name():
    items = (await call_tool("search_inventory", query="саморіз"))["items"]
    assert [item["quantity"] for item in items] == [30, 20]


async def test_search_returns_empty_list_for_unknown_item():
    assert (await call_tool("search_inventory", query="бетономішалка"))["items"] == []


async def test_added_item_can_be_found():
    await call_tool("add_item", name="Перфоратор", category="tools", quantity=1)
    assert len((await call_tool("search_inventory", query="перфоратор"))["items"]) == 1


async def test_duplicate_item_is_rejected():
    with pytest.raises(ToolError, match="вже існує"):
        await call_tool("add_item", name="молоток", category="tools", quantity=1)


@pytest.mark.parametrize("quantity", [0, -5])
async def test_non_positive_quantity_is_rejected(quantity):
    with pytest.raises(ToolError):
        await call_tool("update_quantity", name="Гайка M6", quantity=quantity)


async def test_quantity_is_updated():
    assert (await call_tool("update_quantity", name="Гайка M6", quantity=5))["updated"]["quantity"] == 5


async def test_deleted_item_disappears():
    await call_tool("delete_item", name="Молоток")
    assert (await call_tool("search_inventory", query="молоток"))["items"] == []


async def test_deleting_unknown_item_returns_error():
    with pytest.raises(ToolError, match="не знайдено"):
        await call_tool("delete_item", name="Лазерний рівень")


async def test_contractor_is_found_by_specialty():
    assert (await call_tool("get_contractor", specialty="Електрик"))["email"] == "electric@example.com"


async def test_resource_contains_safety_rules():
    assert [str(resource.uri) for resource in await mcp.list_resources()] == ["safety://rules"]
    contents = await mcp.read_resource("safety://rules")
    assert "окуляри" in contents[0].content


async def test_prompt_depends_on_style():
    assert [prompt.name for prompt in await mcp.list_prompts()] == ["project_answer"]
    result = await mcp.get_prompt("project_answer", {"style": "detailed"})
    assert "розгорнуту" in result.messages[0].content.text
