import json
import time
from logging import getLogger

from ok_agent.llama_cpp.types import MessageToolCall
from ok_agent.tools.types import Tool
from ok_agent.types import ToolResult, ToolStatus
from ok_agent.utils import create_tool_response
from ok_agent.validator import validate_object as validate_tool
from ok_agent.validator.validator import ValidationError

logger = getLogger(__name__)


class ToolNotFoundError(Exception):
    def __init__(self, name):
        self.name = name

        super().__init__(f"Tool not found: '{self.name}'")


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self._tools = {tool.name: tool for tool in tools}

    @property
    def tools(self) -> list[Tool]:
        """List of available Tool objects."""
        return list(self._tools.values())

    def execute_tool(self, tool_call: MessageToolCall) -> ToolResult:
        def fail(message: str, duration: float = 0.0) -> ToolResult:
            return create_tool_response(tool_call, message, ToolStatus.FAIL, duration)

        function = tool_call['function']
        name = function['name']
        tool = self._tools.get(name)
        if tool is None:
            message = f"tool: '{name}' not found"
            logger.error(message)
            return fail(message)

        try:
            args = json.loads(function['arguments'])
            validate_tool(args, tool.parameters)
        except json.JSONDecodeError as e:
            logger.exception('JSON decode error')
            return fail(f'Invalid arguments JSON: {e}')
        except ValidationError as e:
            return fail(str(e))

        start = time.perf_counter()
        try:
            content = tool.function(**args)
        except Exception as e:  # noqa: BLE001
            duration = time.perf_counter() - start
            return fail(f'Tool call failed: {type(e).__name__}: {e}', duration)

        duration = time.perf_counter() - start
        return create_tool_response(tool_call, content, ToolStatus.SUCCESS, duration)

    def get_tool(self, name: str) -> Tool:
        """Returns Tool object with the given name.

        Args:
            name: Name of the tool.

        Raises:
            ToolNotFoundError: If the tool is not found.

        """
        tool = self._tools.get(name)

        if tool is None:
            raise ToolNotFoundError(name=name)

        return tool

    def get_tools(self) -> list[str]:
        """Returns a list of available tool names."""
        return list(self._tools)
