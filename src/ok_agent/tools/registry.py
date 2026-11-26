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
        return [tool for tool in self._tools.values()]

    def execute_tool(self, tool_call: MessageToolCall) -> ToolResult:
        function = tool_call['function']
        name = function['name']
        arguments = function['arguments']
        tool = self._tools.get(name)

        if tool is None:
            err_msg = f"tool: '{name}' not found"
            logger.error(err_msg)
            return create_tool_response(
                tool_call=tool_call,
                content=err_msg,
                status=ToolStatus.FAIL,
            )

        try:
            args = json.loads(arguments)
        except json.JSONDecodeError as e:
            logger.exception('JSON decode error')
            err_msg = f'Invalid arguments JSON: {e}'
            return create_tool_response(
                tool_call=tool_call,
                content=err_msg,
                status=ToolStatus.FAIL,
            )

        try:
            validate_tool(args, tool.parameters)
        except ValidationError as e:
            return create_tool_response(
                tool_call=tool_call,
                content=str(e),
                status=ToolStatus.FAIL,
            )

        try:
            start_time = time.perf_counter()
            content = tool.function(**args)

        except TypeError as e:
            err_msg = f'Inappropriate argument type: {e}'
            return create_tool_response(
                tool_call=tool_call,
                content=err_msg,
                status=ToolStatus.FAIL,
            )

        except Exception as e:  # noqa: BLE001
            duration = time.perf_counter() - start_time
            err_msg = f'Tool call failed: {type(e).__name__}: {e}'
            return create_tool_response(
                tool_call=tool_call,
                content=err_msg,
                duration=duration,
                status=ToolStatus.FAIL,
            )

        duration = time.perf_counter() - start_time

        return create_tool_response(
            tool_call=tool_call,
            content=content,
            duration=duration,
            status=ToolStatus.SUCCESS,
        )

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
        return [tool for tool in self._tools]
