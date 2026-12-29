from typing import NamedTuple

from ok_agent.llama_cpp.types import FunctionTool
from ok_agent.tools.types import PartialJsonState, Tool


class PartialJsonResult(NamedTuple):
    json: str
    is_complete: bool


def rescue_partial_json(string: str, state: PartialJsonState) -> PartialJsonResult:
    """Scans through the JSON string and adds the missing closing delimiters.

    Args:
        string: Accumulated JSON string.
        state: Scanner state for this stream.

    Returns:
        A PartialJsonResult with the repaired JSON string and a flag indicating
        whether the input was structurally complete. For mismatched delimiters,
        returns the original string and False.

    """
    BRACES_OPEN = '{'
    BRACES_CLOSE = '}'
    BRACKET_OPEN = '['
    BRACKET_CLOSE = ']'
    QUOTE = '"'
    BACKSLASH = '\\'

    if state.invalid:
        return PartialJsonResult(string, is_complete=False)

    closing_delimiters = state.closing_delimiters
    for char in string[state.offset :]:
        if state.escape_next:
            state.escape_next = False
            continue

        if char == BACKSLASH:
            state.escape_next = True
            continue

        if char == QUOTE:
            state.in_string = not state.in_string
            continue

        if state.in_string:
            continue

        if char == BRACES_OPEN:
            closing_delimiters.append(BRACES_CLOSE)
        elif char == BRACKET_OPEN:
            closing_delimiters.append(BRACKET_CLOSE)
        elif char == BRACES_CLOSE:
            if not closing_delimiters or closing_delimiters[-1] != BRACES_CLOSE:
                state.invalid = True
                return PartialJsonResult(string, is_complete=False)
            closing_delimiters.pop()
        elif char == BRACKET_CLOSE:
            if not closing_delimiters or closing_delimiters[-1] != BRACKET_CLOSE:
                state.invalid = True
                return PartialJsonResult(string, is_complete=False)
            closing_delimiters.pop()

    state.offset = len(string)
    if not state.in_string and not closing_delimiters:
        return PartialJsonResult(string, is_complete=True)

    suffix = QUOTE if state.in_string else ''
    suffix += ''.join(reversed(closing_delimiters))
    return PartialJsonResult(string + suffix, is_complete=False)


def tool_to_function_tool(tool: Tool) -> FunctionTool:
    """Converts Tool object to OpenAI ChatCompletionFunctionTool."""
    function_tool: FunctionTool = {
        'type': 'function',
        'function': {
            'name': tool.name,
            'parameters': tool.parameters,
        },
    }

    if tool.description is not None:
        function_tool['function']['description'] = tool.description

    return function_tool
