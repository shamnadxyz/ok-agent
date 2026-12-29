import json
from collections.abc import Iterator

from ok_agent.llama_cpp.client import ModelEventsError
from ok_agent.llama_cpp.types import (
    MessageToolCall,
    MessageToolCallChunk,
    ModelSseEvent,
    ToolMessage,
)
from ok_agent.tools.registry import ToolNotFoundError, ToolRegistry
from ok_agent.tools.types import (
    ArgumentFormat,
    ArgumentState,
    FormatSpec,
    ToolDisplayState,
)
from ok_agent.tools.utils import rescue_partial_json
from ok_agent.utils import content_to_text, delete_line, display_text, format_text


def format_tool_call(
    argument_chunk: str,
    tool_call: MessageToolCallChunk | MessageToolCall,
    state: ToolDisplayState,
    tool_registry: ToolRegistry,
    include_tool_call_id: bool,
) -> str | None:
    """Format arguments for tool call as per the specification.

    Args:
        argument_chunk: Tool call argument chunk.
        tool_call: Message tool call.
        state: For tracking the progress of printed arguments.
        tool_registry: Registry of available tools.
        include_tool_call_id: Whether to set tool call id as the suffix.

    """
    if 'id' not in tool_call:
        return None

    function = tool_call['function']

    try:
        tool = tool_registry.get_tool(function['name'])
        format_spec = tool.format_spec
    except ToolNotFoundError:
        format_spec = None

    if format_spec is None:
        return argument_chunk

    return _format_tool_call(
        arguments=function['arguments'],
        tool_call_id=tool_call['id'],
        state=state,
        format_spec=format_spec,
        include_tool_call_id=include_tool_call_id,
    )


def _format_tool_call(
    arguments: str,
    tool_call_id: str,
    state: ToolDisplayState,
    format_spec: FormatSpec,
    include_tool_call_id: bool,
) -> str | None:
    result = rescue_partial_json(arguments, state.json_state)

    try:
        arguments = json.loads(result.json)
    except json.JSONDecodeError:
        return None

    if not isinstance(arguments, dict):
        return None

    text_parts: list[str] = []

    for name, value in arguments.items():
        if type(value) not in (str, int) and not result.is_complete:
            continue

        value = str(value)

        if name not in state.argument_states:
            state.argument_states[name] = ArgumentState()

        argument_state = state.argument_states[name]

        if argument_state.is_complete:
            continue

        if state.current_argument is None:
            state.current_argument = name

        if state.current_argument != name:
            prev_arg_state = state.argument_states[state.current_argument]
            prev_arg_state.is_complete = True
            prev_arg_spec = format_spec.arguments.get(
                state.current_argument, ArgumentFormat()
            )

            if prev_arg_spec.ensure_newline and not prev_arg_state.ends_with_newline:
                text_parts.append('\n')
                prev_arg_state.ends_with_newline = True

            state.current_argument = name

        if not state.initialized:
            if include_tool_call_id:
                text_parts.append(format_text(f'[{tool_call_id}]\n', style='SECONDARY'))

            text_parts.append(format_text(format_spec.prefix, style='PRIMARY'))
            state.initialized = True

        argument_length = len(value)
        argument_spec = format_spec.arguments.get(
            name, ArgumentFormat(prefix=f'{name}: ')
        )

        if not argument_state.initialized and argument_spec.prefix is not None:
            text_parts.append(argument_spec.prefix)
            argument_state.initialized = True

        if argument_length > argument_state.offset:
            part = value[argument_state.offset :]
            text_parts.append(format_text(part, style=argument_spec.style))

            argument_state.offset = argument_length
            argument_state.ends_with_newline = value.endswith('\n')

    if state.current_argument is not None and result.is_complete:
        last_state = state.argument_states[state.current_argument]
        last_spec = format_spec.arguments.get(state.current_argument, ArgumentFormat())

        if (
            not last_state.is_complete
            and last_spec.ensure_newline
            and not last_state.ends_with_newline
        ):
            text_parts.append('\n')
            last_state.ends_with_newline = True

        last_state.is_complete = True

    if text_parts:
        return ''.join(text_parts)

    return None


def display_tool_result(tool_results: list[ToolMessage]):
    show_id = len(tool_results) > 1
    for tool_result in tool_results:
        if show_id:
            display_text(f'[{tool_result["tool_call_id"]}]', style='SECONDARY')

        text = content_to_text(tool_result['content'])
        display_text(text)


def display_model_progress(events: Iterator[ModelSseEvent]):
    try:
        for event in events:
            if 'data' not in event:
                continue

            if event['event'] != 'status_change':
                continue

            data = event['data']
            status = data['status']

            if status == 'loaded':
                break

            if status == 'unloaded':
                exit_code = data.get('exit_code', 0)
                if exit_code != 0:
                    raise ModelEventsError(
                        f'Model failed to load (exit code: {exit_code})'
                    )
                break

            progress = data.get('progress')
            if not progress or 'value' not in progress:
                continue

            percent = round(progress['value'] * 100)
            delete_line()
            display_text(
                f'Loading {progress["current"]} {percent}%',
                end='',
            )
    finally:
        delete_line()
