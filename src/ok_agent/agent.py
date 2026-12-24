import textwrap
import time
from collections.abc import Generator
from dataclasses import dataclass
from datetime import timedelta
from logging import getLogger
from pathlib import Path
from typing import Any

import ok_agent.llama_cpp.types as lt
from ok_agent.llama_cpp.completions import (
    CompletionError,
    NoFinishReasonError,
    create_chat_completion,
)
from ok_agent.llama_cpp.tools import (
    tool_to_function_tool,
)
from ok_agent.llama_cpp.types import MessageToolCallChunk, ToolMessage
from ok_agent.session import (
    Session,
    save_messages,
)
from ok_agent.skills import SkillMetadata, skills_to_xml
from ok_agent.tools import (
    ToolDisplayState,
    ToolDisplayStates,
    ToolRegistry,
    format_tool_call,
)
from ok_agent.tools.display import display_tool_result
from ok_agent.utils import (
    create_tool_message,
    display_text,
    get_token_stats,
    number_to_human_readable,
)

logger = getLogger(__name__)


class AgentError(Exception):
    """Common base class for all agent exceptions."""


class ModelNoneError(AgentError):
    """Raised when model is None."""


class NoResponseError(AgentError):
    """Raised when the agent fails to produce a content response."""


class LimitError(AgentError):
    """Base class for agent limit errors."""


class TokenLimitError(LimitError):
    """Raised when the finish reason is length."""


class TurnLimitError(LimitError):
    """Raised when the maximum number of turns are exceeded.

    Attributes:
        turn: Number of turns completed.
        turn_limit: Maximum number of turns allowed.

    """

    def __init__(
        self,
        turn: int,
        turn_limit: int,
    ):
        self.turn = turn
        self.turn_limit = turn_limit

        super().__init__(
            f'Turn limit reached: {self.turn}/{self.turn_limit}',
        )


@dataclass(slots=True)
class AgentRun:
    model: str
    message: str | None = None
    tool_call_count: int = 0
    turn_count: int = 0
    output_tokens: int = 0
    duration: timedelta = timedelta()

    def display_summary(self):
        output = number_to_human_readable(self.output_tokens)
        turn_text = '1 turn' if self.turn_count == 1 else f'{self.turn_count} turns'
        additional_info = [f'{output} output tokens', turn_text]
        text = f'Ran for {self.duration}'

        if self.tool_call_count == 1:
            additional_info.append('1 tool call')
        elif self.tool_call_count > 1:
            additional_info.append(f'{self.tool_call_count} tool calls')

        display_text(f'{text} ({", ".join(additional_info)})', style='DIM')


@dataclass(slots=False, frozen=True)
class ModelResponse:
    id: str
    message: lt.AssistantMessage
    finish_reason: lt.FinishReason
    model: str
    created: int
    finished: int
    timings: lt.CompletionTimings | None = None


def get_system_prompt(
    skills: list[SkillMetadata] | None = None,
    additional_instructions: str | None = None,
) -> lt.SystemMessage:
    system_message: lt.Content = []

    agents = Path('AGENTS.md')
    if agents.exists():
        try:
            content = agents.read_text(encoding='utf-8')
            system_message.append({'type': 'text', 'text': content})
        except (OSError, ValueError):
            logger.exception('Error in reading AGENTS.md file')

    if skills and (formatted_skills := skills_to_xml(skills)):
        system_message.append({'type': 'text', 'text': formatted_skills})

    if additional_instructions:
        system_message.append({'type': 'text', 'text': additional_instructions})

    system_message.append(
        {
            'type': 'text',
            'text': textwrap.dedent(f"""\
                You are a helpful coding agent.

                cwd: "{Path.cwd()}"
                """),
        },
    )

    return {'role': 'system', 'content': system_message}


def _remove_reasoning(assistant_message: lt.AssistantMessage) -> lt.AssistantMessage:
    """Returns assistant message with reasoning_content removed."""
    message: lt.AssistantMessage = {**assistant_message}
    message.pop('reasoning_content', None)
    return message


def clear_reasoning(messages: list[lt.Message]) -> list[lt.Message]:
    """Returns message history with reasoning_content removed.

    Args:
        messages: Message history.

    """
    return [
        _remove_reasoning(message) if lt.is_assistant_message(message) else message
        for message in messages
    ]


def _complete_tool_messages(messages: list[lt.Message]) -> list[lt.Message]:
    """Return messages with a reply for each missing tool result."""
    completed: list[lt.Message] = []
    pending: dict[str, lt.ToolMessage] = {}

    for message in messages:
        if message['role'] == 'tool':
            pending.pop(message['tool_call_id'], None)
        else:
            completed.extend(pending.values())
            pending.clear()
            if lt.is_assistant_message(message):
                for call in message.get('tool_calls', []):
                    call_id = call['id']
                    pending[call_id] = {
                        'role': 'tool',
                        'tool_call_id': call_id,
                        'content': 'aborted',
                    }
        completed.append(message)

    completed.extend(pending.values())
    return completed


def _parse_tool_call_delta(
    tool_calls: list[lt.MessageToolCallChunk],
    tool_call_map: dict[int, lt.MessageToolCallChunk],
    display_states: ToolDisplayStates,
    tool_registry: ToolRegistry,
    display_tool_call_id: bool,
) -> None:
    for tool_call in tool_calls:
        index = tool_call['index']

        function = tool_call.get('function')
        id = tool_call.get('id')
        tool_type = tool_call.get('type')

        if index not in tool_call_map:
            tool_call_map[index] = {
                'index': index,
                'function': {'name': '', 'arguments': ''},
            }

        if index not in display_states:
            display_states[index] = ToolDisplayState({})

        partial_call = tool_call_map[index]

        if id is not None:
            partial_call['id'] = id

        if tool_type is not None:
            partial_call['type'] = tool_type

        if function is not None:
            name = function.get('name')
            arguments = function.get('arguments')

            if name is not None and not partial_call['function']['name']:
                partial_call['function']['name'] = name

            if arguments is not None:
                partial_call['function']['arguments'] += arguments

                if text := format_tool_call(
                    argument_chunk=arguments,
                    tool_call=tool_call_map[index],
                    state=display_states[index],
                    tool_registry=tool_registry,
                    include_tool_call_id=display_tool_call_id,
                ):
                    display_text(text, end='')


def _collect_tool_calls(tool_call_map: dict[int, MessageToolCallChunk]):
    try:
        return [
            {
                'id': chunk['id'],
                'type': chunk['type'],
                'function': {
                    'name': chunk['function']['name'],
                    'arguments': chunk['function']['arguments'],
                },
            }
            for _, chunk in sorted(tool_call_map.items())
        ]
    except KeyError as e:
        raise CompletionError(f'tool call missing required field: {e}') from e


def _handle_completion_chunks(
    chunks: Generator[lt.ChatCompletionChunk],
    display_tool_call_id: bool,
    tool_registry: ToolRegistry | None = None,
) -> ModelResponse:
    finish_reason: lt.FinishReason | None = None
    model: str | None = None
    completion_id: str | None = None
    timings: lt.CompletionTimings | None = None
    created_at = 0
    finished_at = 0

    reasoning_parts: list[str] = []
    content_parts: list[str] = []

    reasoning_complete = False
    content_complete = False

    tool_call_map: dict[int, lt.MessageToolCallChunk] = {}
    tool_display_states: ToolDisplayStates = {}

    assistant_message: lt.AssistantMessage = {'role': 'assistant'}

    for chunk in chunks:
        choices = chunk['choices']
        if not created_at:
            created_at = chunk['created']

        if completion_id is None and 'id' in chunk:
            completion_id = chunk['id']

        if model is None and 'model' in chunk:
            model = chunk['model']

        if chunk_timings := chunk.get('timings'):
            timings = chunk_timings

        if not choices:
            continue

        choice = choices[0]

        if stop_reason := choice.get('finish_reason'):
            finish_reason = stop_reason
            finished_at = chunk['created']

        delta = choice['delta']

        reasoning_delta = delta.get('reasoning_content')
        content_delta = delta.get('content')

        if reasoning_delta is not None:
            display_text(reasoning_delta, style='DIM', end='')
            reasoning_parts.append(reasoning_delta)
        elif not reasoning_complete and reasoning_parts:
            display_text()
            reasoning_complete = True

        if content_delta is not None:
            display_text(content_delta, end='')
            content_parts.append(content_delta)
        elif not content_complete and content_parts:
            display_text()
            content_complete = True

        if 'tool_calls' in delta:
            if tool_registry is None:
                raise CompletionError('Unexpected tool call')

            _parse_tool_call_delta(
                tool_calls=delta['tool_calls'],
                tool_call_map=tool_call_map,
                display_states=tool_display_states,
                tool_registry=tool_registry,
                display_tool_call_id=display_tool_call_id,
            )

    display_text()

    if finish_reason is None:
        raise NoFinishReasonError('finish_reason missing')

    if reasoning_parts:
        assistant_message['reasoning_content'] = ''.join(reasoning_parts)

    if content_parts:
        assistant_message['content'] = ''.join(content_parts)

    if tool_call_map:
        assistant_message['tool_calls'] = _collect_tool_calls(tool_call_map)

    if model is None:
        raise CompletionError("field 'model' is missing")

    if completion_id is None:
        raise CompletionError("field 'id' is missing")

    return ModelResponse(
        id=completion_id,
        message=assistant_message,
        finish_reason=finish_reason,
        model=model,
        created=created_at,
        finished=finished_at,
        timings=timings,
    )


def run_agent(
    llama_server_url: str,
    api_key: str,
    session: Session,
    preserve_reasoning: bool,
    show_tool_result: bool,
    response_format: dict[str, Any] | None = None,
    query: str | None = None,
    max_turns: int = 15,
) -> AgentRun:
    """Run the agent and save messages to the session history.

    Args:
        llama_server_url: OpenAI compatible API endpoint.
        api_key: API key.
        session: Session providing the model, history, and tool registry.
        preserve_reasoning: Whether to include prior reasoning in model requests.
        show_tool_result: Whether to display tool call IDs and results.
        response_format: JSON schema for model output.
        query: User message to send.
        max_turns: The maximum number of turns.

    Returns:
        AgentRun with agent's final response and statistics

    Raises:
        ModelNoneError: Raised if the session model is not set.
        CompletionError: If the server reports an error, the request times out,
            or the response is malformed or contains unexpected tool calls.
        NoResponseError: if agent did not produce a response.
        TurnLimitError: if the maximum number of turns are exceeded.
        TokenLimitError: if the maximum token limit is reached.
        URLError: If the connection to the server fails.

    """
    if session.model is None:
        raise ModelNoneError('Model is None')

    start = time.monotonic()
    run = AgentRun(model=session.model.id)

    function_tools = None

    if session.tool_registry is not None:
        function_tools = [
            tool_to_function_tool(tool) for tool in session.tool_registry.tools
        ]

    if query:
        session.messages.append({'role': 'user', 'content': query})
        save_messages(session)

    kwargs = {
        'preserve_thinking': preserve_reasoning,
    }

    messages = session.messages.copy()

    if not preserve_reasoning:
        messages = clear_reasoning(messages)

    while run.turn_count < max_turns:
        run.turn_count += 1
        try:
            completion_chunks = create_chat_completion(
                llama_server_url=llama_server_url,
                api_key=api_key,
                model=session.model.id,
                messages=_complete_tool_messages(messages),
                tools=function_tools,
                response_format=response_format,
                chat_template_kwargs=kwargs,
            )

            response = _handle_completion_chunks(
                chunks=completion_chunks,
                display_tool_call_id=show_tool_result,
                tool_registry=session.tool_registry,
            )
        except NoFinishReasonError as e:
            raise CompletionError('Missing finish_reason') from e

        assistant_response = response.message

        if token_stats := get_token_stats(response.timings):
            session.total_tokens = token_stats.total_tokens
            run.output_tokens += token_stats.output_tokens

        # Store content response for returning as the final response
        if 'content' in assistant_response:
            run.message = assistant_response['content']

        if response.finish_reason == 'stop':
            if 'content' not in assistant_response:
                raise CompletionError('missing content')

            session.messages.append(response.message)
            save_messages(session)
            break

        elif response.finish_reason == 'tool_calls':
            if 'tool_calls' not in assistant_response:
                raise CompletionError('missing tool_calls')

            if session.tool_registry is None:
                logger.error('Model returned tool calls but no tool registry available')
                raise CompletionError('Unexpected tool call')

            tool_calls = assistant_response['tool_calls']
            run.tool_call_count += len(tool_calls)

            session.messages.append(response.message)
            tool_messages: list[ToolMessage] = []

            try:
                save_messages(session)

                for tool_call in tool_calls:
                    tool_messages.append(
                        create_tool_message(
                            tool_call=tool_call,
                            content=session.tool_registry.execute_tool(tool_call),
                        )
                    )
            except KeyboardInterrupt:
                tool_messages.extend(
                    create_tool_message(
                        tool_call=tool_call,
                        content='aborted',
                    )
                    for tool_call in tool_calls[len(tool_messages) :]
                )
                raise
            finally:
                session.messages.extend(tool_messages)
                save_messages(session)

            messages.append(
                assistant_response
                if preserve_reasoning
                else _remove_reasoning(assistant_response)
            )
            messages.extend(tool_messages)

            if show_tool_result:
                display_tool_result(tool_messages)

        elif response.finish_reason == 'length':
            raise TokenLimitError(
                'Maximum token limit reached',
            )
        else:
            message = f'Unexpected finish_reason: {response.finish_reason}'
            logger.warning(message)
            display_text(message, style='ERROR')
            raise CompletionError(message)
    else:
        raise TurnLimitError(
            turn=run.turn_count,
            turn_limit=max_turns,
        )

    if run.message is None:
        raise NoResponseError('Model failed to produce a response')

    run.duration = timedelta(seconds=int(time.monotonic() - start))

    return run
