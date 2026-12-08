import sys
import time
from logging import getLogger
from typing import Literal, NamedTuple
from uuid import uuid4

from ok_agent.ansi_sequences import (
    BOLD,
    BRIGHT_BLUE,
    BRIGHT_CYAN,
    BRIGHT_GRAY,
    BRIGHT_GREEN,
    BRIGHT_RED,
    BRIGHT_YELLOW,
    RESET,
)
from ok_agent.llama_cpp.types import Content, MessageToolCall
from ok_agent.types import (
    AgentMessage,
    ModelResponse,
    ToolResult,
    ToolStatus,
    UserMessage,
)

logger = getLogger(__name__)

type Style = Literal[
    'ERROR',
    'OK',
    'WARNING',
    'DIM',
    'PRIMARY',
    'SECONDARY',
]


class TokenStatistics(NamedTuple):
    """Model response token statistics.

    Attributes:
        output_tokens: Number of tokens generated.
        total_tokens: Total number of tokens in the message history.
    """

    output_tokens: int
    total_tokens: int


def format_text(
    text: str = '',
    style: Style | None = None,
    bold: bool = False,
) -> str:
    """Returns text formatted with ANSI escape sequences."""
    if not sys.stdout.isatty():
        return text

    if bold:
        text = f'{BOLD}{text}{RESET}'

    if not style:
        return text

    match style:
        case 'DIM':
            text = f'{BRIGHT_GRAY}{text}{RESET}'
        case 'ERROR':
            text = f'{BRIGHT_RED}{text}{RESET}'
        case 'OK':
            text = f'{BRIGHT_GREEN}{text}{RESET}'
        case 'WARNING':
            text = f'{BRIGHT_YELLOW}{text}{RESET}'
        case 'PRIMARY':
            text = f'{BRIGHT_BLUE}{text}{RESET}'
        case 'SECONDARY':
            text = f'{BRIGHT_CYAN}{text}{RESET}'

    return text


def display_text(
    text: str = '',
    style: Style | None = None,
    bold: bool = False,
    end: str = '\n',
) -> None:
    """Displays text formatted with ANSI escape sequences."""
    if end:
        text = f'{text}{end}'

    if style or bold:
        text = format_text(text, style, bold)

    sys.stdout.write(text)
    sys.stdout.flush()


def content_to_text(content: Content) -> str:
    """Returns a string combining the text parts."""
    if isinstance(content, list):
        return ''.join(part['text'] for part in content if part['type'] == 'text')

    return content


def create_tool_response(
    tool_call: MessageToolCall,
    content: str,
    status: ToolStatus,
    duration: float = 0.0,
) -> ToolResult:
    return {
        'type': 'tool_result',
        'message': {
            'role': 'tool',
            'tool_call_id': tool_call['id'],
            'content': content,
        },
        'metadata': {'duration': duration, 'status': status},
    }


def create_user_message(content: str) -> UserMessage:
    return {
        'type': 'user_message',
        'message': {'role': 'user', 'content': content},
        'metadata': {'sender': 'human'},
    }


def model_response_to_agent_message(response: ModelResponse) -> AgentMessage:
    agent_message: AgentMessage = {
        'type': 'agent_message',
        'message': response.message,
        'metadata': {
            'finish_reason': response.finish_reason,
            'model': response.model,
            'created': response.created,
            'finished': response.finished,
        },
    }
    if response.timings:
        agent_message['metadata']['timings'] = response.timings

    if response.usage:
        agent_message['metadata']['usage'] = response.usage

    return agent_message


def get_token_stats(response: ModelResponse) -> TokenStatistics | None:
    if response.usage:
        return TokenStatistics(
            output_tokens=response.usage['completion_tokens'],
            total_tokens=response.usage['total_tokens'],
        )
    if response.timings:
        output_tokens = response.timings['predicted_n']
        total_tokens = (
            response.timings['prompt_n'] + response.timings['cache_n'] + output_tokens
        )
        return TokenStatistics(
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )

    return None


def delete_line():
    display_text('\033[2K', end='')
    display_text('\033[G', end='')


def unix_timestamp() -> int:
    return int(time.time())


def generate_uuid() -> str:
    return str(uuid4())


def number_to_human_readable(number: float, precision: int = 2) -> str:
    kilo = 1000
    million = 1000000

    if number >= million:
        return f'{round(number / million, precision)}M'
    elif number >= kilo:
        return f'{round(number / kilo, precision)}K'

    return str(number)
