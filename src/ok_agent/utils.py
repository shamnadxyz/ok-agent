import json
import sys
import time
from logging import getLogger
from typing import Any, Literal, NamedTuple
from uuid import uuid4

import ok_agent.llama_cpp.types as lt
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

logger = getLogger(__name__)

type Style = Literal[
    'ERROR',
    'OK',
    'WARNING',
    'DIM',
    'PRIMARY',
    'SECONDARY',
]

COLORS: dict[Style, str] = {
    'DIM': BRIGHT_GRAY,
    'ERROR': BRIGHT_RED,
    'OK': BRIGHT_GREEN,
    'WARNING': BRIGHT_YELLOW,
    'PRIMARY': BRIGHT_BLUE,
    'SECONDARY': BRIGHT_CYAN,
}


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
    return f'{COLORS[style]}{text}{RESET}'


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


def content_to_text(content: lt.Content) -> str:
    """Returns a string combining the text parts."""
    if isinstance(content, list):
        return ''.join(part['text'] for part in content if part['type'] == 'text')

    return content


def create_tool_message(
    tool_call: lt.MessageToolCall,
    content: str,
) -> lt.ToolMessage:
    return {
        'role': 'tool',
        'tool_call_id': tool_call['id'],
        'content': content,
    }


def get_token_stats(timings: lt.CompletionTimings | None) -> TokenStatistics | None:
    if timings is None:
        return None

    output_tokens = timings['predicted_n']
    total_tokens = timings['prompt_n'] + timings['cache_n'] + output_tokens
    return TokenStatistics(
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def delete_line():
    if not sys.stdout.isatty():
        return
    sys.stdout.write('\033[2K\033[G')
    sys.stdout.flush()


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


def to_json(obj: Any) -> str:
    return json.dumps(
        obj,
        ensure_ascii=False,
        separators=(',', ':'),
        allow_nan=False,
    )
