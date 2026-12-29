import readline
import sys
import termios
from contextlib import contextmanager

from ok_agent.commands import Command
from ok_agent.config import Config
from ok_agent.llama_cpp.types import Message, ServerModelStatus
from ok_agent.session import Session
from ok_agent.tools import ToolDisplayState, ToolRegistry, format_tool_call
from ok_agent.tools.display import display_tool_result
from ok_agent.utils import content_to_text, display_text

MODEL_COMMAND_FILTERS: dict[str, tuple[ServerModelStatus | None, ...]] = {
    Command.LOAD_MODEL: ('unloaded',),
    Command.UNLOAD_MODEL: ('loaded',),
    Command.SELECT_MODEL: ('loaded', None),
}


@contextmanager
def disable_input():
    """Disable stdin echo and discard queued input on exit."""
    if not sys.stdin.isatty():
        yield
        return

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    new = old.copy()
    new[3] &= ~termios.ECHO

    termios.tcsetattr(fd, termios.TCSADRAIN, new)
    try:
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        termios.tcflush(fd, termios.TCIFLUSH)


def _init_completions(session: Session):
    commands = [command.value for command in Command]

    def complete(text: str, state: int) -> str | None:
        if not text:
            return None

        command = text.partition(' ')[0]
        allowed = MODEL_COMMAND_FILTERS.get(command)

        if allowed is not None:
            completions = [
                f'{command} {model.id}'
                for model in session.models or []
                if model.status in allowed
            ]
        else:
            completions = commands

        candidates = [item for item in completions if item.startswith(text)]
        return candidates[state] if state < len(candidates) else None

    readline.parse_and_bind('tab: complete')
    readline.set_completer(complete)
    readline.set_completer_delims('')


def replay_history(
    messages: list[Message],
    tool_registry: ToolRegistry,
    config: Config,
):
    for message in messages:
        match message['role']:
            case 'user':
                display_text(config.prompt, style='PRIMARY', end='')
                display_text(content_to_text(message['content']))

            case 'tool' if config.show_tool_result:
                display_tool_result([message])

            case 'assistant':
                if 'reasoning_content' in message:
                    display_text(message['reasoning_content'], style='DIM')

                if 'content' in message:
                    display_text(message['content'])

                for tool_call in message.get('tool_calls', []):
                    if formatted := format_tool_call(
                        argument_chunk=tool_call['function']['arguments'],
                        tool_call=tool_call,
                        state=ToolDisplayState({}),
                        tool_registry=tool_registry,
                        include_tool_call_id=config.show_tool_result,
                    ):
                        display_text(formatted, end='')


def init_readline(session: Session):
    if not sys.stdin.isatty():
        return

    readline.parse_and_bind(r'set completion-ignore-case on')
    readline.parse_and_bind(r'set enable-bracketed-paste on')

    readline.parse_and_bind(r'"\e[A": history-search-backward')
    readline.parse_and_bind(r'"\e[B": history-search-forward')

    readline.parse_and_bind(r'"\C-p": history-search-backward')
    readline.parse_and_bind(r'"\C-n": history-search-forward')

    _init_completions(session)
