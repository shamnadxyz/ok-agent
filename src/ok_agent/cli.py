import argparse
import atexit
import logging
import sqlite3
import termios
import textwrap
from pathlib import Path
from urllib.error import URLError

from ok_agent.agent import LimitError, NoResponseError, get_system_prompt, run_agent
from ok_agent.commands import handle_commands
from ok_agent.config import Config, ConfigError, get_config
from ok_agent.db import init_db
from ok_agent.llama_cpp.completions import CompletionError
from ok_agent.llama_cpp.models import ModelsFetchError, get_loaded_models
from ok_agent.llama_cpp.types import Model
from ok_agent.loggers import setup_logging
from ok_agent.session import (
    Session,
    SessionError,
    create_session,
    display_session_info,
    find_session,
    find_sessions,
    get_previous_session,
    session_history_to_messages,
    set_model,
    update_title,
)
from ok_agent.skills import get_skills
from ok_agent.temporary import temporary
from ok_agent.tools import (
    ToolNotFoundError,
    ToolRegistry,
)
from ok_agent.tools.edit_tool import edit_tool
from ok_agent.tools.read_tool import read_tool
from ok_agent.tools.shell_tool import shell_tool
from ok_agent.tools.write_tool import write_tool
from ok_agent.tui import (
    disable_input,
    init_readline,
    replay_history,
)
from ok_agent.utils import display_text

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog='ok-agent', description='A minimal coding agent'
    )

    parser.add_argument('-m', '--model', metavar='MODEL_ID')
    parser.add_argument('--llama-server-url')
    parser.add_argument(
        '--preserve-reasoning',
        action='store_true',
        help='Include reasoning in requests',
    )
    parser.add_argument('--api-key')
    parser.add_argument('-l', '--list-tools', action='store_true')
    parser.add_argument(
        '-T',
        '--tools',
        help="Tools to enable (eg: 'read,shell')",
    )

    parser.add_argument(
        '-t',
        '--max-turns',
        help='Maximum number of agent turns',
        type=int,
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        '-r',
        '--resume',
        nargs='?',
        const='previous',
        type=str,
        metavar='SESSION_ID',
    )

    group.add_argument(
        '-L',
        '--list-history',
        help='List history with session_id and the title.',
        nargs='?',
        const='cwd',
        choices=['all', 'cwd'],
    )

    return parser.parse_args()


def apply_cli_overrides(config: Config, args: argparse.Namespace) -> None:
    if args.llama_server_url is not None:
        config.llama_server_url = args.llama_server_url

    if args.api_key is not None:
        config.api_key = args.api_key

    if args.preserve_reasoning:
        config.preserve_reasoning = args.preserve_reasoning

    if args.max_turns is not None:
        if args.max_turns <= 0:
            message = f"Ignoring max_turns: '{args.max_turns}'. max_turns must be a positive number."
            logger.warning(message)
            display_text(message, style='WARNING')
        else:
            config.max_turns = args.max_turns


def get_model(session: Session, model: str) -> Model:
    if session.loaded_models is None:
        display_text(f"failed to set model '{model}': model list empty", style='ERROR')
        raise SystemExit(1)

    if model not in session.loaded_models:
        display_text(f"failed to set model '{model}': model not found", style='ERROR')
        raise SystemExit(1)

    return session.loaded_models[model]


def repl(
    session: Session,
    config: Config,
):
    init_readline(session, config)

    if not session.history:
        session.history.append(get_system_prompt(session.skills))

    while True:
        display_text()
        display_session_info(session)
        query = input(config.prompt).strip()

        if query.lower() == 'exit':
            raise SystemExit()

        if query == '':
            continue

        if query.startswith('/'):
            invoke_agent, query = handle_commands(
                query=query, session=session, config=config
            )
            if not invoke_agent:
                continue

        if session.model is None:
            display_text('Please select a model with /model command', 'WARNING')
            continue

        if session.title is None and query is not None:
            session.title = query
            try:
                update_title(session.connection, session.id, session.title)
            except SessionError as e:
                display_text(str(e), style='ERROR')

        try:
            with disable_input():
                run_agent(
                    query=query,
                    llama_server_url=config.llama_server_url,
                    session=session,
                    api_key=config.api_key,
                    max_turns=config.max_turns,
                    preserve_reasoning=config.preserve_reasoning,
                    show_tool_result=config.show_tool_result,
                )

        except (LimitError, NoResponseError, CompletionError, URLError) as e:
            logger.error(e)
            display_text(str(e), 'ERROR')
        except KeyboardInterrupt:
            display_text('\nAgent Interrupted')
            continue


def app():
    args = parse_args()

    try:
        config = get_config()
    except ConfigError as e:
        display_text(str(e), 'ERROR')
        raise SystemExit(1)

    setup_logging(
        directory=config.log_directory,
        filename=config.log_filename,
        max_bytes=config.log_max_bytes,
        backup_count=config.log_backup_count,
        log_level=config.log_level,
    )

    if config.log_disable:
        logging.disable(logging.CRITICAL)

    apply_cli_overrides(config, args)

    tool_registry = ToolRegistry(
        [
            read_tool,
            write_tool,
            edit_tool,
            shell_tool,
        ]
    )

    if args.tools:
        tools = [tool.strip() for tool in args.tools.split(',')]
        try:
            tool_registry = ToolRegistry(
                [tool_registry.get_tool(tool) for tool in tools]
            )
        except ToolNotFoundError as e:
            logger.error(e)
            display_text(str(e), 'ERROR')
            raise SystemExit(1)

    if args.list_tools:
        display_text('\n'.join(tool_registry.get_tools()))
        return

    connection = init_db()

    if args.list_history:
        try:
            session_entries = find_sessions(connection, find_in=args.list_history)
        except sqlite3.Error as e:
            logger.exception('Failed list history')
            display_text(str(e), style='ERROR')
            raise SystemExit(1)

        session_entries = [
            entry for entry in session_entries if entry.title is not None
        ]

        if not session_entries:
            display_text('No sessions found')
            raise SystemExit(1)

        for entry in session_entries:
            short_prompt = textwrap.shorten(entry.title, width=79, placeholder='...')
            display_text(f'{entry.id}: {short_prompt}')
        return

    session = None

    if args.resume is not None:
        try:
            if args.resume == 'previous':
                session = get_previous_session(connection)
            else:
                session = find_session(connection, args.resume)

            if session.model is None and config.model is not None:
                set_model(session, config.model)

        except (SessionError, sqlite3.Error) as e:
            logger.exception('failed to resume session')
            display_text(str(e), style='ERROR')
            raise SystemExit(1)

    if session is None:
        session = create_session(
            connection=connection,
            project=str(Path.cwd().resolve()),
            model=config.model,
            messages=[],
        )

    session.tool_registry = tool_registry
    session.skills = get_skills()
    session.connection = connection

    try:
        session.loaded_models = get_loaded_models(
            config.llama_server_url, config.api_key
        )
    except ModelsFetchError as e:
        display_text(f'failed to fetch models: {e}', style='ERROR')

    if args.model and (session.model is None or args.model != session.model['id']):
        model = get_model(session, args.model)
        try:
            set_model(session, model)
        except SessionError as e:
            display_text(str(e), style='ERROR')

    display_text('Ok Agent', bold=True)

    if len(session.history) > 1:
        replay_history(
            session_history_to_messages(session.history),
            tool_registry,
            config,
        )

    atexit.register(temporary.remove_temp_files)
    try:
        repl(
            session=session,
            config=config,
        )
    except (EOFError, SystemExit, KeyboardInterrupt):
        display_text('\nExited')
    except termios.error as e:
        logger.exception('Termios error')
        display_text(str(e), style='ERROR')
        raise SystemExit(1)


if __name__ == '__main__':
    app()
