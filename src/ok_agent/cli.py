import argparse
import atexit
import logging
import readline
import sqlite3
import termios
import textwrap
from contextlib import closing, suppress
from pathlib import Path
from typing import Literal
from urllib.error import URLError

from ok_agent.agent import LimitError, NoResponseError, get_system_prompt, run_agent
from ok_agent.commands import handle_commands
from ok_agent.config import Config, ConfigError, get_config
from ok_agent.constants import APP_DATA_DIR, DB_PATH
from ok_agent.db import connect_db
from ok_agent.llama_cpp.client import (
    CompletionError,
    LlamaClient,
    ModelsFetchError,
)
from ok_agent.llama_cpp.types import Model
from ok_agent.loggers import setup_logging
from ok_agent.session import (
    Session,
    SessionError,
    display_session_info,
    find_session,
    find_sessions,
    get_input_history,
    get_previous_session,
    save_input,
)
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
    parser = argparse.ArgumentParser(prog='ok', description='A minimal coding agent')

    parser.add_argument('-m', '--model', metavar='MODEL_ID')
    parser.add_argument('--llama-server-url')
    parser.add_argument(
        '--preserve-reasoning',
        action=argparse.BooleanOptionalAction,
        help='preserve reasoning trace in the full history',
    )
    parser.add_argument('--api-key')
    parser.add_argument('-l', '--list-tools', action='store_true')
    parser.add_argument(
        '-T',
        '--tools',
        help="tools to enable (eg: 'read,shell')",
    )

    parser.add_argument(
        '-t',
        '--max-turns',
        help='maximum number of agent turns',
        type=int,
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        '-r',
        '--resume',
        nargs='?',
        const='previous',
        metavar='SESSION_ID',
    )

    group.add_argument(
        '-L',
        '--list-history',
        help='list history with session_id and the title.',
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

    if args.preserve_reasoning is not None:
        config.preserve_reasoning = args.preserve_reasoning

    if args.max_turns is not None:
        if args.max_turns <= 0:
            message = f"Ignoring max_turns: '{args.max_turns}'. max_turns must be a positive number."
            logger.warning(message)
            display_text(message, style='WARNING')
        else:
            config.max_turns = args.max_turns


def repl(
    llama: LlamaClient,
    session: Session,
    config: Config,
):
    init_readline(session)

    if not session.messages:
        session.messages.append(get_system_prompt())

    while True:
        display_text()
        display_session_info(session)
        try:
            query = input(config.prompt).strip()

            if not query:
                continue

            if query.lower() == 'exit':
                return

            save_input(session, user_input=query)

            if query.startswith('/'):
                invoke_agent, query = handle_commands(
                    llama=llama, query=query, session=session
                )
                if not invoke_agent:
                    continue
        except KeyboardInterrupt:
            continue

        if session.model is None:
            display_text('Please select a model with /model command', 'WARNING')
            continue

        if session.title is None and query is not None:
            session.title = query

        try:
            with disable_input():
                agent_run = run_agent(
                    llama=llama,
                    query=query,
                    session=session,
                    max_turns=config.max_turns,
                    preserve_reasoning=config.preserve_reasoning,
                    show_tool_result=config.show_tool_result,
                )

                agent_run.display_summary()

        except (
            LimitError,
            NoResponseError,
            CompletionError,
            URLError,
            ConnectionError,
        ) as e:
            logger.error(e)
            display_text(str(e), 'ERROR')
        except KeyboardInterrupt:
            display_text('\nAgent Interrupted')


def build_tool_registry(tools: str | None = None) -> ToolRegistry:
    registry = ToolRegistry(
        [
            read_tool,
            write_tool,
            edit_tool,
            shell_tool,
        ]
    )

    if tools is None:
        return registry

    tool_names = [name for tool in tools.split(',') if (name := tool.strip())]
    try:
        selected = [registry.get_tool(name) for name in tool_names]
    except ToolNotFoundError as e:
        display_text(str(e), 'ERROR')
        raise SystemExit(1)

    return ToolRegistry(selected)


def list_history(
    connection: sqlite3.Connection, find_in: Literal['all', 'cwd']
) -> None:
    try:
        entries = find_sessions(connection, find_in=find_in)
    except sqlite3.Error as e:
        logger.exception('Failed to list history')
        display_text(str(e), style='ERROR')
        raise SystemExit(1)

    if not entries:
        display_text('No sessions found')
        return

    for entry in entries:
        title = textwrap.shorten(entry.title, width=79, placeholder='...')
        display_text(f'{entry.id}: {title}')


def init_session(
    connection: sqlite3.Connection, resume: str | None, model: Model | None
) -> Session:
    if resume is None:
        return Session(
            connection=connection,
            project=str(Path.cwd().resolve()),
            model=model,
        )

    try:
        if resume == 'previous':
            session = get_previous_session(connection)
        else:
            session = find_session(connection, resume)

        for entry in get_input_history(connection, session.id):
            readline.add_history(entry)
    except (SessionError, sqlite3.Error) as e:
        logger.exception('Failed to resume session')
        display_text(str(e), style='ERROR')
        raise SystemExit(1)

    return session


def app():
    args = parse_args()

    tool_registry = build_tool_registry(args.tools)

    if args.list_tools:
        display_text('\n'.join(tool_registry.get_tools()))
        return

    try:
        config = get_config()
    except ConfigError as e:
        display_text(str(e), 'ERROR')
        raise SystemExit(1)

    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if config.log_disable:
        logging.disable(logging.CRITICAL)
    else:
        setup_logging(
            directory=config.log_directory,
            filename=config.log_filename,
            max_bytes=config.log_max_bytes,
            backup_count=config.log_backup_count,
            log_level=config.log_level,
        )

    apply_cli_overrides(config, args)

    try:
        connection = connect_db(DB_PATH)
    except sqlite3.Error as e:
        logger.exception('Failed to initialize database')
        display_text(f'Failed to initialize database: {e}', style='ERROR')
        raise SystemExit(1)

    with closing(connection):
        if args.list_history:
            list_history(connection, args.list_history)
            return

        session = init_session(connection, args.resume, config.model)
        session.tool_registry = tool_registry
        if args.model:
            session.model = Model(id=args.model)

        llama = LlamaClient(
            llama_server_url=config.llama_server_url, api_key=config.api_key
        )

        display_text('Ok Agent', bold=True)

        with suppress(ModelsFetchError):
            session.models = llama.get_models()

        if session.model is not None:
            try:
                session.model = llama.get_model_props(
                    model_id=session.model.id,
                )
            except ModelsFetchError as e:
                display_text(
                    f"failed to fetch model '{session.model.id}': {e}", style='ERROR'
                )

        if len(session.messages) > 1:
            replay_history(
                session.messages,
                tool_registry,
                config,
            )

        atexit.register(temporary.remove_temp_files)
        try:
            repl(
                llama=llama,
                session=session,
                config=config,
            )
        except termios.error as e:
            logger.exception('Termios error')
            display_text(str(e), style='ERROR')
            raise SystemExit(1)
        except EOFError:
            pass


if __name__ == '__main__':
    app()
