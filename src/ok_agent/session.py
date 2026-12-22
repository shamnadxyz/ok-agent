import json
import sqlite3
from dataclasses import dataclass, field
from enum import IntEnum
from logging import getLogger
from pathlib import Path
from typing import Literal, NamedTuple

from ok_agent.llama_cpp.models import ModelsFetchError, get_models
from ok_agent.llama_cpp.types import Message, Model
from ok_agent.skills import SkillMetadata
from ok_agent.tools import ToolRegistry
from ok_agent.types import AgentMessage, SystemMessage, ToolResult, UserMessage
from ok_agent.utils import (
    display_text,
    generate_uuid,
    number_to_human_readable,
    unix_timestamp,
)

logger = getLogger(__name__)


class SessionError(Exception):
    """Common base class for session related exceptions."""


class SessionType(IntEnum):
    INTERACTIVE = 0
    SUBAGENT = 1


class SessionEntry(NamedTuple):
    id: str
    title: str


type History = AgentMessage | ToolResult | UserMessage | SystemMessage


@dataclass(slots=True)
class Session:
    project: str
    connection: sqlite3.Connection
    history: list[History] = field(default_factory=list)
    session_type: SessionType = SessionType.INTERACTIVE
    id: str = field(default_factory=generate_uuid)
    created_at: int = field(default_factory=unix_timestamp)
    updated_at: int = 0
    model: Model | None = None
    loaded_models: list[str] | None = None
    all_models: list[str] | None = None
    skills: list[SkillMetadata] | None = None
    tool_registry: ToolRegistry | None = None
    title: str | None = None
    saved_messages: int = 0
    total_tokens: int = 0


def display_session_info(session: Session):
    if session.model is None:
        return

    context_window = session.model.context_window

    display_text(session.model.id, end=' ')

    if not context_window:
        display_text()
        return

    usage = number_to_human_readable(session.total_tokens)
    window = number_to_human_readable(context_window)

    usage_percentage = round((session.total_tokens / context_window) * 100)

    display_text(f'({usage}/{window}) [{usage_percentage}%]')


def session_history_to_messages(history: list[History]) -> list[Message]:
    return [entry['message'] for entry in history]


def save_session(connection: sqlite3.Connection, session: Session):
    """Save the session to the database."""
    model_id = session.model.id if session.model else None

    with connection as conn:
        conn.execute(
            """
            INSERT INTO sessions (
                id, project, title, model, total_tokens, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET
                title = excluded.title,
                model = excluded.model,
                total_tokens = excluded.total_tokens,
                updated_at = unixepoch()
            """,
            (
                session.id,
                session.project,
                session.title,
                model_id,
                session.total_tokens,
                session.created_at,
            ),
        )


def find_sessions(
    conn: sqlite3.Connection,
    find_in: Literal['all', 'cwd'] = 'cwd',
) -> list[SessionEntry]:
    project = None if find_in == 'all' else str(Path.cwd().resolve())
    with conn:
        rows = conn.execute(
            """
            SELECT id, title
            FROM sessions
            WHERE title IS NOT NULL
                AND (:project IS NULL OR project = :project)
            ORDER BY created_at, id
            """,
            {'project': project},
        )
        return [SessionEntry(*row) for row in rows]


_SESSION_SELECT = """
    SELECT
        id,
        project,
        title,
        model,
        total_tokens,
        created_at,
        updated_at
    FROM sessions
"""


def _load_session(cursor: sqlite3.Cursor, missing_message: str) -> Session:
    cursor.row_factory = sqlite3.Row
    row = cursor.fetchone()
    if row is None:
        raise SessionError(missing_message)

    history = _get_session_history(cursor.connection, row['id'])
    return Session(
        id=row['id'],
        project=row['project'],
        title=row['title'],
        model=Model(id=row['model']) if row['model'] else None,
        connection=cursor.connection,
        total_tokens=row['total_tokens'],
        created_at=row['created_at'],
        updated_at=row['updated_at'],
        history=history,
        saved_messages=len(history),
    )


def find_session(connection: sqlite3.Connection, id: str) -> Session:
    """Load a session by ID."""
    with connection:
        cursor = connection.execute(_SESSION_SELECT + ' WHERE id = ?', (id,))
        return _load_session(cursor, f"No session found with the id: '{id}'")


def get_previous_session(connection: sqlite3.Connection) -> Session:
    """Load the most recently used titled session in the current directory."""
    cwd = str(Path.cwd().resolve())
    with connection:
        cursor = connection.execute(
            _SESSION_SELECT
            + """
            WHERE project = ?
                AND title IS NOT NULL
            ORDER BY updated_at DESC, id DESC
            LIMIT 1
            """,
            (cwd,),
        )
        return _load_session(cursor, f'No session found for this project: {cwd}')


def refresh_models(session: Session, llama_server_url: str, api_key: str) -> bool:
    """Update model list in session.

    Fetches available models and update the session's model list.

    Returns:
        True if refresh succeeds and False otherwise.

    """
    try:
        session.all_models, session.loaded_models = get_models(
            llama_server_url, api_key
        )

    except ModelsFetchError as e:
        logger.exception('Failed to refresh model list')
        display_text(str(e), 'ERROR')
        return False

    return True


def save_input(session: Session, user_input: str):
    try:
        with session.connection as conn:
            conn.execute(
                """
                    INSERT INTO input_history (
                        session_id, text
                    )
                    VALUES (?, ?)
                    """,
                (
                    session.id,
                    user_input,
                ),
            )

    except sqlite3.Error as e:
        err_msg = f'Failed to save user input: {e}'
        logger.error(err_msg)
        display_text(err_msg, style='ERROR')


def get_input_history(conn: sqlite3.Connection, session_id: str) -> list[str]:
    rows = conn.execute(
        """
        SELECT text 
        FROM input_history
        WHERE session_id = ?
        """,
        (session_id,),
    ).fetchall()

    return [row[0] for row in rows]


def save_history(session: Session):
    """Save unsaved messages to the database.

    Args:
        session: Session object containing history.

    """
    if not session.history:
        logger.info('Skipped saving history: history empty')
        return

    if len(session.history) == session.saved_messages:
        return

    try:
        with session.connection as conn:
            save_session(conn, session)
            for idx in range(session.saved_messages, len(session.history)):
                entry = session.history[idx]
                conn.execute(
                    """
                    INSERT INTO history (
                        session_id, type, idx, message, metadata
                    )
                    VALUES (?, ?, ?, jsonb(?), jsonb(?))
                    ON CONFLICT (session_id, idx) DO NOTHING
                    """,
                    (
                        session.id,
                        entry['type'],
                        idx,
                        json.dumps(entry['message']),
                        json.dumps(entry.get('metadata')),
                    ),
                )

        session.saved_messages = len(session.history)
    except sqlite3.Error as e:
        err_msg = f'Failed to save history: {e}'
        logger.error(err_msg)
        display_text(err_msg, style='ERROR')


def _get_session_history(conn: sqlite3.Connection, session_id: str) -> list[History]:
    row = conn.execute(
        """
        SELECT json_group_array(
            json_object(
                'type', type,
                'message', json(message),
                'metadata', json(metadata)
            )
        )
        FROM (
            SELECT type, message, metadata
            FROM history
            WHERE session_id = ?
            ORDER BY idx
        )
        """,
        (session_id,),
    ).fetchone()
    return json.loads(row[0])
