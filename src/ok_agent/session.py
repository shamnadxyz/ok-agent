import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import IntEnum
from logging import getLogger
from pathlib import Path
from typing import Literal, NamedTuple
from uuid import uuid4

from ok_agent.llama_cpp.types import Message
from ok_agent.llama_cpp.utils import ModelFetchError, get_models
from ok_agent.skills import SkillMetadata
from ok_agent.tools import ToolRegistry
from ok_agent.types import AgentMessage, SystemMessage, ToolResult, UserMessage
from ok_agent.utils import display_text

logger = getLogger(__name__)


class SessionError(Exception):
    """Common base class for session related exceptions."""


class HistoryError(Exception):
    """Base class for history errors."""


class SessionType(IntEnum):
    INTERACTIVE = 0
    SUBAGENT = 1


class SessionEntry(NamedTuple):
    id: str
    title: str


type History = AgentMessage | ToolResult | UserMessage | SystemMessage


@dataclass(slots=True)
class Session:
    id: str
    project: str
    created_at: int
    history: list[History]
    connection: sqlite3.Connection
    session_type: SessionType = SessionType.INTERACTIVE
    model: str | None = None
    models: list[str] | None = None
    skills: list[SkillMetadata] | None = None
    tool_registry: ToolRegistry | None = None
    title: str | None = None
    saved_messages: int = 0


def session_history_to_messages(history: list[History]) -> list[Message]:
    return [entry['message'] for entry in history]


def create_session(
    connection: sqlite3.Connection,
    project: str,
    messages: list[History],
    model: str | None = None,
    models: list[str] | None = None,
    skills: list[SkillMetadata] | None = None,
    tool_registry: ToolRegistry | None = None,
    title: str | None = None,
):
    created_at = int(datetime.now(UTC).timestamp())
    session_id = str(uuid4())
    try:
        with connection as conn:
            conn.execute(
                """
                INSERT INTO
                    sessions(
                        id,
                        project,
                        title,
                        model,
                        created_at
                    )
                VALUES
                    (?, ?, ?, ?, ?);
                """,
                (session_id, project, title, model, created_at),
            )
    except sqlite3.Error as e:
        logger.exception('failed to create session')
        raise SessionError(f'Failed to create session: {e}') from e

    return Session(
        id=session_id,
        project=project,
        created_at=created_at,
        history=messages,
        connection=connection,
        model=model,
        models=models,
        skills=skills,
        tool_registry=tool_registry,
        title=title,
    )


def update_model(
    conn: sqlite3.Connection,
    session_id: str,
    model: str,
):
    """Update session model."""
    try:
        with conn:
            conn.execute(
                """
                UPDATE
                    sessions
                SET
                    model = ?
                WHERE
                    id = ?
                """,
                (model, session_id),
            )
    except sqlite3.Error as e:
        raise SessionError(f'Failed to update model: {e}') from e


def update_title(
    conn: sqlite3.Connection,
    session_id: str,
    title: str,
):
    """Update session title."""
    try:
        with conn:
            conn.execute(
                """
                UPDATE
                    sessions
                SET
                    title = ?
                WHERE
                    id = ?
                """,
                (title, session_id),
            )

    except sqlite3.Error as e:
        raise SessionError(f'Failed to update title: {e}') from e


def find_sessions(
    conn: sqlite3.Connection,
    find_in: Literal['all', 'cwd'] = 'cwd',
) -> list[SessionEntry]:
    with conn:
        if find_in == 'all':
            cursor = conn.execute("""
                SELECT
                    id, title
                FROM
                    sessions
                WHERE
                    title IS NOT NULL
                ORDER BY
                    created_at
                """)
            sessions = cursor.fetchall()
        elif find_in == 'cwd':
            cwd = str(Path.cwd().resolve())
            cursor = conn.execute(
                """
                SELECT
                    id, title
                FROM
                    sessions
                WHERE
                    project = ? AND title IS NOT NULL
                ORDER BY
                    created_at;
                """,
                (cwd,),
            )
            sessions = cursor.fetchall()

        return [SessionEntry(id=entry[0], title=entry[1]) for entry in sessions]


def find_session(connection: sqlite3.Connection, id: str) -> Session:
    """Find session metadata by id."""
    with connection as conn:
        messages = _get_session_history(conn, id)

        cursor = conn.execute(
            """
                SELECT
                    id,
                    project,
                    title,
                    model,
                    created_at
                FROM
                    sessions
                WHERE
                    id = ?;
                """,
            (id,),
        )
        session = cursor.fetchone()
        if not session:
            raise SessionError(f"No session found with the id: '{id}'")

        return Session(
            id=session[0],
            project=session[1],
            title=session[2],
            model=session[3],
            connection=connection,
            created_at=session[4],
            history=messages,
            saved_messages=len(messages),
        )


def get_previous_session(connection: sqlite3.Connection) -> Session:
    """Returns the previous session."""
    cwd = str(Path.cwd().resolve())

    with connection as conn:
        session_cur = conn.execute(
            """
                SELECT
                    id,
                    project,
                    title,
                    model,
                    created_at
                FROM
                    sessions
                WHERE
                    project = ? and title is NOT NULL
                ORDER BY
                    created_at DESC
                LIMIT 1;
                """,
            (cwd,),
        ).fetchone()
        if not session_cur:
            raise SessionError(f'No session found for this project: {cwd}')

        id = session_cur[0]
        messages = _get_session_history(conn, id)

        return Session(
            id=session_cur[0],
            project=session_cur[1],
            title=session_cur[2],
            model=session_cur[3],
            connection=connection,
            created_at=session_cur[4],
            history=messages,
            saved_messages=len(messages),
        )


def refresh_models(session: Session, api_base_url: str, api_key: str) -> bool:
    """Update model list in session.

    Fetches currently available models and update the models list in session.

    Returns:
        True if refresh was success otherwise False.
    """
    try:
        models = get_models(api_base_url, api_key)
    except ModelFetchError as e:
        logger.exception('Failed to update models')
        display_text(str(e), 'ERROR')
        return False

    session.models = models
    return True


def save_history(session: Session):
    """Save message to the database.

    Args:
        session: Session object containing history.
    """
    if not session.history:
        logger.info('Skipped saving history: history empty')
        return

    try:
        with session.connection as conn:
            for idx, entry in enumerate(session.history):
                if idx < session.saved_messages:
                    continue

                conn.execute(
                    """
                    INSERT INTO
                        history (
                            session_id,
                            type,
                            idx,
                            message,
                            metadata
                        )
                    VALUES
                        (?, ?, ?, jsonb(?), jsonb(?));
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
    cursor = conn.execute(
        """
        SELECT
            json_group_array(
                json_object(
                    'type', type,
                    'message', json(message),
                    'metadata', json(metadata)
                )
            )
        FROM (
            SELECT
                type, message, metadata
            FROM
                history
            WHERE
                session_id = ?
            ORDER BY
                idx
        )
        """,
        (session_id,),
    ).fetchone()

    if not cursor:
        return []

    history: list[History] = json.loads(cursor[0])

    return history
