import sqlite3
from pathlib import Path

BUSY_TIMEOUT_MS = 5000

INIT_COMMANDS = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    title TEXT,
    model TEXT,
    session_type INTEGER DEFAULT 0
        CHECK (session_type IN (0, 1)),
    total_tokens INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    updated_at INTEGER NOT NULL DEFAULT (unixepoch())
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    message BLOB NOT NULL,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE (session_id, idx),
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS input_history (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
"""


def connect_db(path: Path | str) -> sqlite3.Connection:
    """Open a SQLite connection with initialized schema."""
    conn = sqlite3.connect(path)
    try:
        conn.execute('PRAGMA foreign_keys = ON')
        conn.execute(f'PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}')
        conn.execute('PRAGMA journal_mode = WAL')
        init_db(conn)
    except sqlite3.Error:
        conn.close()
        raise
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    with conn:
        conn.executescript(INIT_COMMANDS)
