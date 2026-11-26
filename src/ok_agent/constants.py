from pathlib import Path

PROGRAM_NAME = 'ok'
STATE_DIR = Path(f'~/.local/state/{PROGRAM_NAME}').expanduser()
MAX_OUTPUT_LINES = 1000
DB_PATH = STATE_DIR / 'history.db'
