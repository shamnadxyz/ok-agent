from pathlib import Path

PROGRAM_NAME = 'ok'
STATE_DIR = Path(f'~/.local/state/{PROGRAM_NAME}').expanduser()
MAX_OUTPUT_LINES = 1000
MAX_IMAGE_BYTES = 3145728
DB_PATH = STATE_DIR / 'sessions.db'
