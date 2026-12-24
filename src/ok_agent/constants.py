from pathlib import Path

PROGRAM_NAME = 'ok'
APP_DATA_DIR = Path.home() / f'.{PROGRAM_NAME}'
MAX_OUTPUT_LINES = 1000
MAX_IMAGE_BYTES = 3145728
DB_PATH = APP_DATA_DIR / 'sessions.db'
CONFIG_PATH = APP_DATA_DIR / 'config.json'
