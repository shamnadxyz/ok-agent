import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ok_agent.constants import PROGRAM_NAME, STATE_DIR
from ok_agent.llama_cpp.types import Model
from ok_agent.validator import ObjectSchema
from ok_agent.validator import validate_object as validate_config
from ok_agent.validator.validator import ValidationError

CONFIG_SCHEMA: ObjectSchema = {
    'type': 'object',
    'properties': {
        'llama_server_url': {'type': 'string'},
        'api_key': {'type': 'string'},
        'prompt_history_length': {'type': 'integer'},
        'preserve_reasoning': {'type': 'boolean'},
        'model': {
            'type': 'object',
            'properties': {
                'id': {'type': 'string'},
                'context_window': {'type': 'integer'},
                'input_modalities': {'type': 'array', 'items': {'type': 'string'}},
            },
            'required': ['id', 'context_window', 'input_modalities'],
        },
        'prompt': {'type': 'string'},
        'max_turns': {'type': 'integer', 'minimum': 1},
        'show_tool_result': {'type': 'boolean'},
        'log_directory': {'type': 'string'},
        'log_filename': {'type': 'string'},
        'log_max_bytes': {'type': 'integer'},
        'log_backup_count': {'type': 'integer'},
        'log_level': {
            'type': 'string',
            'enum': ['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        },
        'log_disable': {'type': 'boolean'},
    },
    'required': ['llama_server_url'],
    'additionalProperties': False,
}


@dataclass
class Config:
    llama_server_url: str
    api_key: str = ''
    preserve_reasoning: bool = False
    prompt_history_length: int = 1000
    model: Model | None = None
    prompt: str = '> '
    max_turns: int = 15
    show_tool_result: bool = True
    log_directory: str = f'{STATE_DIR}/logs'
    log_filename: str = 'app.log'
    log_max_bytes: int = 10 * 1024 * 1024
    log_backup_count: int = 2
    log_level: Literal['DEBUG', 'INFO', 'WARNING', 'ERROR'] = 'ERROR'
    log_disable: bool = False


def get_config_path() -> Path:
    xdg_config_path = os.getenv('XDG_CONFIG_HOME')
    CONFIG_FILENAME = 'config.json'
    DOT_CONFIG = Path.home() / '.config' / PROGRAM_NAME / CONFIG_FILENAME
    HOME_CONFIG = Path.home() / f'.{PROGRAM_NAME}' / CONFIG_FILENAME

    if xdg_config_path:
        config_file = Path(xdg_config_path) / PROGRAM_NAME / CONFIG_FILENAME
        if config_file.exists():
            return config_file

    if DOT_CONFIG.exists():
        return DOT_CONFIG

    return HOME_CONFIG


class ConfigError(ValidationError):
    """Configuration file related errors."""


def get_config() -> Config:
    """Loads validated configuration, prompting to create it if missing.

    Raises:
        ConfigError: If configuration cannot be read, created, or validated.
        FileNotFoundError
    """
    config_file = get_config_path()

    try:
        if not config_file.exists():
            raise FileNotFoundError('configuration file not found')
        with open(config_file, encoding='utf-8') as f:
            config = json.load(f)

        if not isinstance(config, dict):
            raise ValidationError('Configuration must be a JSON object')
        validate_config(config, CONFIG_SCHEMA)
        return Config(**config)
    except (ValidationError, json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
        raise ConfigError(e) from e
