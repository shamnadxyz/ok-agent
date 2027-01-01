import json
from dataclasses import dataclass
from typing import Literal

from ok_agent.constants import APP_DATA_DIR, CONFIG_PATH
from ok_agent.llama_cpp.types import Model
from ok_agent.validator import ObjectSchema
from ok_agent.validator import validate_object as validate_config
from ok_agent.validator.validator import ValidationError

CONFIG_SCHEMA: ObjectSchema = {
    'type': 'object',
    'properties': {
        'llama_server_url': {'type': 'string'},
        'api_key': {'type': 'string'},
        'preserve_reasoning': {'type': 'boolean'},
        'model': {'type': 'string', 'minLength': 1},
        'prompt': {'type': 'string'},
        'max_turns': {'type': 'integer', 'minimum': 1},
        'show_tool_result': {'type': 'boolean'},
        'log_directory': {'type': 'string'},
        'log_filename': {'type': 'string'},
        'log_max_bytes': {'type': 'integer', 'minimum': 0},
        'log_backup_count': {'type': 'integer', 'minimum': 0},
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
    preserve_reasoning: bool | None = None
    model: Model | None = None
    prompt: str = '> '
    max_turns: int = 15
    show_tool_result: bool = True
    log_directory: str = f'{APP_DATA_DIR}/logs'
    log_filename: str = 'app.log'
    log_max_bytes: int = 10 * 1024 * 1024
    log_backup_count: int = 2
    log_level: Literal['DEBUG', 'INFO', 'WARNING', 'ERROR'] = 'ERROR'
    log_disable: bool = False


class ConfigError(ValidationError):
    """Configuration file related errors."""


def get_config() -> Config:
    """Loads validated configuration.

    Raises:
        ConfigError: If the configuration file is missing, unreadable, or invalid.

    """
    try:
        if not CONFIG_PATH.exists():
            raise FileNotFoundError(f'configuration file not found: {CONFIG_PATH}')
        with open(CONFIG_PATH, encoding='utf-8') as f:
            config = json.load(f)

        if not isinstance(config, dict):
            raise ValidationError('Configuration must be a JSON object')
        validate_config(config, CONFIG_SCHEMA)

        if model := config.get('model'):
            config['model'] = Model(id=model)

        return Config(**config)
    except (ValidationError, json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
        raise ConfigError(e) from e
