from typing import NamedTuple

from ok_agent.config import Config
from ok_agent.llama_cpp.models import (
    ModelLoadError,
    ModelProgressError,
    ModelUnloadError,
    display_model_progress,
    load_model,
    unload_model,
)
from ok_agent.session import Session, SessionError, refresh_models, set_model
from ok_agent.utils import display_text


class CommandResult(NamedTuple):
    invoke_agent: bool
    query: str | None = None


def handle_model_unload(session: Session, query: str, config: Config):
    selected_model = query.removeprefix('/unload').strip()

    if selected_model == '':
        display_text('Please pass the model id')
        return

    try:
        unload_model(selected_model, config.llama_server_url, config.api_key)
    except ModelUnloadError as e:
        display_text(f'unloading model failed: {e}', style='ERROR')
        return

    refresh_models(session, config.llama_server_url, config.api_key)


def handle_model_load(session: Session, query: str, config: Config):
    selected_model = query.removeprefix('/load').strip()

    if selected_model == '':
        display_text('Please pass the model id')
        return

    try:
        load_model(selected_model, config.llama_server_url, config.api_key)
    except ModelLoadError as e:
        display_text(f'loading model failed: {e}', style='ERROR')
        return

    try:
        display_model_progress(config.llama_server_url, config.api_key)
    except ModelProgressError as e:
        display_text(str(e), style='ERROR')

    refresh_models(session, config.llama_server_url, config.api_key)


def handle_model_command(session: Session, query: str):
    if session.loaded_models is None:
        display_text(
            'completion failed: models list empty\n'
            'Refresh loaded model list using `/refresh-models`\n'
            'Load models using `/load` command.',
            style='WARNING',
        )
        return

    selected_model = query.removeprefix('/model').strip()

    if selected_model == '':
        display_text('Please pass the model id')
        return

    if not session.loaded_models or selected_model not in session.loaded_models:
        display_text(f"model '{selected_model}' not found", 'ERROR')
        return

    model = session.loaded_models[selected_model]

    if model == session.model:
        return

    try:
        set_model(session, model)
    except SessionError as e:
        display_text(str(e), style='ERROR')


def handle_commands(
    query: str,
    session: Session,
    config: Config,
) -> CommandResult:
    if query.startswith('/model'):
        handle_model_command(session, query)

    elif query.startswith('/load'):
        handle_model_load(session, query, config)

    elif query.startswith('/unload'):
        handle_model_unload(session, query, config)

    elif query.startswith('/refresh-models'):
        if refresh_models(session, config.llama_server_url, config.api_key):
            display_text('Refreshed the model list')

    elif query == '/continue':
        if not session.history:
            display_text('History empty', style='WARNING')
            return CommandResult(False)

        previous_message = session.history[-1]['message']
        if previous_message['role'] in ['tool', 'user']:
            return CommandResult(True)

        return CommandResult(True, 'continue')
    else:
        return CommandResult(True, query)

    return CommandResult(False)
