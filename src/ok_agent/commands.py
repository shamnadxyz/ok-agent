from contextlib import suppress
from enum import StrEnum
from typing import NamedTuple

from ok_agent.config import Config
from ok_agent.llama_cpp.models import (
    ModelLoadError,
    ModelProgressError,
    ModelsFetchError,
    ModelUnloadError,
    display_model_progress,
    get_model_props,
    load_model,
    unload_model,
)
from ok_agent.session import (
    Session,
    refresh_models,
)
from ok_agent.utils import display_text


class Command(StrEnum):
    SELECT_MODEL = '/model'
    REFRESH_MODELS = '/refresh-models'
    RESEND_MESSAGES = '/resend-messages'
    LOAD_MODEL = '/load'
    UNLOAD_MODEL = '/unload'


class CommandResult(NamedTuple):
    invoke_agent: bool
    query: str | None = None


def handle_model_unload(session: Session, model_id: str, config: Config):
    if model_id == '':
        display_text('Please pass the model id')
        return

    try:
        unload_model(model_id, config.llama_server_url, config.api_key)
    except ModelUnloadError as e:
        display_text(f'unloading model failed: {e}', style='ERROR')
        return

    if session.loaded_models is not None:
        with suppress(ValueError):
            session.loaded_models.remove(model_id)


def handle_model_load(session: Session, model_id: str, config: Config):
    if model_id == '':
        display_text('Please pass the model id')
        return

    try:
        load_model(model_id, config.llama_server_url, config.api_key)
    except ModelLoadError as e:
        display_text(f'loading model failed: {e}', style='ERROR')
        return

    try:
        display_model_progress(config.llama_server_url, config.api_key)
    except ModelProgressError as e:
        display_text(str(e), style='ERROR')

    refresh_models(session, config.llama_server_url, config.api_key)


def handle_model_selection(session: Session, model_id: str, config: Config):
    if model_id == '':
        display_text('Please pass the model id')
        return

    try:
        model = get_model_props(
            model_id=model_id,
            llama_server_url=config.llama_server_url,
            api_key=config.api_key,
        )
    except ModelsFetchError as e:
        display_text(f'failed to fetch model props: {e}', style='ERROR')
        return

    if session.model is not None and model.id == session.model.id:
        return

    session.model = model


def handle_commands(
    query: str,
    session: Session,
    config: Config,
) -> CommandResult:

    command, _, argument = query.partition(' ')
    argument = argument.strip()

    if command == Command.SELECT_MODEL:
        handle_model_selection(session=session, model_id=argument, config=config)

    elif command == Command.LOAD_MODEL:
        handle_model_load(session=session, model_id=argument, config=config)

    elif command == Command.UNLOAD_MODEL:
        handle_model_unload(session=session, model_id=argument, config=config)

    elif query == Command.REFRESH_MODELS:
        if refresh_models(session, config.llama_server_url, config.api_key):
            display_text('Refreshed the model list', style='OK')

    elif query == Command.RESEND_MESSAGES:
        if not session.history:
            display_text('resend aborted: empty history', style='ERROR')
            return CommandResult(False)

        previous_message = session.history[-1]['message']

        # Resend message history only when
        # the previous message role is tool or user
        if previous_message['role'] in ['tool', 'user']:
            return CommandResult(True)
        else:
            display_text(
                "resending messages aborted: previous message's role wasn't tool or user",
                style='WARNING',
            )
            return CommandResult(False)

    else:
        return CommandResult(True, query)

    return CommandResult(False)
