from enum import StrEnum
from typing import NamedTuple

from ok_agent.llama_cpp.client import (
    LlamaClient,
    ModelEventsError,
    ModelHandlingError,
    ModelsFetchError,
)
from ok_agent.session import (
    Session,
)
from ok_agent.tools.display import display_model_progress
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


def refresh_models(llama: LlamaClient, session: Session) -> bool:
    """Update model list in session.

    Fetches available models and update the session's model list.

    Returns:
        True if refresh succeeds and False otherwise.

    """
    try:
        session.models = llama.get_models()
    except ModelsFetchError as e:
        display_text(str(e), 'ERROR')
        return False

    return True


def handle_model_unload(llama: LlamaClient, session: Session, model_id: str):
    if model_id == '':
        display_text('Please pass the model id')
        return

    try:
        llama.handle_model(model_id, action='unload')
    except ModelHandlingError as e:
        display_text(f'unloading model failed: {e}', style='ERROR')
        return

    refresh_models(llama=llama, session=session)


def handle_model_load(llama: LlamaClient, session: Session, model_id: str):
    if model_id == '':
        display_text('Please pass the model id')
        return

    try:
        llama.handle_model(model_id, action='load')
    except ModelHandlingError as e:
        display_text(f'loading model failed: {e}', style='ERROR')
        return

    try:
        display_model_progress(llama.model_events())
    except ModelEventsError as e:
        display_text(str(e), style='ERROR')

    refresh_models(llama=llama, session=session)


def handle_model_selection(llama: LlamaClient, session: Session, model_id: str):
    if model_id == '':
        display_text('Please pass the model id')
        return

    if session.model is not None and session.model.id == model_id:
        return

    try:
        model = llama.get_model_props(
            model_id=model_id,
        )
    except ModelsFetchError as e:
        display_text(f'failed to fetch model props: {e}', style='ERROR')
        return

    session.model = model


def handle_commands(llama: LlamaClient, session: Session, query: str) -> CommandResult:
    command, _, argument = query.partition(' ')
    argument = argument.strip()

    if command == Command.SELECT_MODEL:
        handle_model_selection(llama=llama, session=session, model_id=argument)

    elif command == Command.LOAD_MODEL:
        handle_model_load(llama=llama, session=session, model_id=argument)

    elif command == Command.UNLOAD_MODEL:
        handle_model_unload(llama=llama, session=session, model_id=argument)

    elif query == Command.REFRESH_MODELS:
        if refresh_models(llama=llama, session=session):
            display_text('Refreshed the model list', style='OK')

    elif query == Command.RESEND_MESSAGES:
        if not session.messages:
            display_text('resend aborted: empty history', style='ERROR')
            return CommandResult(False)

        previous_message = session.messages[-1]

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
