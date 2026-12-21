import json
import urllib
import urllib.error
import urllib.request
from http.client import HTTPException
from logging import getLogger

from ok_agent.llama_cpp.types import LlamaCppServerProps, Model
from ok_agent.llama_cpp.utils import build_request, get_response_error_message
from ok_agent.sse import parse_event_stream
from ok_agent.utils import delete_line, display_text

logger = getLogger(__name__)


class ModelError(Exception):
    """Base class for model handling errors."""


class ModelLoadError(ModelError):
    """Raised when failing to load a model."""


class ModelUnloadError(ModelError):
    """Raised when failing to unload a model."""


class ModelProgressError(ModelError):
    """Raised when failing to read model loading progress."""


class ModelsFetchError(ModelError):
    """Raised when retrieving model list fails."""


def load_model(
    model_id: str,
    llama_server_url: str,
    api_key: str | None = None,
) -> None:
    data = json.dumps({'model': model_id}).encode('utf-8')
    request = build_request(
        llama_server_url=llama_server_url,
        api_key=api_key,
        data=data,
        endpoint='/models/load',
        method='POST',
    )

    try:
        with urllib.request.urlopen(request, timeout=5):
            pass

    except urllib.error.HTTPError as e:
        raise ModelLoadError(get_response_error_message(e)) from e
    except (OSError, HTTPException) as e:
        raise ModelLoadError(str(e) or type(e).__name__) from e


def unload_model(
    model_id: str,
    llama_server_url: str,
    api_key: str | None = None,
) -> None:
    data = json.dumps({'model': model_id}).encode('utf-8')
    request = build_request(
        llama_server_url=llama_server_url,
        api_key=api_key,
        data=data,
        endpoint='/models/unload',
        query_params={'wait': 1},
        method='POST',
    )

    try:
        with urllib.request.urlopen(request, timeout=5):
            pass

    except urllib.error.HTTPError as e:
        raise ModelUnloadError(get_response_error_message(e)) from e
    except (OSError, HTTPException) as e:
        raise ModelUnloadError(str(e) or type(e).__name__) from e


def display_model_progress(llama_server_url: str, api_key: str | None = None) -> None:
    """Displays model loading progress."""
    request = build_request(
        llama_server_url=llama_server_url,
        api_key=api_key,
        endpoint='/models/sse',
        method='GET',
    )
    request.add_header('Accept', 'text/event-stream')
    try:
        with urllib.request.urlopen(request, timeout=30) as stream:
            for sse_event in parse_event_stream(stream):
                if not sse_event.data:
                    continue

                try:
                    model_event = json.loads(sse_event.data)
                except json.JSONDecodeError:
                    logger.exception('invalid SSE event: %r', sse_event.data)
                    display_text('Failed to parse event data', style='ERROR')
                    break

                if model_event['event'] != 'status_change':
                    continue

                data = model_event['data']
                status = data['status']

                if status == 'loaded':
                    break

                if status == 'unloaded':
                    display_text('Model loading failed', style='ERROR')
                    break

                if status in ('failed', 'download_failed'):
                    logger.error(
                        'model %s failed to load: %s',
                        model_event['model'],
                        status,
                    )
                    break

                progress = data.get('progress')
                if not progress or 'value' not in progress:
                    continue

                percent = round(progress['value'] * 100)
                delete_line()
                display_text(
                    f"loading {model_event['model']} '{progress['current']}' {percent}%",
                    end='',
                )

    except (OSError, HTTPException) as e:
        logger.exception('model progress stream failed')
        raise ModelProgressError(
            f'failed to display progress: {e or type(e).__name__}'
        ) from e
    except (KeyError, TypeError) as e:
        raise ModelProgressError(
            f'failed to display progress: unexpected data: {e}'
        ) from e

    delete_line()


def get_models(
    llama_server_url: str, api_key: str | None = None
) -> tuple[list[str], list[str]]:
    """Fetch models from the server.

    Args:
        llama_server_url: OpenAI compatible endpoint.
        api_key: API key.

    Returns:
        A tuple with a list of all models and a list of loaded models

    Raises:
        ModelsFetchError: if failed to fetch or parse the model list.

    """
    data = _get_models(llama_server_url, api_key)
    try:
        all_models = [entry['id'] for entry in data['data']]
        loaded_models = [entry['id'] for entry in data['data'] if 'meta' in entry]
    except (KeyError, TypeError) as e:
        raise ModelsFetchError(f'Unexpected models response: {e}') from e


    return all_models, loaded_models


def _get_models(llama_server_url: str, api_key: str | None = None) -> dict:
    """Sends request to models endpoint."""
    try:
        request = build_request(
            llama_server_url=llama_server_url,
            api_key=api_key,
            endpoint='/v1/models',
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            return json.loads(response.read())

    except urllib.error.HTTPError as e:
        raise ModelsFetchError(
            f'Request failed (HTTP {e.code}): {get_response_error_message(e)}'
        ) from e
    except TimeoutError as e:
        raise ModelsFetchError('Model request timed out') from e
    except (OSError, HTTPException) as e:
        raise ModelsFetchError(str(e) or type(e).__name__) from e
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ModelsFetchError('Server returned invalid JSON') from e


def get_model_props(
    model_id: str,
    llama_server_url: str,
    api_key: str | None = None,
) -> Model:
    """Returns model properties.

    Args:
        model_id: ID of model to fetch.
        llama_server_url: OpenAI compatible API endpoint.
        api_key: server API key.

    Raises:
        ModelsFetchError: if failed to fetch or parse the model props.

    """
    props = _get_props(
        model_id=model_id,
        llama_server_url=llama_server_url,
        api_key=api_key,
    )

    try:
        return Model(
            id=model_id,
            modalities=props['modalities'],
            context_window=props['default_generation_settings']['n_ctx'],
        )
    except KeyError as e:
        raise ModelsFetchError(f'missing expected fields: {e}')


def _get_props(
    model_id: str,
    llama_server_url: str,
    api_key: str | None = None,
) -> LlamaCppServerProps:
    request = build_request(
        llama_server_url=llama_server_url,
        api_key=api_key,
        endpoint='/props',
        query_params={'model': model_id, 'autoload': 'false'},
        method='GET',
    )

    try:
        with urllib.request.urlopen(request, timeout=5) as res:
            return json.loads(res.read())

    except urllib.error.HTTPError as e:
        raise ModelsFetchError(get_response_error_message(e)) from e
    except TimeoutError as e:
        raise ModelsFetchError('Model request timed out') from e
    except (OSError, HTTPException) as e:
        raise ModelsFetchError(str(e) or type(e).__name__) from e
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ModelsFetchError(f'failed to parse the response {e}') from e
