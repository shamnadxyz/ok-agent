import json
import urllib
import urllib.error
import urllib.request
from logging import getLogger

from ok_agent.llama_cpp.types import Models
from ok_agent.llama_cpp.utils import build_request, get_response_error_message
from ok_agent.sse import parse_event_stream
from ok_agent.utils import delete_line, display_text

logger = getLogger(__name__)


class ModelError(Exception):
    """Base class for model handling errors."""


class ModelLoadError(ModelError):
    """Raised when failing to load a model"""


class ModelUnloadError(ModelError):
    """Raised when failing to unload a model"""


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
        urllib.request.urlopen(request, timeout=5)

    except urllib.error.HTTPError as e:
        raise ModelLoadError(
            f'Request failed (HTTP {e.code}): {get_response_error_message(e)}'
        ) from e
    except (TimeoutError, urllib.error.URLError) as e:
        raise ModelLoadError(str(e)) from e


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
        method='POST',
    )

    try:
        urllib.request.urlopen(request, timeout=5)

    except urllib.error.HTTPError as e:
        raise ModelUnloadError(
            f'Request failed (HTTP {e.code}): {get_response_error_message(e)}'
        ) from e
    except (TimeoutError, urllib.error.URLError) as e:
        raise ModelUnloadError(str(e)) from e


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
                    continue

                if model_event['event'] != 'status_change':
                    continue

                data = model_event['data']
                status = data['status']

                if status == 'loaded':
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

    except (urllib.error.URLError, TimeoutError) as e:
        logger.exception('model progress stream failed')
        raise ModelProgressError(f'failed to display progress: {e}') from e
    except (KeyError, TypeError) as e:
        raise ModelProgressError(
            f'failed to display progress: unexpected data: {e}'
        ) from e

    delete_line()


def get_loaded_models(llama_server_url: str, api_key: str | None = None) -> Models:
    """Returns the info of loaded models.

    Args:
        llama_server_url: OpenAI compatible endpoint.
        api_key: API key.

    Raises:
        ModelsFetchError: if fails to fetch or parse the model list.
    """
    try:
        data = _get_models(llama_server_url, api_key)

        return {
            entry['id']: {
                'id': entry['id'],
                'input_modalities': entry['architecture']['input_modalities'],
                'context_window': entry['meta']['n_ctx'],
            }
            for entry in data['data']
            if 'meta' in entry
        }
    except (KeyError, TypeError) as e:
        raise ModelsFetchError(f'Unexpected models response: {e}') from e


def get_all_models(llama_server_url: str, api_key: str | None = None) -> list[str]:
    """Returns a list of available model IDs.

    Raises:
        ModelsFetchError: if failed to fetch or parse the model list.
    """
    try:
        data = _get_models(llama_server_url, api_key)

        return [entry['id'] for entry in data['data']]
    except (KeyError, TypeError) as e:
        raise ModelsFetchError(f'Unexpected models response: {e}') from e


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
    except urllib.error.URLError as e:
        raise ModelsFetchError(str(e)) from e
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ModelsFetchError('Server returned invalid JSON') from e
