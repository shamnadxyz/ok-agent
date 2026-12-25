import json
import urllib
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Generator
from http.client import HTTPException
from logging import getLogger
from typing import Any, Literal

from ok_agent.llama_cpp.types import (
    ChatCompletionChunk,
    ChatCompletionEvent,
    Endpoint,
    FunctionTool,
    LlamaCppServerProps,
    Message,
    Method,
    Model,
    ModelEntry,
    ModelsListResponse,
    is_error_event,
)
from ok_agent.sse import parse_event_stream
from ok_agent.utils import delete_line, display_text

logger = getLogger(__name__)


class CompletionError(Exception):
    """Base class for completion errors."""


class RequestError(Exception):
    """Raised when request fails."""


class NoFinishReasonError(Exception):
    """Raised when finish_reason is not found in the response."""


class ModelError(Exception):
    """Base class for model handling errors."""


class ModelHandlingError(ModelError):
    """Raised when failing to load or unload a model."""


class ModelProgressError(ModelError):
    """Raised when failing to read model loading progress."""


class ModelsFetchError(ModelError):
    """Raised when retrieving model list fails."""


class LlamaClient:
    def __init__(self, llama_server_url: str, api_key: str | None = None):
        self.llama_server_url = llama_server_url
        self.api_key = api_key

    def create_chat_completion(
        self,
        model: str,
        messages: list[Message],
        tools: list[FunctionTool] | None = None,
        timeout: int = 300,
        response_format: dict[str, Any] | None = None,
        chat_template_kwargs: dict | None = None,
    ) -> Generator[ChatCompletionChunk]:
        """Create chat completion request to OpenAI compatible endpoint.

        Args:
            model: Model ID.
            messages: Message history.
            tools: Tools available to the model.
            timeout: Timeout in seconds.
            response_format: JSON schema for model output.
            chat_template_kwargs: Arguments to the chat template.

        Yields:
            A ChatCompletionChunk.

        Raises:
            CompletionError: If the request fails.

        """
        payload = {
            'model': model,
            'stream': True,
            'messages': messages,
        }

        if chat_template_kwargs:
            payload['chat_template_kwargs'] = chat_template_kwargs

        if tools:
            payload['tools'] = tools

        if response_format:
            payload['response_format'] = response_format

        data = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(',', ':'),
            allow_nan=False,
        )

        logger.debug('data: %s', data)

        request = self._build_request(
            endpoint='/v1/chat/completions',
            data=data.encode('utf-8'),
            method='POST',
        )
        request.add_header('Content-Type', 'application/json')
        request.add_header('Accept', 'text/event-stream')

        try:
            with urllib.request.urlopen(request, timeout=timeout) as stream:
                for event in parse_event_stream(stream):
                    if event.data.startswith('[DONE]'):
                        break

                    try:
                        data: ChatCompletionEvent = json.loads(event.data)
                    except json.JSONDecodeError as e:
                        logger.exception('Invalid JSON')
                        raise CompletionError('failed to parse event data') from e

                    if is_error_event(data):
                        error = data['error']
                        raise CompletionError(error.get('message', str(error)))

                    yield data

        except urllib.error.HTTPError as e:
            error_message = _get_response_error_message(e)
            raise CompletionError(error_message) from e
        except TimeoutError as e:
            raise CompletionError('Completion request timed out') from e
        except (OSError, HTTPException) as e:
            raise CompletionError(str(e) or type(e).__name__) from e

    def handle_model(self, model: str, action: Literal['load', 'unload']):
        """Load or unload a model on the server.

        Raises:
            ModelHandlingError: if the handling request fails.

        """
        data = json.dumps({'model': model}).encode('utf-8')

        if action == 'load':
            endpoint = '/models/load'
            query_params = None
        else:
            endpoint = '/models/unload'
            query_params = {'wait': 1}

        request = self._build_request(
            data=data,
            endpoint=endpoint,
            query_params=query_params,
            method='POST',
        )
        try:
            with urllib.request.urlopen(request, timeout=5):
                pass
        except urllib.error.HTTPError as e:
            raise ModelHandlingError(_get_response_error_message(e)) from e
        except (OSError, HTTPException) as e:
            raise ModelHandlingError(str(e) or type(e).__name__) from e

    def get_models(
        self,
    ) -> list[ModelEntry]:
        """Fetch models from the server.

        Returns:
            A list of model entries with model id and server model status.

        Raises:
            ModelsFetchError: if failed to fetch or parse the model list.

        """
        try:
            models_res: ModelsListResponse = self._request_json(
                endpoint='/v1/models',
            )
            model_data_entries = models_res['data']
            # The status field is only present in the router mode
            return [
                ModelEntry(
                    id=entry['id'],
                    status=entry['status']['value'] if 'status' in entry else None,
                )
                for entry in model_data_entries
            ]
        except RequestError as e:
            raise ModelsFetchError(str(e)) from e
        except (KeyError, TypeError) as e:
            raise ModelsFetchError(f'Unexpected models response: {e}') from e

    def get_model_props(
        self,
        model_id: str,
    ) -> Model:
        """Returns model properties.

        Args:
            model_id: ID of model to fetch.

        Raises:
            ModelsFetchError: if failed to fetch or parse the model props.

        """
        try:
            props: LlamaCppServerProps = self._request_json(
                endpoint='/props',
                query_params={'model': model_id, 'autoload': 'false'},
                method='GET',
            )
        except RequestError as e:
            raise ModelsFetchError(str(e)) from e

        try:
            return Model(
                id=model_id,
                modalities=props['modalities'],
                context_window=props['default_generation_settings']['n_ctx'],
            )
        except KeyError as e:
            raise ModelsFetchError(f'missing expected fields: {e}')

    def display_model_progress(self) -> None:
        """Displays model loading progress."""
        request = self._build_request(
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
                        f'Loading {progress["current"]} {percent}%',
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

    def _request_json(
        self,
        endpoint: Endpoint,
        query_params: dict[str, Any] | None = None,
        method: Method = 'GET',
    ):
        request = self._build_request(
            endpoint=endpoint, query_params=query_params, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as res:
                return json.loads(res.read())
        except urllib.error.HTTPError as e:
            raise RequestError(_get_response_error_message(e)) from e
        except TimeoutError as e:
            raise RequestError('Request timed out') from e
        except (OSError, HTTPException) as e:
            raise RequestError(str(e) or type(e).__name__) from e
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise RequestError(f'Failed to decode the response: {e}') from e

    def _build_request(
        self,
        endpoint: Endpoint,
        data: bytes | None = None,
        query_params: dict[str, Any] | None = None,
        method: Method = 'GET',
    ) -> urllib.request.Request:
        if query_params is not None:
            params = urllib.parse.urlencode(query_params)
            url = f'{self.llama_server_url}{endpoint}?{params}'
        else:
            url = f'{self.llama_server_url}{endpoint}'

        request = urllib.request.Request(url, data=data, method=method)

        if self.api_key:
            request.add_header('Authorization', f'Bearer {self.api_key}')

        return request


def _get_response_error_message(error: urllib.error.HTTPError) -> str:
    try:
        json_data = error.read().decode('utf-8')
        data = json.loads(json_data)

        if err_message := data.get('error', {}).get('message'):
            return err_message

    except UnicodeDecodeError as e:
        logger.exception(e.reason)
    except json.JSONDecodeError:
        logger.exception('JSON decode error')

    return str(error)
