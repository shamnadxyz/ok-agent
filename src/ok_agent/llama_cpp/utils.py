import json
import urllib.error
import urllib.parse
import urllib.request
from logging import getLogger
from typing import Any

from ok_agent.llama_cpp.types import Endpoint, Method

logger = getLogger(__name__)


def get_response_error_message(response: urllib.error.HTTPError) -> str:
    try:
        json_data = response.read().decode('utf-8')
        data = json.loads(json_data)

        return data.get('error', {}).get('message') or response.reason

    except UnicodeDecodeError as e:
        logger.exception(e.reason)
    except json.JSONDecodeError:
        logger.exception('JSON decode error')

    return response.reason


def build_request(
    llama_server_url: str,
    endpoint: Endpoint,
    api_key: str | None = None,
    data: bytes | None = None,
    query_params: dict[str, Any] | None = None,
    method: Method = 'GET',
) -> urllib.request.Request:
    if query_params is not None:
        params = urllib.parse.urlencode(query_params)
        url = f'{llama_server_url}{endpoint}?{params}'
    else:
        url = f'{llama_server_url}{endpoint}'

    request = urllib.request.Request(url, data=data, method=method)

    if api_key:
        request.add_header('Authorization', f'Bearer {api_key}')

    return request
