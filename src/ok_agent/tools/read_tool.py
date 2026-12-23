import base64
import sys
from itertools import islice
from pathlib import Path

from ok_agent.constants import MAX_IMAGE_BYTES, MAX_OUTPUT_LINES
from ok_agent.llama_cpp.types import Content
from ok_agent.tools.types import ArgumentFormat, FormatSpec, Tool
from ok_agent.validator import ObjectSchema

OVERFLOW = 'start_line is greater than the line count'
EMPTY = 'File is empty'

JPEG_HEADER = b'\xff\xd8\xff'
PNG_HEADER = b'\x89\x50\x4e\x47\x0d\x0a\x1a\x0a'
WEBP_HEADER = b'RIFF'

parameter_schema: ObjectSchema = {
    'type': 'object',
    'properties': {
        'path': {'type': 'string', 'description': 'Path to the file.'},
        'start_line': {
            'type': 'integer',
            'description': 'Line to start reading.',
            'minimum': 1,
        },
        'lines': {
            'type': 'integer',
            'description': 'Maximum number of lines to read.',
            'minimum': 1,
        },
    },
    'additionalProperties': False,
    'required': ['path'],
}


def _is_supported_image(file: Path) -> str | None:
    """Returns the MIME type of the image if supported."""
    if not file.is_file():
        return None

    with open(file, 'br') as f:
        header = f.read(16)

    if header.startswith(JPEG_HEADER):
        return 'image/jpeg'
    elif header.startswith(PNG_HEADER):
        return 'image/png'
    elif header.startswith(WEBP_HEADER) and header[8:12] == b'WEBP':
        return 'image/webp'

    return None


def read_file(
    path: str,
    start_line: int = 1,
    lines: int = MAX_OUTPUT_LINES,
) -> Content:
    """Read file content.

    Truncates file content greater than MAX_OUTPUT_LINES.

    Args:
        path: Path to the file.
        start_line: Line to start reading.
        lines: Number of lines to read.

    """
    file = Path(path)

    if not file.exists():
        return f"'{file.name}' no such file or directory"

    if not (file.is_file() or file.is_symlink()):
        return f"reading '{file.name}' is not supported"

    if start_line > sys.maxsize:
        return f'start_line must not exceed {sys.maxsize}'
    if lines > sys.maxsize:
        return f'lines must not exceed {sys.maxsize}'

    try:
        if mime_type := _is_supported_image(file):
            size = file.stat().st_size
            if size > MAX_IMAGE_BYTES:
                return (
                    f"image '{file.name}' too large: "
                    f'{size} bytes > {MAX_IMAGE_BYTES} limit'
                )
            image_bytes = file.read_bytes()
            data = base64.b64encode(image_bytes).decode('ascii')
            return [
                {
                    'type': 'image_url',
                    'image_url': {'url': f'data:{mime_type};base64,{data}'},
                }
            ]

        with open(file) as f:
            remaining = islice(f, start_line - 1, None)
            contents = list(islice(remaining, lines))
            if not contents:
                return EMPTY if start_line == 1 else OVERFLOW

            content = ''.join(contents)
            if f.read(1):
                end_line = start_line + len(contents) - 1
                return (
                    f'Showing lines: {start_line}-{end_line}'
                    f'\nContinue with start_line: {end_line + 1}'
                    f'\nContent:'
                    f'\n{content}'
                )

            return content

    except (UnicodeDecodeError, OSError) as e:
        return f"Failed to read '{file.resolve()}' {type(e).__name__} {e}"
    except TypeError as e:
        return f"Type Error '{file.name}' {type(e).__name__} {e}"


format_spec = FormatSpec(
    prefix='Read ',
    arguments={'path': ArgumentFormat()},
)

read_tool = Tool(
    name='read',
    description='Read the contents of a file. Supported image formats: png, jpeg, and webp.',
    parameters=parameter_schema,
    function=read_file,
    format_spec=format_spec,
)
