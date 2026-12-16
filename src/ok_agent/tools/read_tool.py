import base64
from pathlib import Path

from ok_agent.constants import MAX_OUTPUT_LINES
from ok_agent.llama_cpp.types import Content
from ok_agent.tools.types import ArgumentFormat, FormatSpec, Tool
from ok_agent.validator import ObjectSchema

OVERFLOW = 'start_line is greater than the line count'
EMPTY = 'File is empty'

parameter_schema: ObjectSchema = {
    'type': 'object',
    'properties': {
        'path': {
            'type': 'string',
        },
        'start_line': {
            'type': 'integer',
            'description': 'Line to start reading.',
            'minimum': 1,
        },
        'lines': {
            'type': 'integer',
            'description': 'Number of lines to read.',
            'minimum': 1,
        },
    },
    'additionalProperties': False,
    'required': ['path'],
}


def _is_supported_image(file: Path) -> str | None:
    """Returns the mime type if file is supported image."""
    if not file.is_file() or not file.exists():
        return None

    IMAGE_SIGNATURES = {
        'image/png': b'\x89\x50\x4e\x47\x0d\x0a\x1a\x0a',
        'image/jpeg': b'\xff\xd8\xff',
        'image/webp': b'WEBP',
    }

    with open(file, 'br') as f:
        header = f.read(16)
        for mime, signature in IMAGE_SIGNATURES.items():
            if signature in header:
                return mime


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

    if mime_type := _is_supported_image(file):
        image_bytes = file.read_bytes()
        data = base64.b64encode(image_bytes).decode('ascii')
        return [
            {
                'type': 'image_url',
                'image_url': {'url': f'data:{mime_type};base64,{data}'},
            }
        ]

    try:
        with open(file) as f:
            contents = []

            if start_line > 1:
                lines_to_skip = start_line - 1
                for _ in range(lines_to_skip):
                    line = f.readline()
                    if not line:
                        return OVERFLOW

            line = f.readline()
            if not line:
                return EMPTY if start_line == 1 else OVERFLOW
            contents.append(line)

            while len(contents) < lines:
                line = f.readline()
                if not line:
                    break
                contents.append(line)

            next_content = f.read(1)

            content = ''.join(contents)

            line_count = len(contents)

            end_line = line_count + max(0, start_line - 1)

            if next_content:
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
    description='Read files. Supported image formats: png, jpeg, and webp.',
    parameters=parameter_schema,
    function=read_file,
    format_spec=format_spec,
)
