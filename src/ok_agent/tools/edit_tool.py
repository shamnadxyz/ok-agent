from logging import getLogger
from pathlib import Path

from ok_agent.tools.types import ArgumentFormat, FormatSpec, Tool
from ok_agent.validator import ObjectSchema

logger = getLogger(__name__)

parameter_schema: ObjectSchema = {
    'type': 'object',
    'properties': {
        'path': {
            'type': 'string',
            'description': 'Path to the file.',
            'minLength': 1,
        },
        'old_string': {
            'type': 'string',
            'description': 'Exact string to be replaced.',
            'minLength': 1,
        },
        'new_string': {
            'type': 'string',
            'description': 'String to replace the old_string.',
            'minLength': 1,
        },
    },
    'additionalProperties': False,
    'required': ['path', 'old_string', 'new_string'],
}


def edit_file(path: str, old_string: str, new_string: str) -> str:
    file = Path(path)

    if not file.exists():
        return f"File '{file.name}' does not exist"

    if not file.is_file():
        return f"editing '{file.name}' is not supported"

    try:
        file_content = file.read_text(encoding='utf-8')

    except (UnicodeDecodeError, OSError) as e:
        return f"Failed to edit the file '{file.name}' : {type(e).__name__}: {e}"

    if old_string == new_string:
        return 'old_string and new_string cannot be the same'

    count = file_content.count(old_string)

    if count == 0:
        return 'old_string does not have a match in the file'

    if count > 1:
        return 'old_string must be unique'

    updated_content = file_content.replace(old_string, new_string, count=1)

    try:
        file.write_text(updated_content, encoding='utf-8')
        return f"edit success: '{file.name}'"

    except OSError as e:
        return f"Failed to edit the file '{file.name}' : {type(e).__name__}: {e}"
    except TypeError as e:
        return f'Type Error: {type(e).__name__}: {e}'


format_spec = FormatSpec(
    prefix='Edit ',
    arguments={
        'path': ArgumentFormat(),
        'old_string': ArgumentFormat(style='ERROR'),
        'new_string': ArgumentFormat(style='OK'),
    },
)


edit_tool = Tool(
    name='edit',
    description='Edit a file contents.',
    parameters=parameter_schema,
    function=edit_file,
    format_spec=format_spec,
)
