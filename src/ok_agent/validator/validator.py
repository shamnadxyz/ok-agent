from typing import Any

from ok_agent.validator.types import ArraySchema, JSONSchema, ObjectSchema, SchemaType

# Use exact types because Python treats bool as a subclass of int.
_JSON_TYPES: dict[SchemaType, tuple[type, ...]] = {
    'array': (list,),
    'boolean': (bool,),
    'integer': (int,),
    'number': (int, float),
    'object': (dict,),
    'string': (str,),
}


class ValidationError(Exception):
    """Raised when validation fails."""


def validate_object(data: object, schema: ObjectSchema) -> None:
    """Validate a JSON object and report all invalid fields together."""
    if not isinstance(data, dict):
        raise ValidationError('Expected a JSON object')

    properties = schema.get('properties', {})
    errors = []

    if schema.get('additionalProperties') is False:
        extra = [key for key in data if key not in properties]
        if extra:
            errors.append(f'Extra properties found: {", ".join(extra)}')

    missing = [key for key in schema.get('required', []) if key not in data]
    if missing:
        errors.append(f'missing required keys: {", ".join(missing)}')

    for name, field in properties.items():
        if name not in data:
            continue
        try:
            _validate_value(data[name], field)
        except ValidationError as e:
            errors.append(f'{name}: {e}')

    if errors:
        raise ValidationError('\n'.join(errors))


def validate_array(data: object, schema: ArraySchema) -> None:
    """Validate a JSON array and its items."""
    if not isinstance(data, list):
        raise ValidationError('Expected a JSON array')

    if len(data) < schema.get('minItems', 0):
        raise ValidationError(f'Expected at least {schema["minItems"]} items')

    if 'items' not in schema:
        return

    for index, item in enumerate(data):
        try:
            _validate_value(item, schema['items'])
        except ValidationError as e:
            raise ValidationError(f'item {index}: {e}') from e


def _matches_enum(value: object, choices: list[Any]) -> bool:
    return any(type(choice) is type(value) and choice == value for choice in choices)


def _validate_value(value: Any, schema: JSONSchema) -> None:
    if type(value) not in _JSON_TYPES[schema['type']]:
        raise ValidationError(f'expected {schema["type"]}')

    if schema['type'] == 'object':
        validate_object(value, schema)
        return
    if schema['type'] == 'array':
        validate_array(value, schema)
        return
    if schema['type'] == 'boolean':
        return

    if 'enum' in schema and not _matches_enum(value, schema['enum']):
        raise ValidationError(f'value must be one of: {schema["enum"]}')

    if schema['type'] == 'string':
        if 'minLength' in schema and len(value) < schema['minLength']:
            raise ValidationError(f'length must be at least: {schema["minLength"]}')
        if 'maxLength' in schema and len(value) > schema['maxLength']:
            raise ValidationError(f'length must not exceed: {schema["maxLength"]}')
    elif schema['type'] in ('integer', 'number'):
        if 'minimum' in schema and value < schema['minimum']:
            raise ValidationError(f'is lower than minimum: {schema["minimum"]}')
        if 'maximum' in schema and value > schema['maximum']:
            raise ValidationError(f'is greater than maximum: {schema["maximum"]}')
