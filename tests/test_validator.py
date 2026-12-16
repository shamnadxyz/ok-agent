import unittest

from ok_agent.validator import (
    ArraySchema,
    JSONSchema,
    ObjectSchema,
    validate_array,
    validate_object,
)
from ok_agent.validator.validator import ValidationError


class ObjectValidationTestCase(unittest.TestCase):
    def test_rejects_non_objects_even_without_properties(self):
        for value in (None, 42, True, 'text', []):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                validate_object(value, {'type': 'object'})

    def test_property_types(self):
        cases: list[tuple[JSONSchema, object, object]] = [
            ({'type': 'boolean'}, False, 0),
            ({'type': 'integer'}, 0, True),
            ({'type': 'integer'}, 1, 1.5),
            ({'type': 'number'}, 1.5, False),
            ({'type': 'string'}, '', None),
            ({'type': 'array'}, [], {}),
            ({'type': 'object'}, {}, []),
        ]

        for field, valid, invalid in cases:
            with self.subTest(kind=field['type'], invalid=invalid):
                schema: ObjectSchema = {
                    'type': 'object',
                    'properties': {'value': field},
                }
                validate_object({'value': valid}, schema)
                with self.assertRaises(ValidationError):
                    validate_object({'value': invalid}, schema)

    def test_reports_missing_and_extra_keys_together(self):
        schema: ObjectSchema = {
            'type': 'object',
            'properties': {'path': {'type': 'string'}},
            'required': ['path'],
            'additionalProperties': False,
        }
        validate_object({'path': 'file.txt'}, schema)
        with self.assertRaises(ValidationError) as error:
            validate_object({'typo': 'file.txt'}, schema)

        self.assertIn('missing required keys: path', str(error.exception))
        self.assertIn('Extra properties found: typo', str(error.exception))

    def test_optional_fields_and_inclusive_bounds(self):
        schema: ObjectSchema = {
            'type': 'object',
            'properties': {
                'count': {'type': 'integer', 'minimum': 0, 'maximum': 2},
                'name': {'type': 'string', 'minLength': 1, 'maxLength': 2},
                'empty': {'type': 'string', 'maxLength': 0},
            },
        }
        validate_object({}, schema)
        validate_object({'count': 0, 'name': 'a', 'empty': ''}, schema)
        validate_object({'count': 2, 'name': 'ab'}, schema)

        cases = [
            ('count', -1),
            ('count', 3),
            ('name', ''),
            ('name', 'abc'),
            ('empty', 'x'),
        ]

        for field, value in cases:
            with (
                self.subTest(field=field, value=value),
                self.assertRaises(ValidationError),
            ):
                validate_object({field: value}, schema)

    def test_enum_requires_matching_value_and_type(self):
        schema: ObjectSchema = {
            'type': 'object',
            'properties': {
                'level': {'type': 'string', 'enum': ['INFO']},
                'rate': {'type': 'number', 'enum': [1, 2.5]},
            },
        }
        validate_object({'level': 'INFO', 'rate': 1}, schema)

        for data in ({'level': 'info'}, {'rate': 1.0}, {'rate': 3}):
            with self.subTest(data=data), self.assertRaises(ValidationError):
                validate_object(data, schema)


class ArrayValidationTestCase(unittest.TestCase):
    def test_requires_array_and_minimum_size_without_item_schema(self):
        schema: ArraySchema = {'type': 'array', 'minItems': 1}
        validate_array([1], schema)

        for value in ('text', []):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                validate_array(value, schema)

    def test_validates_nested_items(self):
        schema: ArraySchema = {
            'type': 'array',
            'items': {
                'type': 'object',
                'required': ['id'],
                'properties': {'id': {'type': 'integer', 'minimum': 1}},
            },
        }
        validate_array([{'id': 1}], schema)

        for item in (None, {}, {'id': 0}):
            with (
                self.subTest(item=item),
                self.assertRaisesRegex(ValidationError, 'item 1'),
            ):
                validate_array([{'id': 1}, item], schema)


if __name__ == '__main__':
    unittest.main()
