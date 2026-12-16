import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ok_agent.tools.read_tool import read_file


class ReadFilePaginationTestCase(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        file = Path(directory.name) / 'example.txt'
        file.write_text('one\ntwo\nthree', encoding='utf-8')
        self.path = str(file)

    def test_oversized_argument_reports_limit(self):
        for name in ('start_line', 'lines'):
            with self.subTest(name=name):
                result = read_file(self.path, **{name: sys.maxsize + 1})
                self.assertEqual(result, f'{name} must not exceed {sys.maxsize}')

    def test_maximum_page_size_with_offset(self):
        result = read_file(self.path, start_line=2, lines=sys.maxsize)

        self.assertEqual(result, 'two\nthree')

    def test_exact_page_has_no_continuation(self):
        result = read_file(self.path, lines=3)

        self.assertEqual(result, 'one\ntwo\nthree')

    def test_one_remaining_line_shows_continuation(self):
        result = read_file(self.path, lines=2)

        self.assertEqual(
            result,
            'Showing lines: 1-2\nContinue with start_line: 3\nContent:\none\ntwo\n',
        )

    def test_page_starting_mid_file_uses_absolute_line_numbers(self):
        result = read_file(self.path, start_line=2, lines=1)

        self.assertEqual(
            result,
            'Showing lines: 2-2\nContinue with start_line: 3\nContent:\ntwo\n',
        )

    def test_last_page_returns_remaining_text(self):
        result = read_file(self.path, start_line=3, lines=2)

        self.assertEqual(result, 'three')


if __name__ == '__main__':
    unittest.main()
