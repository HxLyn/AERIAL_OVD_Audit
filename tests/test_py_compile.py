"""Compile every Python file in the release without importing heavy dependencies."""
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = sorted((ROOT / 'code').rglob('*.py')) + sorted((ROOT / 'scripts').rglob('*.py'))
    for path in files:
        py_compile.compile(str(path), doraise=True)
    print('compiled', len(files), 'Python files')


if __name__ == '__main__':
    main()


def test_legacy_test_py_compile():
    main()
