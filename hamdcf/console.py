"""Chinese diagnostics that stay readable on a GBK/ASCII terminal and on a bytes-safe log.

Every user-facing message goes through `emit`. On a Chinese Windows console the text is native;
on a non-UTF-8 terminal (or redirected log) characters the encoding cannot represent are
written as `\\uXXXX` escapes instead of crashing, and the raw console-code-page bytes are
saved separately (`<label>.cp936.log`) so nothing is lost.
"""
import locale
import os
import shutil
import sys

_STREAM = sys.stdout


def set_stream(stream):
    global _STREAM
    _STREAM = stream


def _portable(text, encoding):
    try:
        text.encode(encoding)
        return text
    except (UnicodeEncodeError, LookupError):
        return ''.join(c if _fits(c, encoding) else f'\\u{ord(c):04X}' for c in text)


def _fits(character, encoding):
    try:
        character.encode(encoding)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def encoding():
    return getattr(_STREAM, 'encoding', None) or locale.getpreferredencoding(False) or 'utf-8'


def emit(text=''):
    """Print one line (or a block); never raise on encodings."""
    for line in str(text).split('\n'):
        print(_portable(line, encoding()), file=_STREAM, flush=True)


def mirror_stream(path, encoding_name='cp936'):
    """A tee sink that writes the same text in a legacy code page to a separate file."""
    class Encoded:
        encoding = encoding_name
        closed = False

        def __init__(self, handle):
            self.handle = handle

        def write(self, text):
            self.handle.write(_portable(text, encoding_name))
            self.handle.flush()
            return len(text)

        def flush(self):
            self.handle.flush()

        def isatty(self):
            return False

    return Encoded(open(path, 'w', encoding=encoding_name, errors='strict', newline='\n'))


def progress_lines(current, total, width=28):
    total = max(int(total), 1)
    filled = int(width * current / total)
    return f'[{"#" * filled}{"." * (width - filled)}] {current}/{total}'


def terminal_columns(default=100):
    try:
        return shutil.get_terminal_size((default, 24)).columns
    except OSError:
        return default


def cpu_count():
    return os.cpu_count() or 1
