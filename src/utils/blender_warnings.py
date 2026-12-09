import contextlib
from collections.abc import Iterator

import bpy

_shown_warning_keys: set[str] = set()


@contextlib.contextmanager
def warn_on_error(message: str, *exceptions: type[BaseException]) -> Iterator[None]:
    try:
        yield
    except exceptions as error:
        if message in _shown_warning_keys:
            return
        _shown_warning_keys.add(message)
        text = f"{message}: {error}" if str(error) else message
        print(f"[XV2 Warning] {text}")

        window_manager = getattr(bpy.context, "window_manager", None)
        if window_manager is None:
            return

        def draw(self, _context):
            self.layout.label(text=text)

        try:
            window_manager.popup_menu(draw, title="XV2 Warning", icon="ERROR")
        except (AttributeError, RuntimeError, TypeError):
            return
