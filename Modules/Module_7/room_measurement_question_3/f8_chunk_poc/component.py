"""The chunk-upload component (static frontend, no build step; same approach as Module 7's corner_drag component)."""
from pathlib import Path

import streamlit.components.v1 as components

_component = components.declare_component("f8_chunk_uploader", path=str(Path(__file__).parent / "frontend"))


def chunk_uploader(chunk_size: int, max_file_bytes: int, ack, epoch: int, key: str, slot: str | None = None, label: str | None = None, theme: str | None = None, hide_idle_hint: bool = False, variant: str | None = None, stored: dict | None = None):
    """Renders the file picker + progress UI. Returns the browser's latest message (dict) or None.
    ``ack`` is the server's answer to the previous message; ``epoch`` changes to reset the widget.
    ``theme`` ('dark' | 'light' | None): None follows the OS preference (the original upload component); the always-dark visitor app passes 'dark'.
    ``hide_idle_hint`` (default False) blanks the initial technical hint text for visitor-facing pages; nothing else changes.
    ``variant="card"`` (default None) draws the upload box as a card; it changes presentation only (the transfer protocol is the same).  ``stored`` (card only) is what the server holds
    for this slot, ``{name, size, state}`` or None: the card shows a verified file only when the server says ``state == "complete"`` (``"rejected"`` and ``"checking"`` show the
    held file without that mark).
    ``slot`` ('left' | 'right' | None) is sent with the init message: the SERVER decides what the slot means, never the file name."""
    card = {} if variant is None else dict(variant=variant, stored=stored)
    return _component(**card, chunk_size=int(chunk_size), max_file_bytes=int(max_file_bytes), ack=ack, epoch=int(epoch), slot=slot, label=label, theme=theme, hide_idle_hint=bool(hide_idle_hint), key=key, default=None)
