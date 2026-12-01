"""The one style of every REQUIRED confirmation checkbox (a statement that completes a section or unlocks the next step).  Optional checkboxes and display toggles do not use it.

Presentation only: the widget, its key, its callback and every rule about it are the caller's, unchanged.  Colours are neutral or the accent, so the row reads in dark and light themes."""
from __future__ import annotations

import streamlit as st

ACCENT = "#C9363E"
KEY_PREFIX = "f8i_confirm_"
_BOX = f'[class*="st-key-{KEY_PREFIX}"] [data-testid="stCheckbox"]'
CSS = f"""<style>
{_BOX}, {_BOX} > label {{ width: 100%; box-sizing: border-box; }}
{_BOX} > label {{ display: flex; align-items: center; gap: 0.4rem; padding: 0.8rem 1.1rem; border: 1.5px solid rgba(154, 161, 172, 0.6); border-radius: 12px; cursor: pointer;
    transition: border-color 0.15s ease, background-color 0.15s ease; }}
{_BOX} > label:hover {{ border-color: {ACCENT}; }}
{_BOX} > label:has(input:checked) {{ border-color: {ACCENT}; background: rgba(201, 54, 62, 0.09); }}
{_BOX} > label:has(input:focus-visible) {{ outline: 3px solid {ACCENT}; outline-offset: 2px; }}
{_BOX} > label:has(input:disabled) {{ opacity: 0.6; cursor: default; border-color: rgba(154, 161, 172, 0.6); }}
{_BOX} > label > div:not([data-testid="stWidgetLabel"]) {{ transform: scale(1.3); margin: 0 0.35rem 0 0.15rem; }}
{_BOX} [data-testid="stWidgetLabel"] p {{ font-size: 1.1rem; font-weight: 700; line-height: 1.4; }}
</style>"""


def checkbox(label: str, key: str, **kwargs) -> bool:
    """``st.checkbox(label, key=key, ...)`` inside the confirmation row."""
    with st.container(key=f"{KEY_PREFIX}{key}"):
        return st.checkbox(label, key=key, width="stretch", **kwargs)
