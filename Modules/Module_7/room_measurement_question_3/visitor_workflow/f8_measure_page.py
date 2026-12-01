"""Measurement pages (Streamlit drawing only): the calculation button of Section 3.3, Step 4 (the processing state and the compact result or failure of the active measurement) and
Step 5 (the room dimensions, their consistency across frame sets and the optional comparison with measured dimensions).

Every rule lives elsewhere: readiness and the gate in ``f8_measurement`` (the backend's own input check), numbers and wording in ``f8_result_view`` / ``visitor_messages``.
This module imports neither the backend, nor Method J, nor the adapter.  The only call that can start a measurement is ``svc.measurement.start`` inside ``_start`` below, which is
reached from the click callback of the calculate button (``calculate``) and of Retry after a failure that is worth retrying, so it executes once per click, and which refuses while
the gate is closed.  There is no other route, query parameter, environment switch or callback.

The results state the dimensions and their consistency across frame sets.  They rate nothing and recommend nothing: the visitor decides.  Actual dimensions typed on Step 5 only enter
the error figures of that page and of its download; no calculation reads them.
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import f8_measurement as M
import f8_result_view as RVW
import f8_guided_text as GT
import f8_setup_figures as FIG
import f8_ui_text as UT
import f8_walls as W

ACCENT = "#C9363E"
CSS = """<style>
.f8m-title { font-size: 1.35rem; font-weight: 700; margin: 0.2rem 0 0.6rem; }
.st-key-f8i_m_actions button { min-height: 3rem; }
.st-key-f8i_m_actions > div { flex: 0 0 auto; width: auto; }
</style>"""
HIDE_STALE_CSS = UT.HIDE_STALE_CSS
CALCULATE = W.CALCULATE_LABEL["A"]
CALCULATE_B = W.CALCULATE_LABEL["B"]
SHOW_RESULT = "View Measurement Results"
RUNNING_TITLE = {"A": "Calculating Width and Height", "B": "Calculating Room Length"}
KEEP_OPEN = "Keep this page open. Do not refresh or close it while the measurement is running."
FAILED_TITLE = {"A": "Width and Height Measurement Could Not Be Completed", "B": "Room Length Measurement Could Not Be Completed"}
CANCEL = "Cancel Measurement"
REVIEW = "Review Boundaries"
REDO = "Redo Measurement"
TO_VIDEOS = "Return to Video Acquisition"
RETRY = "Retry Measurement"
VIEW_ROOM = "View Final Room Dimensions"
SD_NOTE = "A smaller standard deviation indicates greater consistency across frame sets, but does not necessarily indicate greater accuracy."
ROOM_SD_NOTE = "A smaller standard deviation indicates greater consistency, but not necessarily greater accuracy."
ROOM_SECTIONS = ("5.1 Estimated Room Dimensions", "5.2 Measurement Consistency", "5.3 Measurement Validation (Optional)")
SCHEMATIC_NOTE = "Schematic of the estimated dimensions, not to scale and not a 3D reconstruction of the room."
ACTUAL_INTRO = "Enter any dimension you measured physically to compare it with the estimate. The estimates do not change."
DASH = "—"
NOT_AVAILABLE = "Not available"
ROOM_KEY = "f8i_m_room"                        # which pair of results the visitor asked to see as the final room dimensions
REDO_KEY = "f8i_m_redo_ask"
CHANGED_NOTE = "Your inputs changed, so the previous result was cleared. Calculate again to use the updated inputs."
NO_RESULT_NOTE = "There is no current result for this measurement. Calculate it from Section 3.3."


def _go(sess, step):
    try:
        W.go(sess, st.session_state, step)
    except Exception as e:                                    # ServiceError: shown on the next render, never a traceback
        st.session_state["f8i_msg"] = str(e)


# ------------------------------------------------------------------ action
def _start(svc, sess) -> bool:
    """Start the measurement once (click callbacks only: a rerun never starts anything).  A refusal is shown on the next render."""
    try:
        svc.measurement.start(sess)
    except M.MeasurementError as e:
        st.session_state["f8i_m_err"] = str(e)
        return False
    st.session_state.pop("f8i_m_err", None)
    return True


def _label(sess) -> str:
    return CALCULATE_B if sess.active_wall == "B" else CALCULATE


def _repeatable(result) -> bool:
    """Whether the same inputs are worth calculating again: only a stopped or refused run (cancelled, busy, memory, time limit), never a measurement or a rejection of these inputs."""
    return not _accepted(result) and RVW.failure_card(result)["retry"]["kind"] == "again"


def calculate(svc, sess):
    """Click callback of the Section 3.3 button: validate the inputs again, open Step 4 and start ONE calculation.  A result already held for exactly these inputs is shown instead."""
    if sess.measurement.running:
        return
    try:
        svc.go_measure(sess)
    except Exception as e:                                    # ServiceError: shown on the next render, never a traceback
        st.session_state["f8i_msg"] = str(e)
        return
    held = svc.measurement.current(sess)                      # discards a result whose inputs changed
    if held is not None and not _repeatable(held):
        return
    if _start(svc, sess):
        sess.measurement.notes.clear()                        # the earlier result's replacement is the calculation that just started
    else:
        _go(sess, "frames")


def calculate_button(svc, sess, ready: bool, key: str):
    """The one primary button of Section 3.3."""
    if st.session_state.get("f8i_m_err"):
        st.error(st.session_state.pop("f8i_m_err"))
    held = svc.measurement.unchanged_result(sess) if ready else None
    if held is not None and not _repeatable(held):
        st.button(SHOW_RESULT, key=key, type="primary", on_click=calculate, args=(svc, sess))
    elif not svc.measurement.gate_open(sess):
        st.info(RVW.GATE_MESSAGE)
        st.button(_label(sess), key=key, type="primary", disabled=True)                    # no handler: the gate is a code constant, not a UI state
    else:
        st.button(_label(sess), key=key, type="primary", disabled=not ready or sess.measurement.running, on_click=calculate, args=(svc, sess))


def _running_body(svc, sess):
    """The live state of the running job (a fragment: only this part refreshes, so nothing of the earlier page stays behind).  When the job has ended the whole page is redrawn."""
    if not sess.measurement.running:
        st.rerun()
    job = sess.measurement.job
    st.markdown(f"<div class='f8i-working' role='status'><span class='f8i-spinner'></span>{RUNNING_TITLE[sess.active_wall]}</div>", unsafe_allow_html=True)
    st.markdown(f"**Elapsed time:** {UT.elapsed_clock(job.elapsed())}")
    st.caption(KEEP_OPEN)
    st.button(CANCEL, key="f8i_m_cancel", on_click=svc.measurement.cancel, args=(sess,), disabled=job.cancelled)


def _running(svc, sess):
    st.html(HIDE_STALE_CSS)
    every = 1.0 if st.session_state.get("f8i_m_autorefresh", True) else None
    st.fragment(_running_body, run_every=every)(svc, sess)


# ------------------------------------------------------------------ results
def _ask_new(): st.session_state["f8i_m_new_ask"] = True
def _cancel_new(): st.session_state.pop("f8i_m_new_ask", None)


def _do_new(svc, sess):
    st.session_state.pop("f8i_m_new_ask", None)
    sess.reset(svc.store, svc.room_store)                         # the same cleanup path as Start over: deletes this session's uploads, frames, boundaries and result
    sess.actual_cm = {}                                           # also for a session whose older ``reset`` predates this field


# ------------------------------------------------------------------ the result of ONE measurement
def _cm(mm, digits=1) -> str:
    return NOT_AVAILABLE if mm is None else f"{mm / 10.0:.{digits}f} cm"


def _show_room(svc, sess):
    st.session_state[ROOM_KEY] = room_token(sess)


def room_token(sess):
    """Identifies the pair of results now held by the two walls; a recalculated or discarded result gives a different token."""
    out = []
    for w in ("A", "B"):
        if w == sess.active_wall:
            out.append(sess.measurement.result)
        else:
            with sess.on_wall(w):
                out.append(sess.measurement.result)
    return None if any(r is None for r in out) else tuple(id(r) for r in out)


def showing_room(sess, ss) -> bool:
    """Whether the visitor asked for the final room dimensions of exactly the two results now held, both accepted."""
    token = ss.get(ROOM_KEY)
    if token is None or sess.measurement.running or token != room_token(sess):
        return False
    results = []
    for w in ("A", "B"):
        with sess.on_wall(w):
            results.append(sess.measurement.result)
    return all(_accepted(r) for r in results)


def _ask_redo(): st.session_state[REDO_KEY] = True
def _keep_result(): st.session_state.pop(REDO_KEY, None)


def _redo(sess):
    """Start THIS measurement again: its result, frames and boundaries are discarded and it returns to its video acquisition (its videos are kept and may be replaced).
    The calibration and the other measurement are untouched."""
    ss = st.session_state
    ss.pop(REDO_KEY, None)
    sess.measurement.discard()
    sess.close_frames()
    for k in [k for k in list(ss) if str(k).startswith(("f8i_fs_", "f8i_bd_", "f8i_an_", "f8i_tv_"))]:
        del ss[k]
    _go(sess, "room")


def _redo_confirmation(sess):
    what = "width and height" if sess.active_wall == "A" else "length"
    st.warning(f"Redo the {what} measurement? Its result, selected frames and boundaries are discarded. Its videos, the calibration and the other measurement are kept.")
    c = st.columns(2)
    c[0].button("Keep This Result", key="f8i_m_redo_no", width="stretch", on_click=_keep_result)
    c[1].button("Discard and Redo", key="f8i_m_redo_yes", type="primary", width="stretch", on_click=_redo, args=(sess,))


def render_result(svc, sess, result, *, other_accepted=False):
    """The compact result of the active measurement, with the visitor's choices: continue, review the boundaries, or redo it."""
    wall = sess.active_wall
    v = RVW.build_view(result, (svc.calibration_context(sess) or {}).get("baseline_source"))
    stats = RVW.frame_statistics(result)
    dims = (("Width", "width", "width_mm"), ("Height", "height", "height_mm")) if wall == "A" else (("Length", "width", "width_mm"),)      # a length is stored as its wall's horizontal value
    cells = [(f"Estimated {name}", _cm(None if v[key] is None else v[key]["mm"])) for name, key, _ in dims]
    cells.append(("Usable Frame Sets", f"{stats['usable']} of {stats['selected']}"))
    cols = st.columns(len(cells))
    for col, (label, value) in zip(cols, cells):
        col.metric(label, value, border=True)
    cols = st.columns(len(cells))
    for col, (name, _, field) in zip(cols, dims):
        col.metric(f"{name} Standard Deviation", _cm(stats["sd_mm"][field], 2), border=True)
    st.caption(f"Sample standard deviation of the usable frame sets. {SD_NOTE}")
    note = RVW.frame_set_note(stats)
    if note:
        st.caption(note)
    st.markdown(GT.RESULTS_LIMITATION)
    with st.container(horizontal=True, vertical_alignment="center", key="f8i_m_actions"):
        if other_accepted:
            st.button(VIEW_ROOM, key="f8i_m_view_room", type="primary", on_click=_show_room, args=(svc, sess))
        elif wall == "A":
            st.button(W.SECOND_WALL_ACTION, key="f8i_m_second_btn", type="primary", on_click=_second_wall, args=(sess,))
        else:
            st.button("Go to Width and Height Measurement", key="f8i_m_view_a", type="primary", on_click=_view_wall, args=(sess, "A"))
        st.button(REVIEW, key="f8i_m_change", on_click=_go, args=(sess, "frames"), help="Look at or correct the boundaries. Your videos and boundaries are kept.")
        st.button(REDO, key="f8i_m_redo", on_click=_ask_redo, help="Start this measurement again from its videos.")
    if st.session_state.get(REDO_KEY):
        _redo_confirmation(sess)


# ------------------------------------------------------------------ a measurement that could not be completed
_ISSUE_TEXT = {"CORNER_DIRECTION": "The reconstructed wall corners did not satisfy the existing verticality check."}
_ISSUE_UNIT = {"CORNER_DIRECTION": "°", "FLOOR_ANGLE": "°", "CORNER_OFF_FLOOR": " mm", "REG_RMS": " mm"}


def reconstruction_issues(three_view) -> list:
    """The failed reconstruction checks of a three-viewpoint result, one entry per check: [(sentence, [detail lines])].  Identical findings of several frame sets are listed once,
    with the viewpoint, the frame sets, the measured values and the limit exactly as recorded.  Advisory warnings are never included."""
    found: dict = {}
    for f in (three_view or {}).get("frames", []):
        for x in f.get("hard_failures", []):
            found.setdefault(x["code"], {}).setdefault(x.get("scope"), []).append((f["frame_set"], x.get("value"), x.get("limit"), x.get("meaning") or x.get("message")))
    out = []
    for code, scopes in found.items():
        unit = _ISSUE_UNIT.get(code, ""); details = []
        for scope, rows in scopes.items():
            name = f"Viewpoint {scope[1:]}" if isinstance(scope, str) and scope[:1] == "V" and scope[1:].isdigit() else None
            sets = ", ".join(str(r[0]) for r in rows)
            line = (f"{name} · " if name else "") + f"Frame Set{'s' if len(rows) > 1 else ''} {sets}"
            values = [r[1] for r in rows]; limit = rows[0][2]
            if all(isinstance(v, (int, float)) for v in values) and isinstance(limit, (int, float)):
                line += ": " + ", ".join(f"{v:.3g}{unit}" for v in values) + f" (limit {limit:g}{unit})"
            details.append(line)
        out.append((_ISSUE_TEXT.get(code) or next(iter(scopes.values()))[0][3], details))
    return out


def _render_failure(svc, sess, result):
    v = RVW.build_view(result, (svc.calibration_context(sess) or {}).get("baseline_source"))
    f = v["failure"]
    st.markdown(f"<div class='f8m-title'>{FAILED_TITLE[sess.active_wall]}</div>", unsafe_allow_html=True)
    t = v.get("three_view")
    stats = RVW.frame_statistics(result)
    usable = t["frames_usable"] if t is not None and t.get("frames_usable") is not None else stats["usable"]
    issues = reconstruction_issues(t)
    if t is not None and f["code"] == "THREE_VIEW_INSUFFICIENT_EVIDENCE":
        st.metric("Usable Frame Sets", f"{usable} of {stats['selected']}", border=True)
        lead = "None of the frame sets passed" if not usable else f"Only {usable} frame set passed"
        st.error(f"{lead} the existing reconstruction checks. At least two usable frame sets are required.")
    else:
        if v["state"] != RVW.DONE_FAILED:
            st.markdown(f"**{v['label']}**")                  # busy, memory, time limit or changed inputs: nothing was concluded about the room
        st.error(f["what"] + (f" {f['next_step']}" if f["next_step"] else ""))
    for sentence, details in issues:
        st.markdown(f"**{sentence}**" + "".join(f"\n- {d}" for d in details))
    st.caption("No dimension is reported.")
    gate = svc.measurement.gate_open(sess)
    with st.container(horizontal=True, vertical_alignment="center", key="f8i_m_actions"):
        steps = [a["step"] for a in f["actions"]]
        if f["retry"]["kind"] == "again" and gate:
            st.button(RETRY, key="f8i_m_retry", type="primary", disabled=sess.measurement.running, on_click=_start, args=(svc, sess))
        if "home" in steps:
            st.button("Go to the Calibration", key="f8i_m_retry_home", on_click=_go, args=(sess, "home"))
        st.button(REVIEW, key="f8i_m_review", type="primary" if f["retry"]["kind"] != "again" else "secondary", on_click=_go, args=(sess, "frames"))
        st.button(TO_VIDEOS, key="f8i_m_videos", on_click=_go, args=(sess, "room"))


def _second_wall(sess):
    try:
        W.start_second_wall(sess, st.session_state)
    except Exception as e:
        st.session_state["f8i_msg"] = str(e)


def _view_wall(sess, wall):
    try:
        W.switch_wall(sess, st.session_state, wall, "measure")
    except Exception as e:
        st.session_state["f8i_msg"] = str(e)


def _change_wall(sess, wall):
    try:
        W.switch_wall(sess, st.session_state, wall, "frames")
    except Exception as e:
        st.session_state["f8i_msg"] = str(e)


def _accepted(r) -> bool:
    return r is not None and RVW.result_state(r) in (RVW.DONE_OK, RVW.DONE_WARN)


def _wall_result(svc, sess, wall):
    """The CURRENT result of ``wall`` (None when it has none or its inputs changed).  Reading the other wall swaps its data in and back; no widget state is touched."""
    if wall == sess.active_wall:
        return svc.measurement.current(sess)
    with sess.on_wall(wall):
        return svc.measurement.current(sess)


def _consistency(ra, rb):
    c = RVW.room_consistency(ra, rb)
    st.table(pd.DataFrame([{"Dimension": x["name"], "Standard deviation": _cm(x["sd_mm"], 2), "Frame sets used": f"{x['usable']} of {x['selected']}"} for x in c]).set_index("Dimension"))
    st.caption(ROOM_SD_NOTE)
    for names, x in (("Width and height", c[0]), ("Length", c[1])):
        note = RVW.frame_set_note(x)
        if note:
            st.caption(f"{names}: {note}")


def _keep_actual(sess, key, widget):
    sess.actual_cm[key] = st.session_state[widget]


def _validation(sess, dims) -> dict:
    """The optional inputs (empty at first, kept with the room experiment) and the comparison for the valid ones.  Returns {dimension key: actual cm} of the valid entries."""
    st.write(ACTUAL_INTRO)
    valid = {}
    for col, m in zip(st.columns(len(dims)), dims):
        name = m["label"].replace("Room ", ""); widget = f"f8i_m_actual_{m['key']}_{sess.epoch}"
        if widget not in st.session_state:
            st.session_state[widget] = sess.actual_cm.get(m["key"])
        with col:
            value = st.number_input(f"Actual {name} (cm)", value=None, step=1.0, format="%.2f", key=widget, on_change=_keep_actual, args=(sess, m["key"], widget))
            if value is not None and RVW.valid_actual(value) is None:
                st.error(f"Actual {name.lower()} must be a number greater than 0 cm.")
        if RVW.valid_actual(value) is not None:
            valid[m["key"]] = float(value)
    rows = RVW.validation_rows(dims, valid)
    if rows:
        st.table(pd.DataFrame([{"Dimension": r["name"], "Estimated (cm)": f"{r['estimated_cm']:.2f}", "Actual (cm)": f"{r['actual_cm']:.2f}",
                                "Absolute Error (cm)": f"{r['absolute_error_cm']:.2f}", "Absolute Percentage Error (%)": f"{r['percentage_error']:.2f}"} for r in rows]).set_index("Dimension"))
    return valid


def render_room(svc, sess, ra, rb):
    """Step 5.  The page header (heading, "Step 5" subtitle and workflow indicator) is drawn by the pages module."""
    src = (svc.calibration_context(sess) or {}).get("baseline_source")
    dims = RVW.room_view(ra, rb, src)["dimensions"]
    values = {m["key"]: _cm(m["value"]["mm"]) for m in dims}
    with st.container(border=True, key="f8i_room_estimates"):
        st.subheader(ROOM_SECTIONS[0], anchor=False)
        for col, m in zip(st.columns(len(dims)), dims):
            col.metric(m["label"], values[m["key"]], border=True)
        with st.container(horizontal_alignment="center", key="f8i_room_schematic"):
            st.image(FIG.room_result_svg(values["room_width"], values["room_length"], values["room_height"]), width=520)
        st.caption(SCHEMATIC_NOTE, text_alignment="center")
    with st.container(border=True, key="f8i_room_consistency"):
        st.subheader(ROOM_SECTIONS[1], anchor=False)
        _consistency(ra, rb)
    with st.container(border=True, key="f8i_room_validation"):
        st.subheader(ROOM_SECTIONS[2], anchor=False)
        actual = _validation(sess, dims)
    st.markdown(GT.RESULTS_LIMITATION)
    doc = RVW.room_summary_document(ra, rb, src, actual_cm=actual)
    with st.container(horizontal=True, vertical_alignment="center", key="f8i_m_actions"):
        if doc is not None:
            st.download_button("Download Results", json.dumps(doc, indent=1).encode(), file_name="room_measurement_summary.json", mime="application/json", key="f8i_m_dl",
                               type="primary", icon=":material/download:", help="Numbers only. No video or frames are included.")
        st.button("Review Width and Height Boundaries", key="f8i_m_change_a", icon=":material/edit:", on_click=_change_wall, args=(sess, "A"))
        st.button("Review Length Boundaries", key="f8i_m_change_b", icon=":material/edit:", on_click=_change_wall, args=(sess, "B"))
        st.button("New Measurement", key="f8i_m_new", icon=":material/add:", on_click=_ask_new)
    if st.session_state.get("f8i_m_new_ask"):
        st.warning("Start a new measurement? This deletes the calibration, uploaded videos, frames, boundaries and results of both measurements. Download your results first if you want to keep them.")
        c = st.columns(2)
        c[0].button("Yes, start a new measurement", key="f8i_m_new_yes", type="primary", width="stretch", on_click=_do_new, args=(svc, sess))
        c[1].button("Cancel", key="f8i_m_new_no", width="stretch", on_click=_cancel_new)


def _expired_note(sess):
    """Say which walls show a result whose uploaded videos are gone."""
    walls = []
    for w in ("A", "B"):
        with sess.on_wall(w):
            if sess.measurement.result is not None and sess.measurement.inputs_expired:
                walls.append(W.WALL_HEADING[w])
    if walls:
        names = " and ".join(walls)
        st.info(f"The uploaded videos of the {names} have expired. The result calculated from them is kept for this session. To recalculate or change boundaries, upload those "
                "videos again and mark the boundaries again; new uploads replace that result.")


# ------------------------------------------------------------------ the page
def render_measure(svc, sess):
    st.html(CSS)
    rec = sess.measurement
    if svc.calibration_context(sess) is None:
        st.warning("There is no accepted calibration in this session.")
        st.button("Go to the calibration", key="f8i_ms_cal", on_click=_go, args=(sess, "home"))
        return
    if rec.running:
        _running(svc, sess)
        return
    result = svc.measurement.current(sess)                # may discard a stale result (and add a note), so it runs before the notes are shown
    noted = bool(rec.notes)
    for n in list(rec.notes):
        st.info(CHANGED_NOTE if "changed" in n or "discarded" in n else n)
    rec.notes.clear()
    second = sess.active_wall == "B"
    other = _wall_result(svc, sess, "A" if second else "B")
    _expired_note(sess)
    if _accepted(result):
        if _accepted(other) and showing_room(sess, st.session_state):
            render_room(svc, sess, *((other, result) if second else (result, other)))          # both measured: the room page
        else:
            render_result(svc, sess, result, other_accepted=_accepted(other))
        return
    if result is not None:
        _render_failure(svc, sess, result)               # the actual reason and the ways to continue
        return
    # nothing to show (for example the result was discarded because its inputs changed): back to Section 3.3, where the calculation is started
    st.session_state.setdefault("f8i_msg", CHANGED_NOTE if noted else NO_RESULT_NOTE)
    for step in ("frames", "room"):
        try:
            sess.go(step)
        except Exception:
            continue
        st.rerun()
    st.info(NO_RESULT_NOTE)
    st.button("Go to the room videos", key="f8i_ms_room", on_click=_go, args=(sess, "room"))
