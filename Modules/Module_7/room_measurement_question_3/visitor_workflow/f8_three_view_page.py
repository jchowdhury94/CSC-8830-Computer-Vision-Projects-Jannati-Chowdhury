"""Three-viewpoint page: 3.1 automatic frame sets, 3.2 the marking of the required boundaries, 3.3 review.  Streamlit drawing only; every rule lives in ``three_view_workflow``.

It reuses the existing annotation components: the crop-based zoom / pan and the exactly invertible click -> original-pixel mapping of ``annotation_ui.core`` (``f1``), the shared
compact viewport with the magnified precision panel (``f8_precision``), the section cards and frame previews of the two-viewpoint page, and the shared sandboxed preview / extraction
worker.  Session-state keys all start with ``f8i_tv_`` (parked per wall by ``f8_walls``).  A point is stored in the ORIGINAL full-resolution, lens-distorted frame before anything else
happens; previews are reduced copies for display only.  Nothing here matches features or measures.

The frame sets are the workflow's automatic proposal (frames spread evenly through the recordings, the same number in all six videos) and are read at full quality
automatically; the visitor no longer edits frame numbers or confirms the frames.
"""
from __future__ import annotations

import streamlit as st

import f8_frames_page as FP
import f8_measure_page as MP
import f8_precision as PA
import f8_ui_text as UT
import f8_visitor_service as S
import f8_walls as WL
import room_frames as RF
import three_view_workflow as TVW

f1 = S.F.f1core
STATUS_ICON = {"marked": "ok", "unavailable": "warn", "partial": "edit", "pending": "edit", "empty": "todo", "stale": "bad"}
STATUS_TEXT = {"marked": "accepted", "unavailable": "not visible", "partial": "only one point", "pending": "not accepted yet", "empty": "not marked", "stale": "mark again"}
RESOLVED = ("marked", "unavailable")             # nothing more is asked for such a boundary
COPY = "Use Points from Frame Set 1"
NOT_VISIBLE = "Not Visible in This Frame"
KIND = {"vertical": "corner", "horizontal": "ceilF"}
HEIGHT_NOTE = "Required for the height. If it is not visible, this frame set cannot be used."
END_TEXT = {1: "This is the corner at the left end of the wall.", 3: "This is the corner at the right end of the wall."}


def _flash(msg):
    st.session_state["f8i_tv_msg"] = msg


def _try(fn, *a, **k):
    try:
        return fn(*a, **k)
    except RF.WorkflowError as e:
        _flash(str(e))


def _go_safe(sess, step):
    try:
        sess.go(step)
    except S.ServiceError as e:
        st.session_state["f8i_msg"] = str(e)


def _auto_extract(wf):
    """Read the proposed frame sets at full quality once (no visitor confirmation).  A failure is remembered with its reason and shown until Try again; never retried in a loop."""
    rec = st.session_state.setdefault("f8i_tv_auto", {})
    if wf.confirmed or id(wf) in rec:
        return
    with st.spinner("Selecting the frames automatically…"):
        try:
            wf.extract_frames()
        except (RF.WorkflowError, S.ServiceError) as e:
            rec[id(wf)] = str(e)


def accepted_count(wf) -> tuple:
    """(accepted boundaries, requested boundaries) over all selected frame sets."""
    walk = _walk(wf)
    return sum(wf.line_status(i, n) == "marked" for i, n in walk), len(walk)


def step_states(wf, rd) -> dict:
    """3.2 is "done" only when EVERY boundary of every selected frame set is accepted; "ready" means enough frame sets are ready for measurement while annotations remain."""
    s1 = bool(wf.confirmed)
    done, total = accepted_count(wf)
    s2 = "locked" if not s1 else "done" if done == total else "ready" if rd["ready"] else "active"
    return {1: "done" if s1 else "active", 2: s2, 3: "active" if s1 and rd["ready"] else "locked"}


def partial_notice(ready: int, n_sets: int) -> str:
    rest = n_sets - ready
    return (f"{ready} of {n_sets} frame sets are ready for measurement. You may continue with the completed frame sets or finish annotating the remaining frame set{'' if rest == 1 else 's'}.")


def render_frames_3(svc, sess):
    ss = st.session_state
    stt = svc.frame_state(sess)
    top = st.container(key="f8i_tv_top")
    with top:
        for n in sess.frame_notes:
            st.warning(n)
    sess.frame_notes.clear()
    if stt["state"] == "no_calibration":
        st.warning("There is no accepted calibration in this session. Go back and accept a calibration first."); return
    if stt["state"] in ("expired", "not_ready"):
        st.error("Your room videos are no longer usable here." if stt["state"] == "expired" else "Your room videos are not all valid.")
        for p in stt["problems"]:
            st.markdown(UT.line("bad", p))
        st.button("Upload the videos again", key="f8i_tv_reup", type="primary", on_click=lambda: _go_safe(sess, "room")); return
    wf = stt["workflow"]; ctx = svc.calibration_context(sess)
    _auto_extract(wf)
    with top:
        if ss.get("f8i_tv_msg"):
            st.warning(ss.pop("f8i_tv_msg"))
        FP.calibration_notice(sess, ctx)
    rd = wf.readiness()
    states = step_states(wf, rd)
    lock3 = (rd["missing"][-1] if rd["missing"] else None)
    for n in (1, 2, 3):
        state = states[n]
        with st.container(border=True, key=f"f8i_stepbox_t{n}"):                       # the same section cards as the two-viewpoint page
            with st.container(key=f"f8i_stmark_t{n}_{state}"):
                FP._fs_head(n, state, lock=(f"Locked. {lock3}" if n == 3 and lock3 and wf.confirmed else None), note=("{} of {} boundaries accepted".format(*accepted_count(wf)) if state == "ready" else None))
            if state == "locked":
                continue
            if n == 1:
                _step1(svc, sess, wf)
            elif n == 2:
                _step2(svc, sess, wf)
            else:
                _step3(svc, sess, wf, rd)
        if n == 2:
            FP.scroll_if_requested("f8i_stepbox_t2")


# ------------------------------------------------------------------ 3.1 · frames (automatic)
def _step1(svc, sess, wf):
    ss = st.session_state; err = ss.get("f8i_tv_auto", {}).get(id(wf))
    if not wf.confirmed:
        if err:
            st.markdown(UT.line("bad", "The frames could not be selected automatically."))
            st.markdown(f"**Reason:** {err}")
            st.markdown(f"**What to do:** check that all {len(TVW.SLOTS)} videos are valid and recorded at the calibrated size, then try again.")
            if st.button("Try again", key="f8i_tv_retry", type="primary"):
                ss["f8i_tv_auto"].pop(id(wf), None); st.rerun()
        return
    st.markdown(UT.line("ok", f"{wf.n_sets} frame sets have been selected automatically, spread evenly through the recordings."))
    FP.frame_metrics(wf.n_sets, len(TVW.SLOTS), sum(1 for i in range(wf.n_sets) for s in TVW.SLOTS if (i, s) in wf.full))
    for m in wf.duplicate_frames():
        st.markdown(UT.line("warn", m))
    if st.toggle("View Selected Frames", key="f8i_tv_frames_view"):
        def previews(i):
            pv = wf.preview_set(i)
            return {(v, side): (pv[f"p{v}_{side}"], wf.sets[i][f"p{v}_{side}"]) for v in TVW.VIEWPOINTS for side in RF.SIDES}
        FP.frame_set_previews("f8i_tv_pvset", wf.n_sets, len(TVW.VIEWPOINTS), previews)


# ------------------------------------------------------------------ 3.2 · boundaries
def _toolbar(views, vkey, full_wh, vs):
    def zoom(f): views[vkey] = f1.zoom_by(full_wh, vs, f)
    def pan(dx, dy): views[vkey] = f1.pan_by(full_wh, vs, dx, dy)
    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", wrap=False, gap="xsmall", key="f8i_bd_toolbar"):     # the same compact toolbar style
        if vs.zoom > 1:
            for j, (lab, dx, dy, tip) in enumerate((("←", -0.25, 0, "Pan left"), ("→", 0.25, 0, "Pan right"), ("↑", 0, -0.25, "Pan up"), ("↓", 0, 0.25, "Pan down"))):
                st.button(lab, key=f"f8i_tv_pn{j}", on_click=pan, args=(dx, dy), help=tip)
        st.button("−", key="f8i_tv_zo", on_click=zoom, args=(0.5,), disabled=vs.zoom <= f1.ZOOM_MIN, help="Zoom out")
        st.button("+", key="f8i_tv_zi", on_click=zoom, args=(2.0,), disabled=vs.zoom >= f1.ZOOM_MAX, help="Zoom in")
        st.button("Fit", key="f8i_tv_rv", on_click=lambda: views.pop(vkey, None), help="Fit the whole image")


def _walk(wf):
    return [(i, n) for i in range(wf.n_sets) for n in wf.task_lines]


def _apply(wf, i, line, action):
    """Apply a precision-panel action to the ONE stored line (original full-resolution, distorted pixels), with the workflow's own validation."""
    if action[0] == "add":
        return wf.click(i, line, action[1], action[2])
    return wf.move_point(i, line, action[1], action[2], action[3])


def _resolved(wf, walk) -> bool:
    return all(wf.line_status(i, n) in RESOLVED for i, n in walk)


def _advance(wf, walk, idx):
    """After a boundary was accepted or marked as not visible: the next one; after the last one (or a single correction from 3.3) move to Section 3.3."""
    ss = st.session_state
    single = ss.pop("f8i_tv_return", None) == walk[idx]
    if _resolved(wf, walk) and (single or idx == len(walk) - 1):
        ss.pop("f8i_tv_editing", None)
        if wf.readiness()["ready"]:
            FP.request_scroll("f8i_stepbox_t3")
    elif idx < len(walk) - 1:
        ss["f8i_tv_idx"] = idx + 1
    else:
        ss["f8i_tv_idx"] = next(k for k, (i, n) in enumerate(walk) if wf.line_status(i, n) not in RESOLVED)


def _step2(svc, sess, wf):
    ss = st.session_state
    walk = _walk(wf); total = len(walk); idx = min(max(int(ss.get("f8i_tv_idx", 0)), 0), total - 1); ss["f8i_tv_idx"] = idx
    if _resolved(wf, walk) and wf.readiness()["ready"] and not ss.get("f8i_tv_editing"):
        n_ok = accepted_count(wf)[0]
        st.markdown(UT.line("ok" if n_ok == total else "warn", f"{n_ok} of {total} required boundaries accepted. Review them in Section 3.3."))
        if st.button("Change a Boundary", key="f8i_tv_reopen"):
            ss["f8i_tv_editing"] = True; ss["f8i_tv_idx"] = 0; ss.pop("f8i_tv_return", None); st.rerun()
        return
    i, line = walk[idx]; v, cam, ori = TVW.LINE_INFO[line][:3]; slot = TVW.slot_of(line); kind = KIND[ori]
    done = accepted_count(wf)[0]; hidden = sum(wf.line_status(j, n) == "unavailable" for j, n in walk)
    st.progress(done / total, text=f"{done} of {total} boundaries accepted" + (f" · {hidden} marked as not visible" if hidden else ""))
    extra = END_TEXT.get(v) if ori == "vertical" else HEIGHT_NOTE
    FP.boundary_head(idx + 1, total, f"Frame Set {i + 1} · Viewpoint {v} · {cam.title()} Camera · {FP.KIND_NAME[kind]}", kind, extra=extra)
    state = wf.state(i, line); status = wf.line_status(i, line)
    W, H = (int(x) for x in wf.cal.image_size)
    try:
        gray = wf.frame_gray(i, slot)
    except RF.WorkflowError as e:
        st.error(str(e)); return
    views = ss.setdefault("f8i_tv_view", {}); vkey = (i, slot, wf.full[(i, slot)]["fingerprint"]); vs = views.get(vkey, f1.ViewState())
    sfx = WL.suffix(sess)
    if state.unavailable:
        PA.message("Marked as Not Visible", f"Frame Set {i + 1} will not be used for the measurement.")
    else:
        PA.message(*PA.MESSAGES[len(state.points)])
    action = PA.panel((sfx, "tv", i, line), f"tv_{i}_{line}{sfx}", gray, (W, H), vs, state.points, state.revision, editable=not state.unavailable,
                      manual=len(state.points) == 2, toolbar=lambda: _toolbar(views, vkey, (W, H), vs))
    if action is not None:
        _try(_apply, wf, i, line, action); st.rerun()
    PA.legend(red=len(state.points) == 2)
    if ss.get("f8i_tv_msg"):
        st.warning(ss.pop("f8i_tv_msg"))
    complete = len(state.points) == 2
    problem = wf.point_problem(i, line) if complete else None
    if problem:
        st.error(problem)
    elif status == "marked":
        st.markdown(UT.line("ok", "This boundary is accepted."))
    nav = st.columns(3)                                # one row, in the same place for every boundary
    if nav[0].button(FP.PREVIOUS, key="f8i_tv_back", disabled=idx == 0, width="stretch"):
        ss["f8i_tv_idx"] = idx - 1; ss["f8i_tv_editing"] = True; ss.pop("f8i_tv_return", None); st.rerun()
    if nav[1].button(FP.RESET, key=f"f8i_tv_reset_{idx}", disabled=not state.points, width="stretch", help="Discards the two points of this boundary only."):
        wf.reset(i, line); st.rerun()
    if nav[2].button(FP.ACCEPT, key="f8i_tv_accept", type="primary", disabled=not complete or problem is not None, width="stretch"):
        try:
            wf.accept(i, line)
        except RF.WorkflowError as e:
            _flash(str(e))
        else:
            _advance(wf, walk, idx)
        st.rerun()
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", key="f8i_tv_secondary"):
        if i > 0:
            if st.button(COPY, key=f"f8i_tv_copy_{idx}", disabled=wf.line_status(0, line) != "marked",
                         help="Copies the two accepted points of this boundary from frame set 1. Check and refine them on this frame, then accept them."):
                _try(wf.copy_points, 0, i, line); st.rerun()
        if state.unavailable:
            if st.button("Mark It as Visible", key=f"f8i_tv_vis_{idx}"):
                wf.set_unavailable(i, line, False); st.rerun()
            if st.button("Next Boundary", key=f"f8i_tv_next_{idx}", disabled=idx == total - 1):
                ss["f8i_tv_idx"] = idx + 1; st.rerun()
        elif st.button(NOT_VISIBLE, key=f"f8i_tv_na_{idx}", type="tertiary", help="For a boundary that is hidden or outside the picture. This frame set will not be used."):
            wf.set_unavailable(i, line, True)
            _flash(f"Frame Set {i + 1} will not be used: a required boundary is marked as not visible.")
            _advance(wf, walk, idx)
            st.rerun()


# ------------------------------------------------------------------ 3.3 · review
def _jump(idx, target=None):
    ss = st.session_state
    ss["f8i_tv_idx"] = idx; ss["f8i_tv_editing"] = True
    if target is None:
        ss.pop("f8i_tv_return", None)
    else:
        ss["f8i_tv_return"] = target                   # accepting that boundary returns here
    FP.request_scroll("f8i_stepbox_t2")


def _step3(svc, sess, wf, rd):
    walk = _walk(wf); done, total = accepted_count(wf); ready = len(rd["usable_sets"])
    FP.review_metrics(done, total, ready, wf.n_sets)
    for i in range(wf.n_sets):
        open_lines = [n for n in wf.task_lines if wf.line_status(i, n) != "marked"]
        k = len(wf.task_lines)
        status = f"Incomplete: {k - len(open_lines)} of {k} boundaries accepted" if open_lines else "Ready for Measurement"
        with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"f8i_tvset_{i}"):
            st.markdown(UT.line("warn" if open_lines else "ok", f"**Frame Set {i + 1}** · {status}"))
            st.button("Review Boundaries", key=f"f8i_tv_review_{i}", on_click=_jump, args=(walk.index((i, wf.task_lines[0])),))
        for n in open_lines:
            with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"f8i_tvline_{i}_{n}"):
                v, cam, ori = TVW.LINE_INFO[n][:3]; s = wf.line_status(i, n)
                why = wf.point_problem(i, n) if s in ("pending", "stale") else None          # what has to be corrected, from the workflow's own acceptance check
                st.markdown("&nbsp;&nbsp;&nbsp;" + UT.line(STATUS_ICON[s], f"Viewpoint {v} · {cam.title()} Camera · {FP.KIND_NAME[KIND[ori]]}: {STATUS_TEXT[s]}" + (f". {why}" if why else "")))
                st.button("Review", key=f"f8i_tv_chg_{i}_{n}", on_click=_jump, args=(walk.index((i, n)), (i, n)))
    for m in wf.duplicate_frames():
        st.markdown(UT.line("warn", m))
    for m in rd["missing"]:
        st.markdown(UT.line("todo", m))
    if rd["ready"] and ready < wf.n_sets:
        st.info(partial_notice(ready, wf.n_sets))
    MP.calculate_button(svc, sess, rd["ready"], "f8i_tv_continue")
    FP.scroll_if_requested("f8i_stepbox_t3")
