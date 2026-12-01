"""Frames page: automatic frames, six wall boundaries marked once, refinement in every frame set (Streamlit drawing only; every rule lives in ``room_frames`` / ``f8_visitor_service``).

Three numbered section cards with sequential unlocking:  3.1 Automatic Frame Selection  ->  3.2 Wall Boundary Annotation (once)  ->  3.3 Review and Continue.
Frames are chosen automatically only (no manual frame controls); boundaries are marked in a compact viewport with a magnified precision panel (``f8_precision``).
This reproduces the ORIGINAL experiment: the frames come from the documented rule, and each boundary is ONE seed (two clicks) reused for all five frame sets and refined by the unchanged
Method J line functions.  Session-state keys all start with ``f8i_``.  Previews are reduced copies for DISPLAY; clicks are always converted back to the original full-resolution frame
(``f1core.View.click_to_full``) before anything is stored.  Nothing here runs feature matching, pose estimation or a measurement."""
from __future__ import annotations

import streamlit as st
import f8_measure_page as MP
import f8_precision as PA
import f8_ui_text as UT
import f8_viewpoints as VPC
import f8_walls as WL
import f8_visitor_service as S
import room_frames as RF
from room_measurement import visitor_annotations as V

F = S.F
f1 = F.f1core
MODES = ("1 · Select frames automatically", "2 · Mark wall boundaries", "3 · Review and continue")          # the three step cards (the session key f8i_fs_mode records the current one)
LINE_TEXT = {"corner": UT.LINE_HELP["corner"], "ceilF": UT.LINE_HELP["ceilF"]}
LINE_STATUS_TEXT = {"ok": "Refined", "ok_warning": "Refined (check the line)", "failed": "Could not be refined", "not_run": "Not run"}


def boundary_svg(kind: str, camera: str, width: int = 190) -> str:
    """A small schematic that shows WHICH physical edge is meant (drawn in red).  A diagram of the idea, not of the visitor's room."""
    wall = "#2A2E37"; edge = "#C9363E"; line = "#9AA1AC"
    if kind == "corner":
        body = (f"<polygon points='20,30 90,45 90,150 20,160' fill='{wall}' stroke='{line}'/><polygon points='90,45 170,28 170,162 90,150' fill='#20242C' stroke='{line}'/>"
                f"<line x1='90' y1='45' x2='90' y2='150' stroke='{edge}' stroke-width='5'/><text x='98' y='100' fill='{edge}' font-size='11'>wall corner</text>")
    else:
        body = (f"<polygon points='20,60 170,60 170,165 20,165' fill='{wall}' stroke='{line}'/><polygon points='20,60 40,22 150,22 170,60' fill='#14171C' stroke='{line}'/>"
                f"<line x1='20' y1='60' x2='170' y2='60' stroke='{edge}' stroke-width='5'/><text x='60' y='52' fill='{edge}' font-size='11'>ceiling / wall</text>")
    return (f"<svg viewBox='0 0 190 175' width='{int(width)}' role='img' aria-label='Diagram: the {UT._LINE_KIND[kind].lower()} to mark is drawn in red' xmlns='http://www.w3.org/2000/svg'>{body}</svg>")


def _flash(msg):
    st.session_state["f8i_fs_msg"] = msg


def _try(fn, *a, **k):
    try:
        return fn(*a, **k)
    except RF.WorkflowError as e:
        _flash(str(e))
    except S.ServiceError as e:
        _flash(str(e))
    return None


def _apply_pending_mode(ss):
    """A one-shot request (``f8i_fs_goto``) to record which step is current; consumed at the top of the next run.  Unknown values are ignored."""
    goto = ss.pop("f8i_fs_goto", None)
    if goto in MODES:
        ss["f8i_fs_mode"] = goto
    ss.setdefault("f8i_fs_mode", MODES[0])


def calibration_notice(sess, ctx):
    """The compact accepted-calibration line of Step 2 (values of the actual accepted calibration), with its advisory when it carries one."""
    st.success(UT.accepted_calibration_line(ctx["baseline_mm"], ctx["image_size_wh"]))
    advisory = UT.calibration_advisory(ctx["quality"], sess.accepted.concerns)
    if advisory:
        st.warning(advisory)


def step_states(wf) -> dict:
    """Pure: ``{1|2|3: 'locked'|'active'|'done'}``.  Derived from the workflow on every run (nothing is cached), so an invalidated input re-locks the later steps at once."""
    s1 = bool(wf.frames_ready())
    s2 = s1 and wf.seeds_complete() and wf.seeds_applied()
    return {1: "done" if s1 else "active", 2: "locked" if not s1 else "done" if s2 else "active", 3: "locked" if not s2 else "active"}


def current_mode(ss, wf) -> str:
    """The step card the visitor is working on, as a pure function of the workflow (used for the scroll-to-top key BEFORE the page draws, and by the page itself, so they cannot disagree).
    Frame selection is automatic, so it only counts as the current step while it has FAILED; otherwise the visitor is at step 2 until the boundaries were applied, then at step 3."""
    if wf is None or getattr(wf, "closed", False):
        return MODES[0]
    if not wf.frames_ready():
        err = (ss.get("f8i_fs_auto") or {}).get(id(wf))
        return MODES[0] if err not in (None, "ok") else MODES[1]
    return MODES[2] if wf.seeds_complete() and wf.seeds_applied() else MODES[1]


def render_frames(svc, sess):
    ss = st.session_state
    _apply_pending_mode(ss)
    stt = svc.frame_state(sess)
    top = st.container(key="f8i_fs_top")               # ONE fixed slot for every message above the steps, so a changing number of notices never shifts the step cards
    with top:
        for n in sess.frame_notes:
            st.warning(n)
    sess.frame_notes.clear()
    if stt["state"] == "no_calibration":
        st.warning("There is no accepted calibration in this session. Go back and accept a calibration first.")
        return
    if stt["state"] in ("expired", "not_ready"):
        st.error("Your room videos are no longer usable here." if stt["state"] == "expired" else "Your room videos are not all valid.")
        for p in stt["problems"]:
            st.markdown(UT.line("bad", p))
        if stt["state"] == "expired":
            st.info(UT.retention_short(svc.room_store.limits) + " Go back and upload the missing videos again; selections that depended on an expired video were discarded, the others are kept.")
        st.button("Upload the videos again", key="f8i_fs_reup", type="primary", on_click=lambda: _go_safe(sess, "room"))
        return
    wf = stt["workflow"]
    ctx = svc.calibration_context(sess)
    _auto_frames(wf)                                    # runs once per workflow; a failure is remembered and explained, never retried in a loop
    with top:
        if ss.get("f8i_fs_msg"):
            st.warning(ss.pop("f8i_fs_msg"))
        calibration_notice(sess, ctx)
    states = step_states(wf)
    ss["f8i_fs_mode"] = current_mode(ss, wf)
    for n in (1, 2, 3):
        state = states[n]
        with st.container(border=True, key=f"f8i_stepbox_f{n}"):                       # a stable box; only the heading wrapper carries the state
            with st.container(key=f"f8i_stmark_f{n}_{state}"):
                _fs_head(n, state)
            if state == "locked":
                continue
            if n == 1:
                _step1(svc, sess, wf)
            elif n == 2:
                _step2(svc, sess, wf)
            else:
                _step3(svc, sess, wf)
        if n == 2:
            scroll_if_requested("f8i_stepbox_f2")


def _go_safe(sess, step):
    try:
        sess.go(step)
    except S.ServiceError as e:
        st.session_state["f8i_msg"] = str(e)


FS_TITLES = {1: "Automatic Frame Selection", 2: "Wall Boundary Annotation", 3: "Review and Continue"}
FS_LOCK = {2: "Locked. The frames are selected first.", 3: "Locked. Annotate all required wall boundaries first."}


def _fs_head(n, state, lock=None, note=None):
    """The section heading and status line (shared with the three-viewpoint page): 3.1, 3.2, 3.3 of Step 3."""
    st.subheader(f"3.{n} {FS_TITLES[n]}", anchor=False)
    if state == "locked":
        st.caption(f":material/lock: {lock or FS_LOCK[n]}")
    elif state == "done":
        st.caption(":green[:material/check_circle: Completed]")
    elif state == "ready":
        st.caption(f":green[:material/check: Ready for Measurement] · {note}")
    else:
        st.caption(":red[:material/arrow_forward: Current step]")


# ------------------------------------------------------------------ 1 · frames (automatic)
def _auto_frames(wf):
    """Run the original frame rule once for this workflow.  ``f8i_fs_auto`` maps id(workflow) -> 'ok' | error text, so a rerun never repeats the (video-reading) work and a
    failure is shown with its reason until the visitor presses Try again."""
    ss = st.session_state; rec = ss.setdefault("f8i_fs_auto", {}); key = id(wf)
    if wf.frames_ready() or rec.get(key) not in (None, "ok"):
        return
    had = bool(wf.pairs)                                # e.g. one viewpoint's video was replaced: the other viewpoint keeps its pairs (the rule re-proposes the same indices, so its frames and marks stay)
    with st.spinner(f"Choosing {wf.n_sets} sharp frames from each video…"):
        try:
            wf.auto_select(); rec[key] = "ok"
        except (RF.WorkflowError, S.ServiceError) as e:
            rec[key] = str(e)
            if not had:
                for k in [k for k in wf.pairs]:
                    wf.drop_pair(*k)                   # nothing half-chosen is kept: no index was invented


def frame_metrics(n_sets, n_videos, n_frames):
    """Section 3.1: three compact figures, all from the actual selection."""
    c = st.columns(3)
    c[0].metric("Frame Sets", str(n_sets)); c[1].metric("Videos", str(n_videos)); c[2].metric("Selected Frames", str(n_frames))


PREVIEW_MAX_H = 300          # selected-frame previews (display only; the scientific frames are never resized)
PREVIEW_CSS = """<style>
[class*="st-key-f8i_pv_"] [data-testid="stImage"] img { max-width: 100%; height: auto; }
.f8i-pvcap { text-align: center; white-space: nowrap; font-size: 0.85rem; color: #9AA1AC; margin: -0.4rem 0 0.6rem; }
</style>"""


def frame_set_previews(key, n_sets, n_viewpoints, previews_of):
    """ONE frame set at a time, grouped by viewpoint, left and right camera side by side, each centred in its column.  ``previews_of(i)`` -> {(viewpoint, side): (preview record,
    video frame number)}.  The previews are the workflow's cached display copies; switching sets never re-reads a frame that was already previewed."""
    ss = st.session_state
    if ss.get(key) not in range(n_sets):
        ss[key] = 0
    i = st.segmented_control("Frame Set", list(range(n_sets)), key=key, format_func=lambda k: f"Set {k + 1}", required=True)
    try:
        with st.spinner("Preparing previews…"):
            pv = previews_of(int(i))
    except (RF.WorkflowError, S.ServiceError) as e:
        st.error(str(e)); return
    st.html(PREVIEW_CSS)
    for vp in range(1, n_viewpoints + 1):
        st.markdown(f"**{VPC.upload_heading(vp, n_viewpoints)}**")
        cols = st.columns(2, gap="small")
        for col, side in zip(cols, RF.SIDES):
            rec, index = pv[(vp, side)]
            pw, ph = rec.get("wh") or (1, 1)
            with col, st.container(horizontal_alignment="center", key=f"f8i_pv_{key}_{vp}_{side}"):
                st.image(rec["path"], width=max(1, int(round(PREVIEW_MAX_H * pw / max(ph, 1)))))
                st.markdown(f"<div class='f8i-pvcap'>{side.title()} Camera · frame {index}</div>", unsafe_allow_html=True)


def _step1(svc, sess, wf):
    ss = st.session_state; rec = ss.get("f8i_fs_auto", {}); err = rec.get(id(wf))
    if err not in (None, "ok") and not wf.frames_ready():
        st.markdown(UT.line("bad", "The frames could not be selected automatically."))
        st.markdown(f"**Reason:** {err}")
        st.markdown(f"**What to do:** check that all {len(RF.VIEWPOINTS) * len(RF.SIDES)} videos are valid, long enough (at least {wf.n_sets} frames each) and recorded at the calibrated size, "
                    "then try again.")
        if st.button("Try again", key="f8i_fs_retry", type="primary"):
            rec.pop(id(wf), None); st.rerun()
        return
    if wf.all_pairs_confirmed() and not wf.frames_ready():
        with st.spinner("Reading the selected frames at full quality…"):
            _try(wf.extract_confirmed)
        st.rerun()
    if not wf.frames_ready():
        return
    auto = all(wf.pairs[(vp, i)].get("auto") for vp in RF.VIEWPOINTS for i in range(wf.n_sets))
    st.markdown(UT.line("ok", f"{wf.n_sets} frame sets have been selected " + ("automatically based on image sharpness." if auto else "for this measurement.")))
    frame_metrics(wf.n_sets, len(RF.VIEWPOINTS) * len(RF.SIDES), sum(1 for i in range(wf.n_sets) for vk in RF.VIEW_KEYS if (i, vk) in wf.full))
    for m in wf.duplicate_frames():
        st.markdown(UT.line("warn", m))
    if st.toggle("View Selected Frames", key="f8i_fs_view"):
        frame_set_previews("f8i_fs_pvset", wf.n_sets, len(RF.VIEWPOINTS),
                           lambda i: {(vp, side): (wf.preview(f"p{vp}_{side}", wf.pairs[(vp, i)][side]), wf.pairs[(vp, i)][side]) for vp in RF.VIEWPOINTS for side in RF.SIDES})


# ------------------------------------------------------------------ 2 · six boundaries, one screen each (compact precision layout)
BOUNDARY_ORDER = tuple(RF.REQUIRED_LINES)          # viewpoint 1: left corner, right corner, ceiling edge; then viewpoint 2
SUGGEST_TITLE = "Review the Suggested Boundary"
SUGGEST_TEXT = "Check that the amber dashed line follows this boundary. Accept it, or select the boundary manually."
ACCEPT = "Accept Points"
ACCEPT_SUGGESTION = "Accept Suggested Boundary"
SELECT_MANUALLY = "Manually Select Boundary"
RESET = "Reset Points"
PREVIOUS = "Previous Boundary"
SCROLL_KEY = "f8i_scroll_to"                       # a one-shot request: the key of the section card to bring into view


def boundary_head(number, total, where, kind, extra=None):
    """Shared by both viewpoint counts: which boundary (frame set, viewpoint, camera, type), what to select, the four steps and a small diagram of the edge."""
    c = st.columns([5, 1], vertical_alignment="center")
    with c[0]:
        st.markdown(f"**Boundary {number} of {total}** · {where}")
        st.markdown(f"#### {PA.HEADING[kind]}")
        st.markdown("\n".join(f"{k}. {t}" for k, t in enumerate(PA.STEPS[kind], 1)))
        st.markdown(f"**{PA.OBSTRUCTED[kind]}**")
        if extra:
            st.caption(extra)
    with c[1]:
        st.markdown(boundary_svg(kind, "", width=110), unsafe_allow_html=True)


KIND_NAME = {"corner": "Vertical Wall Corner", "ceilF": "Ceiling–Wall Boundary"}


def request_scroll(section):
    st.session_state[SCROLL_KEY] = section


def scroll_if_requested(section):
    """Bring a section card into view once, after the visitor's action moved the work there.  ``section`` is the card's container key."""
    ss = st.session_state
    if ss.get(SCROLL_KEY) != section:
        return
    ss.pop(SCROLL_KEY)
    n = ss["f8i_scroll_n"] = ss.get("f8i_scroll_n", 0) + 1
    with st.container(key="f8i_scroll_section"):
        st.html(f"<script>/* {n} */ setTimeout(function () {{ var e = document.querySelector('.st-key-{section}'); if (e) e.scrollIntoView({{block: 'start'}}); }}, 150);</script>",
                unsafe_allow_javascript=True)


def _apply(wf, line, action):
    """Apply a precision-panel action to the ONE stored seed (original full-resolution, distorted pixels), with the workflow's own validation."""
    if action[0] == "add":
        return wf.seed_click(line, action[1], action[2])
    wf.seed_begin_edit(line, action[1])
    return wf.seed_click(line, action[2], action[3])


def _suggestions(wf):
    """The optional boundary detector suggestions for this workflow's set-0 frames, computed once and re-computed if a set-0 frame changed.  Never raises (boundary detector failure = no suggestions)."""
    import boundary_suggestions as BS
    ss = st.session_state; store = ss.setdefault("f8i_bd_sugg", {}); key = BS.fingerprints(wf); cur = store.get(id(wf))
    if cur is None or cur["key"] != key:
        with st.spinner("Looking for suggested boundaries on your frames…"):
            cur = BS.suggest_for_workflow(wf)
        store.clear(); store[id(wf)] = cur
    return cur["by_line"]


def completion_text(srcs) -> str:
    """Step 2 reports ONLY what happened: the boundaries were accepted.  Whether refinement worked is reported by step 3, from the backend result."""
    return "All six wall boundaries have been accepted. Review them in Section 3.3."


def _accepted_boundary(wf, idx):
    """After a boundary was accepted: the next one; after the last one (or a single correction from 3.3) refine all of them and move to Section 3.3."""
    ss = st.session_state; n = len(BOUNDARY_ORDER)
    single = ss.pop("f8i_bd_return", None) == BOUNDARY_ORDER[idx]
    if wf.seeds_confirmed() and (single or idx == n - 1):
        with st.spinner(f"Refining the {n} boundaries in all {wf.n_sets} frame sets…"):
            _try(wf.apply_seeds)
        request_scroll("f8i_stepbox_f3")
    elif idx < n - 1:
        ss["f8i_bd_idx"] = idx + 1
    else:
        ss["f8i_bd_idx"] = next(k for k, name in enumerate(BOUNDARY_ORDER) if not wf.seed_confirmed(name))


def _correct_boundary(wf, line):
    """Step 3 -> the exact boundary.  Its points are kept (so they can be seen and replaced) and only ITS refinement results are dropped; the other five seeds stay."""
    ss = st.session_state
    try:
        wf.reopen_boundary(line)
    except RF.WorkflowError as e:
        _flash(str(e)); return
    ss["f8i_bd_idx"] = BOUNDARY_ORDER.index(line)
    ss["f8i_bd_return"] = line                         # accepting it again returns to Section 3.3
    request_scroll("f8i_stepbox_f2")


def _toolbar(views, vkey, full_wh, vs):
    """Compact zoom toolbar directly above the image's top-right corner (no expander).  Callbacks only change the zoom / pan state; they never touch a stored point."""
    def zoom(f):
        views[vkey] = f1.zoom_by(full_wh, vs, f)

    def pan(dx, dy):
        views[vkey] = f1.pan_by(full_wh, vs, dx, dy)

    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", wrap=False, gap="xsmall", key="f8i_bd_toolbar"):
        if vs.zoom > 1:
            for j, (lab, dx, dy, tip) in enumerate((("←", -0.25, 0, "Pan left"), ("→", 0.25, 0, "Pan right"), ("↑", 0, -0.25, "Pan up"), ("↓", 0, 0.25, "Pan down"))):
                st.button(lab, key=f"f8i_bd_pn{j}", on_click=pan, args=(dx, dy), help=tip)
        st.button("−", key="f8i_bd_zo", on_click=zoom, args=(0.5,), disabled=vs.zoom <= f1.ZOOM_MIN, help="Zoom out")
        st.button("+", key="f8i_bd_zi", on_click=zoom, args=(2.0,), disabled=vs.zoom >= f1.ZOOM_MAX, help="Zoom in")
        st.button("Fit", key="f8i_bd_rv", on_click=lambda: views.pop(vkey, None), help="Fit the whole image")


def _step2(svc, sess, wf):
    ss = st.session_state
    n = len(BOUNDARY_ORDER)
    if wf.seeds_applied():
        st.markdown(UT.line("ok", completion_text(ss.get("f8i_bd_src"))))
        if st.button("Change a Boundary", key="f8i_bd_reopen"):
            bad = [k for k, name in enumerate(BOUNDARY_ORDER) if any(wf.line_report(i, name)["status"] == "failed" for i in range(wf.n_sets))]
            for k in bad:                                       # a boundary that could not be refined is marked again by hand (the same suggestion would fail the same way)
                wf.seed_clear(BOUNDARY_ORDER[k]); ss.setdefault("f8i_bd_mode", {})[BOUNDARY_ORDER[k]] = "marking"; ss.setdefault("f8i_bd_src", {}).pop(BOUNDARY_ORDER[k], None)
            wf.seeds_reopen(); ss["f8i_bd_idx"] = bad[0] if bad else 0; ss.pop("f8i_bd_return", None); st.rerun()
        return
    sugg = _suggestions(wf)
    idx = min(max(int(ss.get("f8i_bd_idx", 0)), 0), n - 1); ss["f8i_bd_idx"] = idx
    line = BOUNDARY_ORDER[idx]; vk = line[:2]; placement, camera = V.VIEW_PLACEMENT[vk]; kind = line.split("_")[1]
    modes = ss.setdefault("f8i_bd_mode", {}); srcs = ss.setdefault("f8i_bd_src", {}); sg = sugg[line]
    pts = wf.seed_points(line); complete = len(pts) == 2
    if complete and srcs.get(line) is None:
        srcs[line] = "visitor"
    if not pts:
        srcs.pop(line, None)
    done = sum(wf.seed_confirmed(b) for b in BOUNDARY_ORDER)
    st.progress(done / n, text=f"{done} of {n} boundaries accepted")
    vp, _cam, _k = UT.boundary_parts(line)
    boundary_head(idx + 1, n, f"Viewpoint {vp} · {camera.title()} Camera · {KIND_NAME[kind]}", kind,
                  extra=" ".join(x for x in (f"Each boundary is marked once and refined automatically in all {wf.n_sets} frame sets." if idx == 0 else None,
                                             UT.boundary_guide(line)["note"]) if x) or None)
    i = RF.SEED_SET; state = wf.state(i, line)
    views = ss.setdefault("f8i_an_view", {}); W, H = (int(v) for v in wf.cal.image_size)
    vkey = (i, line, wf.full[(i, vk)]["fingerprint"] if (i, vk) in wf.full else None)           # a different camera frame starts at Fit
    vs = views.get(vkey, f1.ViewState())
    try:
        gray = wf.frame_gray(i, vk)
    except RF.WorkflowError as e:
        st.error(str(e)); return
    K, D = ((wf.cal.K_left, wf.cal.D_left) if camera == "left" else (wf.cal.K_right, wf.cal.D_right))
    marking = modes.get(line) == "marking"
    show_sug = sg["available"] and not complete and not marking                                   # amber dashed: an unaccepted suggestion only
    sug_poly = f1.line_polyline(sg["line_undistorted"], K, D) if show_sug else None
    res = state.result
    ref_poly = f1.line_polyline(res.refined_line, K, D) if (state.accepted and res is not None and getattr(res, "refined_line", None)) else None      # green: ONLY a real accepted refinement
    editable = complete or marking or not sg["available"]                                         # a suggestion is only looked at: clicks start after Manually Select Boundary
    if show_sug:
        PA.message(SUGGEST_TITLE, SUGGEST_TEXT)
    else:
        PA.message(*PA.MESSAGES[len(pts)])
        if not sg["available"] and not pts:
            st.caption("No suggestion was found for this boundary. Select it manually.")
    action = PA.panel((WL.suffix(sess), i, line), f"{line}{WL.suffix(sess)}", gray, (W, H), vs, state.points, state.revision, editable=editable,
                      sug_poly=sug_poly, ref_poly=ref_poly, manual=complete, toolbar=lambda: _toolbar(views, vkey, (W, H), vs))
    if action is not None:
        srcs.pop(line, None)
        _try(_apply, wf, line, action); st.rerun()
    PA.legend(amber=show_sug, red=complete, green=ref_poly is not None)
    if ss.get("f8i_fs_msg"):
        st.warning(ss.pop("f8i_fs_msg"))
    problem = wf.seed_problem(line) if complete else None
    if problem:
        st.error(problem)
    elif wf.seed_confirmed(line):
        st.markdown(UT.line("ok", "This boundary is accepted." if srcs.get(line) != "suggestion" else "You accepted the suggested boundary."))
    nav = st.columns(3)                                # one row, in the same place for every boundary
    if nav[0].button(PREVIOUS, key="f8i_bd_back", disabled=idx == 0, width="stretch"):
        ss["f8i_bd_idx"] = idx - 1; ss.pop("f8i_bd_return", None); st.rerun()
    if show_sug:
        if nav[1].button(SELECT_MANUALLY, key=f"f8i_bd_fix_{idx}", width="stretch"):
            modes[line] = "marking"; st.rerun()
        if nav[2].button(ACCEPT_SUGGESTION, key=f"f8i_bd_ok_{idx}", type="primary", width="stretch"):
            try:
                wf.seed_set(line, sg["points_distorted_full"]); srcs[line] = "suggestion"; wf.seed_confirm(line)
            except RF.WorkflowError as e:
                _flash(str(e))
            else:
                _accepted_boundary(wf, idx)
            st.rerun()
    else:
        if nav[1].button(RESET, key=f"f8i_bd_clr_{idx}", disabled=not pts, width="stretch", help="Discards the two points of this boundary only."):
            wf.seed_clear(line); srcs.pop(line, None); modes[line] = "marking"; st.rerun()
        if nav[2].button(ACCEPT, key="f8i_bd_accept", type="primary", disabled=not complete or problem is not None, width="stretch"):
            try:
                wf.seed_confirm(line)
            except RF.WorkflowError as e:
                _flash(str(e))
            else:
                _accepted_boundary(wf, idx)
            st.rerun()


# ------------------------------------------------------------------ 3 · review (STRICT, like the original experiment)
def _fix_row(wf, f, warn=False):
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"f8i_fixrow_{f['line']}"):
        st.markdown(UT.line("warn" if warn else "bad", UT.boundary_label(f["line"])))
        st.button("Correct Boundary" if not warn else "Review Boundary", key=f"f8i_fix_{f['line']}", on_click=_correct_boundary, args=(wf, f["line"]), help="Go straight to this boundary. The other boundaries are kept.")


def review_metrics(done, required, ready_sets, n_sets):
    c = st.columns(2)
    c[0].metric("Required Boundaries Completed", f"{done} of {required}", border=True)
    c[1].metric("Frame Sets Ready for Measurement", f"{ready_sets} of {n_sets}", border=True)


def _step3(svc, sess, wf):
    import quality_feedback as QF
    import wall_b_fallback as FB
    if sess.active_wall == "B":                          # Wall B only: a boundary the automatic edge search could not fit uses the visitor's own two-point line (Wall A is never touched)
        FB.apply_manual_fallback(wf)
    manual = FB.fallback_report(wf) if sess.active_wall == "B" else []
    rd = wf.readiness()
    usable = wf.usable_sets()
    fails = QF.boundary_failures(wf); warns = QF.boundary_warnings(wf)
    review_metrics(sum(wf.seed_confirmed(n) for n in BOUNDARY_ORDER), len(BOUNDARY_ORDER), len(usable), wf.n_sets)
    if fails:
        st.error("**Boundary refinement failed**\n\n" + QF.failure_headline(fails))
        for text in QF.failure_guidance(fails):
            st.markdown(f"- {text}")
        if len(usable) < wf.n_sets:
            st.markdown(f"- {QF.FRAME_SET_GUIDANCE}")
        st.caption(QF.RIG_HINT)
        for f in fails:
            _fix_row(wf, f)
    elif len(usable) != wf.n_sets:
        st.error(f"**Boundary refinement failed**\n\n{QF.FRAME_SET_GUIDANCE}")
    if manual:
        st.info("The automatic edge search could not fit " + ", ".join(QF.boundary_place(m["line"]) for m in manual) + " (for example because the edge is partly hidden), so the line you marked is used there.")
    if warns:
        st.info("Some boundaries may benefit from visual review.")
        for f in warns:                                     # each affected boundary once
            _fix_row(wf, f, warn=True)
    for m in rd.problems:
        st.markdown(UT.line("bad", m))
    if rd.ready:
        st.markdown(UT.line("ok", "All required wall boundaries are annotated and ready for measurement."))          # only when the existing readiness rules are met
    MP.calculate_button(svc, sess, rd.ready, "f8i_to_measure")
    scroll_if_requested("f8i_stepbox_f3")


