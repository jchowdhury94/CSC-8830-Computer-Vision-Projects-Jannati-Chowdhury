"""Pages: the LOCAL visitor calibration integration (Streamlit drawing only; every rule lives in ``f8_visitor_service``).

Session-state namespace: every key this module creates starts with ``f8i_`` (the core workflow app uses ``f6*`` / ``f7*``, the original upload component ``f8_`` / ``dual_``).
Nothing here starts a job on a rerun: a calibration starts only inside the ``Start Calibration`` button handler.
Room VIDEO UPLOAD, frames and boundaries, readiness and results exist; the measurement action is gated per wall (WALL_A_PROCESSING_ENABLED, WALL_B_PROCESSING_ENABLED)."""
from __future__ import annotations


import streamlit as st

import calibration_runner as CR
import component
import f8_visitor_service as S
import room_videos as RV
import f8_frames_page as FP
import f8_measure_page as MP
import f8_nav as NAV
import f8_walls as W
import f8_viewpoints as VPC
import f8_guided_steps as GS
import f8_guided_text as GT
import f8_calibration_results as RES
import f8_confirm as CONF
import f8_setup_figures as FIG
import f8_ui_text as UT
import quality_feedback as QF
import select_cards as SC
from chunk_store import MiB, SLOTS
from protocol import handle

ACCENT = "#C9363E"
GOOD_C, WARN_C, BAD_C, NEUTRAL_C = "#2E9E5B", "#E0A526", "#C9363E", "#9AA1AC"
LEVEL_STYLE = {S.GOOD: ("Good", GOOD_C), S.QUESTIONABLE: ("Questionable but usable", WARN_C), S.FAILED: ("Failed", BAD_C), S.NOT_ASSESSED: ("Quality not assessed", NEUTRAL_C),
               S.INVALID: ("Cannot be used", BAD_C)}
KIND_TEXT = UT.KIND_TEXT                         # Plain names for the saved-calibration kinds
CSS = f"""<style>
.f8i-title {{ text-align: center; font-size: 2.1rem; font-weight: 800; margin: 0.2rem 0 0.1rem; line-height: 1.15; }}
.f8i-sub {{ text-align: center; color: #B8BDC7; margin: 0 0 1rem; }}
.f8i-flow {{ display: flex; justify-content: center; align-items: center; flex-wrap: wrap; gap: 0.7rem 1rem; margin: 0.4rem auto 1rem; font-weight: 800; }}
.f8i-flow .f8i-fl {{ padding: 0.7rem 1.7rem; min-height: 3rem; display: inline-flex; align-items: center; border-radius: 999px; border: 2px solid #2A2E37; color: #9AA1AC; background: #14171C; font-size: 1.3rem; line-height: 1.2; }}
.f8i-flow .f8i-fl.on {{ border-color: {ACCENT}; color: #FFFFFF; background: {ACCENT}; }}
.f8i-flow .f8i-fl.done {{ border-color: #2E9E5B; color: #FFFFFF; background: transparent; }}
.f8i-flow .f8i-fl.done.here {{ background: #23804A; }}
.f8i-flow .f8i-arrow {{ color: #9AA1AC; font-size: 1.9rem; line-height: 1; }}
@media (max-width: 640px) {{
    .f8i-flow {{ gap: 0.55rem 0.7rem; }}
    .f8i-flow .f8i-fl {{ padding: 0.6rem 1.2rem; font-size: 1.15rem; min-height: 2.8rem; }}
    .f8i-flow .f8i-arrow {{ font-size: 1.6rem; }}
}}
.f8i-badge {{ display: inline-block; padding: 0.15rem 0.7rem; border-radius: 999px; font-weight: 700; font-size: 0.9rem; color: #fff; }}
.f8i-big {{ font-size: 2.4rem; font-weight: 800; line-height: 1.1; }}
button[kind="primary"] {{ background-color: {ACCENT}; border-color: {ACCENT}; color: #FFFFFF; }}
button[kind="primary"]:hover {{ background-color: #A62A31; border-color: #A62A31; color: #FFFFFF; }}
button[kind="primary"]:disabled {{ background-color: rgba(201, 54, 62, 0.35); border-color: transparent; color: rgba(255, 255, 255, 0.6); }}
.stMainBlockContainer, .block-container {{ max-width: 900px !important; margin: 0 auto; }}
:root {{ color-scheme: dark; }}
.f8i-sub {{ margin-bottom: 0.4rem; }}
.f8i-pagetitle {{ font-size: 1.35rem; font-weight: 700; margin: 0.2rem 0 0.4rem; }}
.f8i-stepsub {{ text-align: center; font-size: 1.35rem; font-weight: 600; line-height: 1.3; margin: 0.15rem 0 1.2rem; }}
.f8i-working {{ display: flex; align-items: center; gap: 0.65rem; font-size: 1.2rem; font-weight: 700; margin: 0.2rem 0; }}
.f8i-spinner {{ width: 1.1rem; height: 1.1rem; flex: 0 0 auto; border-radius: 50%; border: 3px solid rgba(154, 161, 172, 0.35); border-top-color: {ACCENT}; animation: f8i-spin 0.9s linear infinite; }}
@keyframes f8i-spin {{ to {{ transform: rotate(360deg); }} }}
.st-key-f8i_cancel button {{ background: transparent; border: 1px solid {ACCENT}; border-radius: 8px; color: inherit; }}
.st-key-f8i_cancel button p {{ font-weight: 600; color: inherit; }}
.st-key-f8i_cancel button:hover:enabled {{ background: rgba(201, 54, 62, 0.12); border-color: {ACCENT}; color: inherit; }}
[class*="st-key-f8i_dl_"] button {{ background: transparent; border: 1px solid {ACCENT}; border-radius: 8px; color: inherit; }}
[class*="st-key-f8i_dl_"] button p {{ font-weight: 600; color: inherit; }}
[class*="st-key-f8i_dl_"] button:hover, [class*="st-key-f8i_dl_"] button:active {{ background: rgba(201, 54, 62, 0.12); border-color: {ACCENT}; color: inherit; }}
.st-key-f8i_reset_cal button {{ background: transparent; border: 1px solid {ACCENT}; border-radius: 8px; color: inherit; }}
.st-key-f8i_reset_cal button p {{ font-weight: 600; color: inherit; }}
.st-key-f8i_reset_cal button:hover, .st-key-f8i_reset_cal button:active {{ background: rgba(201, 54, 62, 0.12); border-color: {ACCENT}; color: inherit; }}
/* Guided steps: locked steps stay visible but dimmed; no interactive element exists inside them. */
/* the remove (×) control sits at the right edge below an upload card, also on narrow screens */
/* remove-video control: a 34 px red-outlined circle with a white x */
[class*="st-key-f8i_room_rm_p"] {{ width: 34px; flex: 0 0 34px; }}
[class*="st-key-f8i_room_rm_p"] button {{ width: 34px; height: 34px; min-height: 34px; min-width: 34px; padding: 0; border-radius: 50%; border: 2px solid {ACCENT}; background: transparent; color: #FFFFFF; font-size: 1.3rem; font-weight: 700; line-height: 1; display: flex; align-items: center; justify-content: center; }}
[class*="st-key-f8i_room_rm_p"] button:hover, [class*="st-key-f8i_room_rm_p"] button:focus-visible {{ background: {ACCENT}; border-color: {ACCENT}; color: #FFFFFF; }}
[class*="st-key-f8i_room_rm_p"] button p {{ margin: 0; line-height: 1; font-size: 1.7rem; font-weight: 400; }}
/* zoom toolbar above the top-right corner of the boundary image (one row, compact, also at 390 px) */
.st-key-f8i_bd_toolbar {{ gap: 0.3rem; }}
.st-key-f8i_bd_toolbar [data-testid="stElementContainer"] {{ width: auto; flex: 0 0 auto; }}
.st-key-f8i_bd_toolbar button {{ min-width: 40px; min-height: 40px; padding: 0 0.6rem; }}
.st-key-f8i_bd_toolbar button p {{ font-size: 1.15rem; line-height: 1; }}
[class*="st-key-f8i_fixrow_"] > div:first-child {{ flex: 1 1 14rem; min-width: 0; }}
/* the keyed step BOX is stable (a key that changed with the state re-created the uploader iframes inside it and abandoned an upload in flight);
   only the small heading wrapper inside it carries the state, and the box is styled from it with :has(). */
[class*="st-key-f8i_stepbox_"]:has([class*="st-key-f8i_stmark_"][class*="_locked"]) {{ opacity: 0.5; }}
[class*="st-key-f8i_stepbox_"]:has([class*="st-key-f8i_stmark_"][class*="_active"]) {{ border-color: {ACCENT} !important; }}
[class*="st-key-f8i_stepbox_"]:has([class*="st-key-f8i_stmark_"][class*="_done"]) {{ border-color: rgba(46, 158, 91, 0.6) !important; }}
[class*="st-key-f8i_stepbox_"]:has([class*="st-key-f8i_stmark_"][class*="_ready"]) {{ border-color: {ACCENT} !important; }}
/* The Camera Calibration selection page uses the shared card design (select_cards.py), injected by page_home. */
</style>"""
PROGRESS = {"home": (0.05, "How would you like to calibrate your cameras?"), "setup": (0.35, "Calibrate My Cameras"), "import": (0.35, "Upload Saved Calibration"), "review": (0.7, "Calibration Results"),
            "ready": (0.8, "Calibration accepted")}          # breadcrumb labels of the calibration pages


# ------------------------------------------------------------------ state helpers
def session_of(ss) -> S.VisitorSession:
    if "f8i_session" not in ss:
        ss["f8i_session"] = S.VisitorSession()
    sess = ss["f8i_session"]
    if not hasattr(sess, "actual_cm"):              # a session created before this field existed (kept across a code reload); everything else it holds is untouched
        sess.actual_cm = {}
    return sess


def _go(sess, step):
    try:
        W.go(sess, st.session_state, step)
    except S.ServiceError as e:
        st.session_state["f8i_msg"] = str(e)


def _wall_ok(sess, wall) -> bool:
    try:
        if wall == sess.active_wall:
            r = sess.measurement.result
        else:
            with sess.on_wall(wall):
                r = sess.measurement.result
        return r is not None and MP.RVW.result_state(r) in (MP.RVW.DONE_OK, MP.RVW.DONE_WARN)
    except Exception:
        return False


def _measurement_complete(sess) -> bool:
    """The whole room experiment is complete only when BOTH walls hold an accepted result."""
    return _wall_ok(sess, "A") and _wall_ok(sess, "B")


def _flow_html(sess, a_done, both, results=False) -> str:
    wall = sess.active_wall
    if sess.step == "room":                      # video acquisition: the wall being recorded is always the highlighted one
        a_done, both = a_done and wall != "A", False
    cls = lambda on, done: "f8i-fl " + ("done" if done else ("on" if on else ""))          # noqa: E731
    return ("<div class='f8i-flow' aria-label='Width and height, then length, then the room results'>"
            f"<span class='{cls(wall == 'A' and not both, a_done)}'>{W.WALL_LABEL['A']}</span><span class='f8i-arrow'>→</span>"
            f"<span class='{cls(wall == 'B' and not both, both)}'>{W.WALL_LABEL['B']}</span><span class='f8i-arrow'>→</span>"
            f"<span class='{'f8i-fl done here' if results else cls(both, False)}'>Room Results</span></div>")


CALIBRATION_STEPS = ("setup", "import", "review", "ready")
HEADING = "Room Measurement Using Stereo Videos"
SUBTITLE = {"room": "Step 2: Room Video Acquisition", "frames": "Step 3: Frame Selection and Boundary Annotation", "measure": "Step 4: Dimension Estimation"}
RESULTS_SUBTITLE = "Step 5: Room Measurement Results"
NAV_SUFFIX = {"room": "Video Acquisition", "frames": "Frame Selection and Annotation", "measure": "Dimension Estimation"}
HIDE_STALE_CSS = MP.HIDE_STALE_CSS


def _header(sess, ss):
    on_wall = sess.step in W.WALL_STEPS
    results = sess.step == "measure" and MP.showing_room(sess, ss)          # the visitor asked for the final room dimensions
    both = _measurement_complete(sess) and (sess.step != "measure" or results)
    a_done = _wall_ok(sess, "A")
    if results:
        label = "Room Results"
    elif on_wall:
        label = f"{W.WALL_LABEL[sess.active_wall]} — {NAV_SUFFIX[sess.step]}"
    else:
        label = UT.progress_for(sess.step, PROGRESS)[1]
    if sess.step == "frames":
        FP._apply_pending_mode(ss)
    new_view = NAV.scroll_to_top_if_new_view(ss, (sess.step, results) + (() if sess.active_wall == "A" else (sess.active_wall,)))
    if new_view and sess.step == "frames":
        st.html(HIDE_STALE_CSS)                     # the previous page's sections are not left dimmed below while the frames are selected automatically
    NAV.render_nav(sess, label if sess.step != "home" else "Choose how to calibrate")
    if sess.step == "home":
        return                                      # The selection page draws its own heading
    st.markdown(f"<h1 class='f8i-title'>{HEADING}</h1>", unsafe_allow_html=True)
    if sess.step in CALIBRATION_STEPS:              # calibration is Step 1 of the experiment
        st.markdown("<div class='f8i-stepsub'>Step 1: Stereo Camera Calibration</div>", unsafe_allow_html=True)
        return
    st.markdown(f"<div class='f8i-stepsub'>{RESULTS_SUBTITLE if results else SUBTITLE[sess.step]}</div>", unsafe_allow_html=True)
    st.markdown(_flow_html(sess, a_done, both, results), unsafe_allow_html=True)
    if sess.step != "room" and not results:         # the room page draws its own measurement heading above its sections
        st.markdown(f"<div class='f8i-pagetitle'>{W.WALL_HEADING[sess.active_wall]}</div>", unsafe_allow_html=True)


def _show_code(code):
    st.markdown(UT.RECOVERY_CODE_NOTE)
    st.code(code, language=None)                 # the recovery code is a secret: page text only, never the URL or a log.  The code block has its own copy control


# ------------------------------------------------------------------ recovery (shared)
def _recovery(svc, sess):
    with st.expander("Recover Previous Calibration"):
        st.caption("After a refresh or disconnect, enter the private recovery code shown when a calibration started to find that calibration again. Server storage is **temporary**: "
                   "a restart erases it and results are deleted after about a day. Download a result to keep it.")
        code = st.text_input("Recovery code", type="password", key="f8i_rec_code").strip()
        if not code:
            return
        info = svc.recover(code)
        if info["state"] == "running":
            st.info(f"That calibration is still running on the server: {info['stage']} · {info['elapsed_s']:.0f} s · {info['fraction']:.0%}")
            c = st.columns(2)
            c[0].button("Check again", key="f8i_rec_again")
            if c[1].button("Cancel that calibration", key="f8i_rec_cancel"):
                svc.cancel_recovered(code)
        elif info["state"] == "result":
            rev = info["review"]
            st.success("Saved result found." if rev.usable else "Saved result found, but it cannot be used.")
            if st.button("Review this result", key="f8i_rec_use", type="primary"):
                try:
                    svc.use_recovered(sess, code); st.rerun()
                except S.ServiceError as e:
                    st.error(str(e))
        else:
            (st.warning if info["state"] != "invalid" else st.error)(info.get("message", "Nothing found."))
        if info["state"] in ("interrupted", "not_found", "result") and st.button("Reclaim my retained videos for a retry", key="f8i_rec_adopt"):
            try:
                n = svc.reclaim_videos(sess, code)
                st.success(f"{n} video(s) are now attached to this session." if n else "These videos already belong to this session.")
            except S.ServiceError as e:
                st.error(str(e))


REPLACE_NOTE = ("Your accepted calibration and your work stay in place while another calibration is generated or checked, including if it fails or you cancel it. They change only if you "
                "**accept** a different calibration: your uploaded videos are then checked again, and the frame selections, boundaries and results that depended on the old one are discarded.")


# ------------------------------------------------------------------ home
def page_home(svc, sess):
    """Camera Calibration selection page: the Room Measurement landing page's heading and card design (select_cards.py), two stacked cards."""
    st.markdown(SC.select_css(SC.CALIBRATION_PANEL_KEYS), unsafe_allow_html=True)    # like the website page: st.html would strip the icons' data: URLs
    with st.container(key="m7_sel_layout"):
        with st.container(key="m7_sel_label"):
            st.markdown("MODULE 7")
        with st.container(key="m7_sel_heading_tight"):
            st.header("Step 1: Stereo Camera Calibration", anchor=False)
        with st.container(key="m7_sel_sub"):
            st.markdown("Calibrate your stereo cameras or upload an existing calibration file.")
        with st.container(key="m7_sel_panels"):
            with st.container(key="m7_pick_new"):
                st.button(SC.panel_label("Calibrate My Cameras", "Perform a new stereo camera calibration"), key="f8i_pick_new", on_click=_go, args=(sess, "setup"), width="stretch")
            with st.container(key="m7_pick_import"):
                st.button(SC.panel_label("Upload Saved Calibration", "Use your existing camera calibration file"), key="f8i_pick_import", on_click=_go, args=(sess, "import"), width="stretch")
    if sess.accepted is not None:
        st.success("A calibration is already accepted in this session.")
        st.button("Show it", key="f8i_show_ready", on_click=_go, args=(sess, "ready"))


# ------------------------------------------------------------------ Option A: setup, upload, run
def _slot_line(info, slot):
    if not info:
        return f"{slot.upper()}: no video yet"
    if info["state"] == "complete":
        name = info["name"].replace("`", "'")
        return f"{slot.upper()}: `{name}` · {info['size'] / MiB:,.1f} MB received and verified" + (" · in use by the calibration" if info["leased"] else "")
    return f"{slot.upper()}: uploading {info['next_index']}/{info['n_chunks']} chunks"


DEF = GS.DEFAULT_SETTINGS


def _facts(svc, sess):
    """The backend facts the step states are derived from (recomputed on every rerun; nothing is cached)."""
    r = sess.runner
    rev = None
    if r is not None and r.done:
        try:
            rev = svc.finished_review(sess)
        except S.ServiceError:
            rev = None
    return GS.Facts(uploads_valid=(r is None and svc.slots_ready(sess)), result_ready=bool(rev is not None and rev.usable), accepted=svc.is_active(sess, rev), calibration_started=r is not None), rev


def _confirm(sess, n):
    sess.guide.set_confirmed(n, st.session_state.get(f"f8i_gc_{n}", False), frozen=sess.runner is not None)


def _setting(sess, name, key, step):
    """A measurement was edited: store it (one value, on the session) and clear that step's confirmation and every later one, so nothing stays 'done' on top of an old value."""
    new = st.session_state.get(key)
    if new != sess.guide.settings.get(name):
        sess.guide.set_setting(name, new)
        sess.guide.set_confirmed(step, False)


def _step_head(n, state, reason=None):
    st.subheader(f"{GS.SECTION_PREFIX}{n} {GS.TITLES[n]}", anchor=False)
    if state == "locked":
        st.caption(f":material/lock: {reason}")
    elif state == "done":
        st.caption(":green[:material/check_circle: Completed]")
    else:
        st.caption(":red[:material/arrow_forward: Current step]")


def _process_uploads(svc, sess):
    """Run the upload protocol for both slots (only while step 4 is open and no job exists).  Done BEFORE the step states are computed so a finished upload unlocks step 5 in the same run."""
    if sess.runner is not None or not sess.guide.confirmed[3]:
        return {}
    ss = st.session_state
    return {slot: handle(svc.store, sess.owner, sess.protos[slot], ss.get(f"f8i_up_{slot}")) for slot in SLOTS}


def _figure(svg, width):
    with st.container(horizontal_alignment="center"):
        st.image(svg, width=width)


def _recording_requirements(svc):
    """The checks actually enforced on the calibration recordings: numbers come from the calibration runner's limits."""
    r = svc.limits
    st.markdown("##### Recording Requirements")
    rows = UT.calibration_requirements(min_s=r.min_duration_s, max_s=r.max_duration_s, max_frames=r.max_frames, fps_difference=r.max_fps_difference)
    st.table({"Parameter": [name for name, _ in rows], "Requirement": [value for _, value in rows]}, hide_index=True)      # full width, like the experiment result tables


def _step4(svc, sess, acks):
    store, lim = svc.store, svc.store.limits
    st.markdown(GT.INSTRUCTIONS[4] + (" Upload one video at a time." if lim.max_active_uploads == 1 else ""))
    st.caption(GT.SLOT_NOTE)
    st.markdown(UT.calibration_upload_limits(per_file_mb=lim.max_file_bytes / MiB, total_mb=lim.max_disk_bytes / MiB))
    if sess.runner is not None:
        job = store.job_status(sess.owner)
        for slot in SLOTS:
            info = job["slots"].get(slot)
            if info:
                st.caption(_slot_line(info, slot))
            elif sess.busy:
                st.caption(f"{slot.upper()}: received; used by the calibration")
            else:
                st.caption(f"{slot.upper()}: the uploaded copy is no longer stored")
        return
    job = store.job_status(sess.owner)                              # computed after the upload protocol ran, so a finished upload is shown in the same run
    cols = st.columns(2)
    for col, slot in zip(cols, SLOTS):
        with col:
            info = job["slots"].get(slot)
            stored = {k: info[k] for k in ("name", "size", "state")} if info else None      # what the server really holds: only "complete" is shown as verified
            component.chunk_uploader(lim.default_chunk_bytes, lim.max_file_bytes, acks.get(slot), sess.epoch, key=f"f8i_up_{slot}", slot=slot, label=f"{slot.title()} Camera Video", theme="dark", variant="card", stored=stored)
            if acks.get(slot) and not acks[slot].get("ok"):
                st.warning(UT.calibration_upload_error(acks[slot], lim))
    if svc.slots_ready(sess):
        st.success("Both calibration videos are ready.")
    note, details = UT.calibration_retention(lim)
    st.caption(note, help=details)


def _input_key(sess, base):
    """Widget key of a calibration input; a calibration reset gives the inputs new identities so they show the defaults again."""
    return f"{base}_{sess.guide.form_gen}" if sess.guide.form_gen else base


def _num(sess, label, key, name, kind, lo, hi, step, owner_step, help=None, disabled=False):
    v = sess.guide.settings[name]
    key = _input_key(sess, key)
    return st.number_input(label, min_value=lo, max_value=hi, value=(int(v) if kind == "int" else float(v)), step=step, key=key, on_change=_setting, args=(sess, name, key, owner_step),
                           help=help, disabled=disabled)


def _setup_problem(g, which):
    """Validation by the existing ``parse_setup`` (no rule is repeated here).  which: 'baseline' (section 1.1) or 'board' (section 1.2).  -> (CalibrationSetup | None, message | None)"""
    s = g.settings
    try:
        if which == "baseline":
            return S.parse_setup(DEF["cols"], DEF["rows"], DEF["square"], s["baseline"] or None), None
        return S.parse_setup(s["cols"], s["rows"], s["square"], None), None
    except S.ServiceError as e:
        return None, str(e)


def _step1_inputs(sess, frozen):
    st.markdown(GT.INSTRUCTIONS[1])
    _figure(FIG.BASELINE_SVG, 420)
    st.markdown(GT.BASELINE_EXPLANATION)
    _num(sess, GT.BASELINE_LABEL, "f8i_base", "baseline", "float", 0.0, 2000.0, 1.0, 1, disabled=frozen)
    st.caption(GT.BASELINE_NOTE)
    _, problem = _setup_problem(sess.guide, "baseline")
    if problem:
        st.error(problem)
    return problem is None


def _step2_inputs(sess, frozen):
    st.markdown(GT.INSTRUCTIONS[2])
    _figure(FIG.CHECKERBOARD_SVG, 360)
    st.caption(GT.CHECKERBOARD_CAPTION)
    c = st.columns(3)
    with c[0]:
        _num(sess, "Inner corners — columns", "f8i_cols", "cols", "int", 2, 40, 1, 2, disabled=frozen)
    with c[1]:
        _num(sess, "Inner corners — rows", "f8i_rows", "rows", "int", 2, 40, 1, 2, disabled=frozen)
    with c[2]:
        _num(sess, "Square size (mm)", "f8i_sq", "square", "float", 1.0, 500.0, 0.5, 2, disabled=frozen)
    _, problem = _setup_problem(sess.guide, "board")
    if problem:
        st.error(problem)
    return problem is None


def _step3_content(svc):
    st.markdown(GT.INSTRUCTIONS[3])
    _recording_requirements(svc)
    return True


def _settings_rows(settings) -> tuple:
    b = settings["baseline"]
    return (("Checkerboard inner corners", f"{int(settings['cols'])} × {int(settings['rows'])}"), ("Checkerboard square size", f"{settings['square']:g} mm"),
            ("Physical stereo baseline", f"{b:g} mm" if b else "Not measured (estimated during calibration)"))


def _start(svc, sess):
    """The Start Calibration button's callback: the ONLY place a job is started.  Running before the page is drawn, the same run already shows the new job."""
    g = sess.guide.settings
    if sess.runner is not None:                                    # a second click that arrived late: the job already exists
        return
    try:
        svc.start_calibration(sess, S.parse_setup(g["cols"], g["rows"], g["square"], g["baseline"] or None))
    except S.ServiceError as e:
        st.session_state["f8i_start_error"] = str(e)


def _finished(svc, sess, rev):
    """Section 1.5 after the job: a short confirmation when there is a result to review (its quality is shown in 1.6), otherwise why there is none."""
    r = sess.runner
    result = r.result or {}
    outcome = result.get("outcome")
    if rev is not None and rev.usable:
        st.success(UT.CALIBRATE_DONE)
        _show_code(sess.job_code)
        return
    ended = UT.calibration_outcome(outcome)
    if ended:
        (st.info if outcome == "cancelled" else st.error)(ended[0])
        detail = str(result.get("error") or "")
        if outcome in ("rejected", "memory_limit", "timeout") and detail:
            st.markdown(detail)
        st.markdown(f"**What to do:** {ended[1]}")
    else:
        st.error(f"The calibration has finished: {LEVEL_STYLE[rev.level][0] if rev is not None else 'no result'}.")
        if rev is not None:
            if rev.headline:
                st.markdown(f"**{rev.headline}**")
            for p in rev.problems:
                st.markdown(UT.line("bad", p))
            RES.advice_lines(rev.level, rev.concerns, rev.problems)
        elif result.get("error"):
            st.markdown(str(result["error"])[:300])
    if sess.accepted is not None:
        st.info("Your accepted calibration is still active, and your work is unchanged.")
    st.markdown(UT.uploads_after_calibration(svc.slots_ready(sess), svc.store.limits.retry_retention_s))
    if outcome != "cancelled":
        _show_code(sess.job_code)
    st.button("Retry" if svc.retry_possible(sess) and svc.slots_ready(sess) else "Start a new calibration", key="f8i_clear", on_click=svc.clear_result, args=(sess,))


def _step5(svc, sess, rev):
    r = sess.runner
    if r is not None and not r.done:
        _running(svc, sess)
        return
    if r is not None:
        _finished(svc, sess, rev)
        return
    st.markdown(UT.CALIBRATE_INTRO)
    if sess.accepted is not None:
        st.warning("A calibration is already accepted. " + REPLACE_NOTE)
    g = sess.guide.settings
    rows = _settings_rows(g)
    st.table({"Setting": [name for name, _ in rows], "Value": [value for _, value in rows]}, hide_index=True)
    st.caption("To change a value, edit it in Section 1.1 or 1.2.")
    try:
        setup = S.parse_setup(g["cols"], g["rows"], g["square"], g["baseline"] or None); problem = None
    except S.ServiceError as e:
        setup, problem = None, str(e)
    if problem:
        st.error(problem)
    runner_limits = svc.limits
    st.markdown(UT.calibration_time_notice(max(1.0, min(runner_limits.timeout_s, svc.store.limits.lease_max_s - CR.lease_margin_s(runner_limits)))))
    both = svc.slots_ready(sess)
    sure = CONF.checkbox(UT.CALIBRATE_ACKNOWLEDGE, key="f8i_sure")
    blocker = svc.calibration_blocker()
    if blocker:
        st.warning(f"{blocker} **Start Calibration** is disabled here. To continue, start the application with `python run_local.py`, or go back to the first page and choose "
                   "**Upload Saved Calibration**.")
    st.button("Start Calibration", type="primary", key="f8i_start", disabled=not (both and setup and not blocker and sure), on_click=_start, args=(svc, sess))
    if st.session_state.get("f8i_start_error"):
        st.error(st.session_state.pop("f8i_start_error"))


def page_setup(svc, sess):
    g, r = sess.guide, sess.runner
    frozen = r is not None
    acks = _process_uploads(svc, sess)
    facts, rev = _facts(svc, sess)
    st.markdown("<div class='f8i-pagetitle'>Calibrate My Cameras</div>", unsafe_allow_html=True)
    st.markdown("Follow the instructions below to calibrate your stereo cameras using checkerboard videos.")
    blocker = svc.calibration_blocker() if r is None else None
    if blocker:
        st.error(f"{blocker} Do not upload recordings for it here: start the application with `python run_local.py`, or choose **Upload Saved Calibration** on the first page.")
    for n in range(1, GS.N_STEPS + 1):
        state = g.state(n, facts)
        with st.container(border=True, key=f"f8i_stepbox_{n}"):
            with st.container(key=f"f8i_stmark_{n}_{state}"):          # only this heading wrapper changes with the state; the widgets below keep their identity
                _step_head(n, state, g.locked_reason(n))
            if state == "locked":
                continue                                            # nothing interactive exists inside a locked step
            if n in GS.CONFIRM_STEPS:
                valid = _step1_inputs(sess, frozen) if n == 1 else _step2_inputs(sess, frozen) if n == 2 else _step3_content(svc)
                st.session_state[f"f8i_gc_{n}"] = g.confirmed[n]          # the session object is the single source of truth (set BEFORE the widget exists, so no widget-state error)
                CONF.checkbox(GS.CONFIRM_LABELS[n], key=f"f8i_gc_{n}", on_change=_confirm, args=(sess, n), disabled=frozen or not valid,
                            help="Locked while a calibration exists. Use Reset Calibration to change it." if frozen else None)
            elif n == 4:
                _step4(svc, sess, acks)
            elif n == 5:
                _step5(svc, sess, rev)
            else:
                RES.candidate(svc, sess, rev)
    if not sess.busy:
        _recovery(svc, sess)


def _cancel_calibration(svc, sess):
    if svc.cancel(sess):                                           # the job reports 'cancelled' only after its process has really stopped
        st.session_state["f8i_cancelling"] = sess.job_code


@st.fragment(run_every=1.0)
def _running(svc, sess):
    """The live status of the running job.  Only this fragment refreshes; once the job has ended the whole page is redrawn (section 1.5 shows the outcome, 1.6 opens)."""
    r = sess.runner
    if r is None or r.done:
        st.rerun()
    s = r.status()
    cancelling = st.session_state.get("f8i_cancelling") == sess.job_code
    title, stage, fraction = UT.calibration_progress(s, cancelling)
    st.markdown(f"<div class='f8i-working' role='status'><span class='f8i-spinner'></span>{title}</div>", unsafe_allow_html=True)
    st.markdown(UT.CALIBRATE_PROCESSING)
    st.markdown(f"**Current stage:** {stage}  \n**Elapsed time:** {UT.elapsed_clock(s['elapsed_s'])}")
    if fraction is not None:
        st.progress(fraction, text=UT.progress_text(fraction))
    st.caption(UT.CALIBRATE_KEEP_OPEN)
    st.button("Cancel Calibration", key="f8i_cancel", on_click=_cancel_calibration, args=(svc, sess), disabled=cancelling)
    _show_code(sess.job_code)


# ------------------------------------------------------------------ Option B: import
ROOM_CAPTURE_MODE = "video"          # this experiment uses stereo videos; it only fills a file that records no mode (an explicit non-video mode is rejected)


def page_import(svc, sess):
    st.markdown("<div class='f8i-pagetitle'>Upload Saved Calibration</div>", unsafe_allow_html=True)
    st.markdown(UT.IMPORT_INTRO)
    if sess.accepted is not None:
        st.warning("A calibration is already accepted. " + REPLACE_NOTE)
    max_mb = S.MAX_FILE_BYTES // MiB                              # the limit the review really enforces, also applied by the uploader
    with st.container(border=True, key="f8i_cal_card"):
        st.markdown("**Calibration File (JSON)**  \n" + UT.calibration_file_limits(max_mb))
        up = st.file_uploader("Calibration File (JSON)", type=["json"], key="f8i_cal_file", max_upload_size=max_mb, label_visibility="collapsed")
    base = st.number_input(UT.BASELINE_FIELD_LABEL, min_value=0.0, value=0.0, step=1.0, format="%.2f", key="f8i_cal_base")
    st.caption(UT.BASELINE_FIELD_GUIDANCE)
    if st.button("Review Calibration", type="primary", disabled=up is None, key="f8i_cal_go"):
        svc.import_saved(sess, up.getvalue(), capture_mode=ROOM_CAPTURE_MODE, baseline_mm=base or None)
        st.rerun()


# ------------------------------------------------------------------ review + accept (a recovered result or an uploaded file)
def page_review(svc, sess):
    rev = sess.review
    if rev is None:
        st.warning("There is nothing to review yet."); return
    st.subheader("Calibration Results", anchor=False)
    if rev.usable:
        st.caption(KIND_TEXT.get(rev.kind, rev.kind))
    RES.candidate(svc, sess, rev)


# ------------------------------------------------------------------ the accepted calibration (reached with Back from the room page; acceptance goes straight to Wall A)
def page_ready(svc, sess):
    if sess.accepted is None:
        st.warning("No calibration has been accepted yet."); return
    st.subheader("Calibration Results", anchor=False)
    RES.accepted(svc, sess)
    st.caption(REPLACE_NOTE)


# ------------------------------------------------------------------ room videos (upload + validation ONLY)
def _remove_slot(svc, sess, slot):
    """× pressed.  Significant downstream work -> ask first (the pending slot is kept per session in session state); otherwise delete at once."""
    if svc.removal_impact(sess, slot):
        st.session_state["f8i_rm_pending"] = slot
        return
    _do_remove(svc, sess, slot)


def _do_remove(svc, sess, slot):
    st.session_state.pop("f8i_rm_pending", None)
    try:
        svc.remove_room_video(sess, slot)
    except S.ServiceError as e:
        st.session_state["f8i_msg"] = str(e)


def _stored_card(info, r):
    """What the upload card may show about the held file: "complete" (shown as Verified) only after the server's room checks passed."""
    if not info:
        return None
    if info["state"] != "complete":
        state = "uploading"
    else:
        state = {RV.OK: "complete", RV.WARN: "complete", RV.ERROR: "rejected"}.get(r.status, "checking")
    return dict(name=info["name"], size=info["size"], state=state)


def _room_slot_card(svc, sess, ss, slot, acks, report, stored):
    r = report.slots[slot]
    lim = svc.room_store.limits
    camera = RV.SLOT_INFO[slot][1]
    # The uploader stays the FIRST element of the column with a fixed key, so removing / replacing a video never re-creates it.  Only its epoch changes to clear its own display.
    component.chunk_uploader(lim.default_chunk_bytes, lim.max_file_bytes, acks[slot], sess.epoch * 1000 + sess.room_slot_epoch.get(slot, 0), key=f"f8i_room_up_{slot}{W.suffix(sess)}", slot=slot, label=f"{camera.title()} Camera Video", theme="dark", variant="card", stored=_stored_card(stored, r))
    if acks[slot] and not acks[slot].get("ok") and not r.errors:         # a rejected file is explained once, below, not twice
        st.warning(UT.room_upload_error(acks[slot]))
    if r.facts.get("name"):
        with st.container(horizontal=True, horizontal_alignment="right", key=f"f8i_cardrow_{slot}{W.suffix(sess)}"):
            st.button("×", key=f"f8i_room_rm_{slot}{W.suffix(sess)}", type="tertiary", help="Remove video", on_click=_remove_slot, args=(svc, sess, slot))
    if ss.get("f8i_rm_pending") == slot:
        what = "; ".join(svc.removal_impact(sess, slot)) or "work that depended on it"
        st.warning(f"Removing this video will also discard {what}. This cannot be undone.")
        c = st.columns(2)
        c[0].button("Remove and discard", key=f"f8i_room_rm_yes_{slot}{W.suffix(sess)}", type="primary", width="stretch", on_click=_do_remove, args=(svc, sess, slot))
        c[1].button("Keep it", key=f"f8i_room_rm_no_{slot}{W.suffix(sess)}", width="stretch", on_click=lambda: st.session_state.pop("f8i_rm_pending", None))
    for m in r.errors:
        st.markdown(UT.line("bad", m))
    if r.errors:
        for action in dict.fromkeys(x.action for x in QF.video_feedback(report) if x.state == QF.FAILED and x.affected == r.label):
            st.caption(f"What to do: {action}")
    for m in r.warnings:
        st.markdown(UT.line("warn", m))
    if r.status == RV.PENDING and stored and stored["state"] == "complete":
        st.caption("The server is busy, so this video has not been checked yet.")
        st.button("Check again", key=f"f8i_room_check_{slot}{W.suffix(sess)}")


def _room_retention(lim):
    """The upload-retention facts for this page (same numbers as everywhere, derived from the real limits); the last line of ``UT.retention_lines`` names buttons this page does not have."""
    return UT.retention_lines(lim)[:3]


def _room_step(n, state):
    st.subheader(f"{GS.ROOM_SECTION_PREFIX}{n} {GS.ROOM_TITLES[n]}", anchor=False)
    if state == "locked":
        st.caption(f":material/lock: {GS.ROOM_LOCK_REASONS[n]}")
    elif state == "done":
        st.caption(":green[:material/check_circle: Completed]")
    else:
        st.caption(":red[:material/arrow_forward: Current step]")


def _room_confirm(sess, n, key):
    sess.guide.room.set_confirmed(n, st.session_state.get(key, False))


def _vp_apply(svc, sess, n):
    """Apply a viewpoint-count change for the ACTIVE wall (the service discards only that wall's incompatible work)."""
    st.session_state.pop("f8i_vp_pending", None)
    had_work = _vp_has_work(svc, sess)
    try:
        notes = svc.set_viewpoint_count(sess, sess.active_wall, n)
    except S.ServiceError as e:
        st.session_state["f8i_msg"] = str(e)
    else:
        if notes and had_work:                          # nothing is reported as discarded when there was nothing to discard
            st.session_state["f8i_msg"] = notes[0]


def _vp_has_work(svc, sess) -> bool:
    uploads = svc.room_store.job_status(sess.room_owner)["slots"] if svc.room_store is not None else {}
    return bool(uploads or sess.frames is not None or sess.measurement.result is not None)


def _vp_changed(svc, sess):
    """The radio changed.  Work that would be discarded -> ask first (the radio is put back until the visitor confirms); nothing to discard -> apply at once."""
    key = f"f8i_nvp{W.suffix(sess)}"; new, cur = st.session_state.get(key), sess.n_viewpoints
    if new == cur or new not in VPC.VALID_COUNTS:
        return
    st.session_state[key] = cur
    if _vp_has_work(svc, sess):
        st.session_state["f8i_vp_pending"] = new
    else:
        _vp_apply(svc, sess, new)


def _viewpoint_selector(svc, sess, ss):
    """Number of stereo viewpoints of the active measurement (2 or 3; defaults: two for the width and height, three for the length)."""
    key = f"f8i_nvp{W.suffix(sess)}"
    ss[key] = sess.n_viewpoints                                              # the session object is the single source of truth
    st.radio("Number of Stereo Viewpoints", VPC.VALID_COUNTS, key=key, horizontal=True, format_func=VPC.OPTION_LABEL.get, on_change=_vp_changed, args=(svc, sess))
    st.caption(VPC.VIEWPOINT_GUIDANCE)
    pend = ss.get("f8i_vp_pending")
    if pend in VPC.VALID_COUNTS and pend != sess.n_viewpoints:
        st.warning(f"Switch the {W.WALL_HEADING[sess.active_wall].lower()} to {pend} viewpoints? {VPC.CHANGE_WARNING}")
        c = st.columns(2)
        c[0].button("Switch and discard", key=f"f8i_vp_yes{W.suffix(sess)}", type="primary", width="stretch", on_click=_vp_apply, args=(svc, sess, pend))
        c[1].button("Keep the current choice", key=f"f8i_vp_no{W.suffix(sess)}", width="stretch", on_click=lambda: st.session_state.pop("f8i_vp_pending", None))


def _record_content(svc, sess, ss, ctx):
    """Section 2.2: the viewpoint choice, then the instructions, diagram and requirements of the chosen configuration."""
    _viewpoint_selector(svc, sess, ss)
    nvp = sess.n_viewpoints; height = sess.active_wall == "A"
    st.markdown(GT.recording_intro(nvp))
    _figure(FIG.VIEWPOINT_SVG[nvp], 520)
    st.caption(GT.DIAGRAM_CAPTIONS[nvp], text_alignment="center")
    st.markdown(GT.recording_instructions(nvp, height=height))
    if height:
        st.markdown(f"**{GT.HEIGHT_LIMITATION}**")
    st.markdown("##### Recording Requirements")
    rows = UT.room_requirements(n_viewpoints=nvp, min_s=RV.F6_LIMITS.min_duration_s, max_s=RV.F6_LIMITS.max_duration_s, min_fps=RV.F6_LIMITS.min_fps, max_fps=RV.F6_LIMITS.max_fps,
                                image_wh=ctx["image_size_wh"])
    st.table({"Parameter": [name for name, _ in rows], "Requirement": [value for _, value in rows]}, hide_index=True)


def _upload_content(svc, sess, ss, acks, report):
    """Section 2.3: limits, the upload cards grouped by viewpoint, one overall counter and the readiness notice."""
    lim = svc.room_store.limits
    nvp = sess.n_viewpoints; nv = 2 * nvp
    st.markdown(GT.ROOM_UPLOAD_INSTRUCTION + (" Upload one video at a time." if lim.max_active_uploads == 1 else ""))
    st.markdown(UT.room_upload_limits(per_file_mb=lim.max_file_bytes / MiB, total_mb=lim.max_disk_bytes / MiB))
    held = svc.room_store.job_status(sess.room_owner)["slots"]                 # computed after the upload protocol ran, so a finished upload is shown in the same run
    for vp in range(1, nvp + 1):
        st.markdown(f"##### {VPC.upload_heading(vp, nvp)}")
        cols = st.columns(2, gap="medium")
        for col, cam in zip(cols, ("left", "right")):
            with col:
                slot = f"p{vp}_{cam}"
                _room_slot_card(svc, sess, ss, slot, acks, report, held.get(slot))
    st.progress(report.n_valid / nv, text=f"{report.n_valid} of {nv} videos verified" + (f" · {report.n_rejected} not accepted" if report.n_rejected else ""))
    for m in report.set_errors:
        st.markdown(UT.line("bad", m))
    for m in report.set_warnings:
        st.markdown(UT.line("warn", m))
    if report.ready:
        st.success(UT.ROOM_READY)
    st.caption(UT.ROOM_RETENTION_NOTE, help=" ".join([*_room_retention(lim)[1:], "The upload storage is shared by both measurements."]))


def page_room(svc, sess):
    ss = st.session_state
    ctx = svc.calibration_context(sess)
    if ctx is None:
        st.warning("There is no accepted calibration in this session, so room videos cannot be uploaded. Calibrate (or import a calibration) and accept it first.")
        st.button("Go to the calibration", key="f8i_room_back0", on_click=_go, args=(sess, "home"))
        return
    if svc.room_store is None:
        st.error("Room video upload is not available on this server."); return
    rg = sess.guide.room
    # Uploads are handled only while step 3 is open; the readiness is recomputed from the backend on EVERY run (never from a stored flag), so an expired or replaced upload locks it again.
    step3_open = rg.unlocked(3)
    sfx = W.suffix(sess)
    slots = RV.slots_for(sess.n_viewpoints)
    acks = {slot: (handle(svc.room_store, sess.room_owner, sess.room_protos[slot], ss.get(f"f8i_room_up_{slot}{sfx}")) if step3_open else None) for slot in slots}
    report = svc.room_report(sess)
    ready = rg.can_continue(report.ready)
    st.markdown(f"<div class='f8i-pagetitle'>{W.WALL_HEADING[sess.active_wall]}</div>", unsafe_allow_html=True)
    st.success(UT.accepted_calibration_line(ctx["baseline_mm"], ctx["image_size_wh"]))
    advisory = UT.calibration_advisory(ctx["quality"], sess.accepted.concerns)
    if advisory:
        st.warning(advisory)
    for n in range(1, GS.ROOM_N_STEPS + 1):
        state = rg.state(n, report.ready)
        with st.container(border=True, key=f"f8i_stepbox_r{n}{sfx}"):
            with st.container(key=f"f8i_stmark_r{n}{sfx}_{state}"):         # Only the heading wrapper carries the state, so the uploaders are never re-created mid-upload
                _room_step(n, state)
            if state == "locked":
                continue                                            # nothing interactive exists inside a locked step
            if n == 1:
                if sess.active_wall == "A":                         # the one place that explains which dimensions each wall gives
                    _figure(FIG.ROOM_DIMENSIONS_SVG, 420)
                    st.caption(GT.ROOM_DIMENSIONS_CAPTION, text_alignment="center")
                st.markdown(GT.WALL_CHOICE_GUIDANCE[sess.active_wall])
                st.markdown(GT.ROOM_PREPARE)
                if sess.active_wall == "A":                         # stated once, with the first measurement
                    st.markdown(f"**{GT.METHOD_LIMITATION}**")
            elif n == 2:
                _record_content(svc, sess, ss, ctx)
            else:
                _upload_content(svc, sess, ss, acks, report)
                continue
            key = f"f8i_rc_{n}{sfx}"
            ss[key] = rg.confirmed[n]                  # the session object is the single source of truth (set BEFORE the widget exists)
            CONF.checkbox(GS.room_confirm_label(n, sess.n_viewpoints), key=key, on_change=_room_confirm, args=(sess, n, key))
    if st.button("Continue to Frame Selection", type="primary", key="f8i_to_frames", disabled=not ready):
        try:
            svc.go_frames(sess)
        except S.ServiceError as e:
            st.error(str(e))
        else:
            st.rerun()


def page_frames(svc, sess):
    """Frame selection and wall-boundary annotation (see ``f8_frames_page``)."""
    if svc.calibration_context(sess) is None or not sess.room_ready:
        svc.room_report(sess)
        if svc.calibration_context(sess) is None or not sess.room_ready:
            st.warning(f"Upload and validate the {VPC.count_word(sess.n_viewpoints)} room videos first.")
            if svc.calibration_context(sess) is not None:
                st.button("Go to the room videos", key="f8i_frames_back0", on_click=_go, args=(sess, "room"))
            return
    if sess.n_viewpoints == 3:
        import f8_three_view_page as TVP                      # three-viewpoint Wall B: its own frame sets and seven-line boundary workflow
        TVP.render_frames_3(svc, sess)
        return
    FP.render_frames(svc, sess)


def page_measure(svc, sess):
    """Measurement readiness, the gated measurement action and the results (see ``f8_measure_page``)."""
    MP.render_measure(svc, sess)


PAGES = dict(home=page_home, setup=page_setup, **{"import": page_import}, review=page_review, ready=page_ready, room=page_room, frames=page_frames, measure=page_measure)


JOB_KINDS = RES.JOB_KINDS


def in_import_workflow(sess) -> bool:
    """True on the pages of the Upload Saved Calibration workflow: the import page, the review of an uploaded file, and the accepted-calibration page of an uploaded file.
    Those pages show no reset control."""
    if sess.step == "import":
        return True
    if sess.step == "review":
        return sess.review is not None and sess.review.kind not in JOB_KINDS
    if sess.step == "ready":
        kind = (getattr(sess.accepted, "provenance", None) or {}).get("kind")
        return kind is not None and kind not in JOB_KINDS
    return False


RESET_PENDING = "f8i_reset_pending"


def _ask_reset():
    st.session_state[RESET_PENDING] = True


def _keep_progress():
    st.session_state.pop(RESET_PENDING, None)


def _do_reset(svc, sess):
    sess.reset_calibration(svc.store)
    for k in (RESET_PENDING, *(f"f8i_up_{slot}" for slot in SLOTS), "f8i_sure", "f8i_rec_code"):      # old widget values must not be replayed into the cleared session
        st.session_state.pop(k, None)
    if sess.step == "review":                      # the discarded candidate was under review: go back to the calibration choices
        sess.go("home")


def _reset_calibration_controls(svc, sess):
    """The one calibration reset (Calibrate My Cameras and a recovered result): confirmed first, limited to the calibration being prepared.  Not offered while one runs."""
    if sess.busy:
        st.session_state.pop(RESET_PENDING, None)
        st.caption("Reset Calibration is available again when the calibration has finished or been cancelled.")
        return
    if not st.session_state.get(RESET_PENDING):
        with st.container(key="f8i_reset_cal"):
            st.button("Reset Calibration", key="f8i_reset_cal_btn", on_click=_ask_reset)
        return
    with st.container(border=True, key="f8i_reset_box"):
        kept = " Your accepted calibration and your room measurement work are kept." if sess.accepted is not None else ""
        st.warning("Reset this calibration? Your confirmations, settings, calibration videos and any result you have not accepted will be discarded." + kept +
                   " Copy a recovery code first if you want to find a finished result again.")
        c = st.columns(2)
        c[0].button("Keep my progress", key="f8i_reset_cal_no", on_click=_keep_progress, width="stretch")
        c[1].button("Discard and reset", key="f8i_reset_cal_yes", type="primary", on_click=_do_reset, args=(svc, sess), width="stretch")


def render(svc, sess, ss):
    """The whole experiment."""
    st.html(CSS + CONF.CSS)
    if sess.accepted is not None:
        svc.touch(sess)                                 # an active visitor's uploads stay for the ordinary retention period (never past the absolute maximum)
    if sess.step not in ("setup", "review"):
        ss.pop(RESET_PENDING, None)                     # an unanswered reset question does not survive leaving the page
    _header(sess, ss)
    if ss.get("f8i_msg"):
        st.warning(ss.pop("f8i_msg"))
    PAGES[sess.step](svc, sess)
    if sess.step in ("home", "room", "frames", "measure", "ready") or in_import_workflow(sess):
        return                                      # no reset control: these pages hold no candidate calibration (an uploaded file is left with Back)
    st.divider()
    _reset_calibration_controls(svc, sess)
