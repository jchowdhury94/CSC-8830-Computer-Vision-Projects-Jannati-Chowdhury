"""The calibration results shown in section 1.6, on the review page and on the accepted-calibration page (Streamlit drawing only).

One component for every source (a new calibration, a recovered result, an uploaded file).  Every number shown is a stored value of that calibration (``Review.facts``);
a value the file does not hold is reported as not available.  Acceptance goes through ``VisitorCalibrationService.accept``; nothing here changes a rule or a threshold.
"""
from __future__ import annotations

import hashlib

import streamlit as st

import f8_confirm as CONF
import f8_ui_text as UT
import f8_visitor_service as S
import f8_walls as W
import quality_feedback as QF
import room_frames as RF

DOWNLOAD_NAME = "stereo_camera_calibration.json"   # file name only: the upload page validates a saved calibration by its content
JOB_KINDS = ("f8_job", "f8_recovered")           # reviews that come from a calibration made in this app; every other kind is a saved calibration file
QUALITY_BOX = {S.GOOD: st.success, S.QUESTIONABLE: st.warning, S.NOT_ASSESSED: st.info}


def token(rev) -> str:
    """A stable identity of one usable candidate, for widget keys: a rebuilt review of the same job keeps it, a different calibration never inherits its answers."""
    numbers = RF.calibration_id(rev.contract_for_accept(True))
    return hashlib.sha256(f"{rev.kind}|{rev.level}|{rev.job_id}|{numbers}".encode()).hexdigest()[:16]


def is_accepted(svc, sess, rev) -> bool:
    """Whether exactly this candidate is the accepted calibration."""
    accepted = None if sess.accepted is None else sess.accepted.review
    return accepted is not None and svc.is_active(sess, rev) and token(accepted) == token(rev)


def _all_concerns(rev) -> list:
    return list(dict.fromkeys(c for c in (*rev.concerns, *rev.f6_warnings) if c != S.NOT_ASSESSED_CONCERN))


def _px(v):
    return UT.NOT_AVAILABLE if v is None else f"{v:.3f} px"


def _mm(v):
    return UT.NOT_AVAILABLE if v is None else f"{v:.1f} mm"


def _metrics(rev):
    f = rev.facts
    label, poses = "Checkerboard Poses", f.get("poses")
    if poses is None and f.get("stereo_pairs") is not None:         # an earlier-version file records the stereo pairs of its fit
        label, poses = "Stereo Checkerboard Pairs", f["stereo_pairs"]
    cards = (("Left Camera RMS", _px(f.get("rms_left"))), ("Right Camera RMS", _px(f.get("rms_right"))),
             ("Stereo RMS", _px(f.get("rms_stereo"))), (label, UT.NOT_AVAILABLE if poses is None else f"{int(poses)}"),
             ("Original Estimated Baseline" if f.get("historical_baseline") else "Estimated Baseline", _mm(f.get("estimated_baseline"))), ("Baseline Used", _mm(rev.baseline_used_mm)))
    for i in range(0, len(cards), 2):
        for column, (name, value) in zip(st.columns(2), cards[i:i + 2]):
            column.metric(name, value, border=True)
    st.markdown(UT.RMS_NOTE)
    st.caption(f"Room measurement uses a baseline of {rev.baseline_used_mm:g} mm ({UT.result_baseline_phrase(rev.kind, rev.baseline_source, rev.baseline_entered)}).")
    if f.get("historical_baseline"):
        st.caption(UT.ORIGINAL_BASELINE_NOTE)
    stored = rev.stored_baseline_mm
    if stored is not None and abs(stored - rev.baseline_used_mm) > 1e-9:
        st.caption(f"Baseline stored in the file, replaced by your entry: {stored:g} mm.")
    if rev.ignored_baseline_mm is not None:
        st.markdown(UT.line("warn", f"The {rev.ignored_baseline_mm:g} mm you entered is **not** used: this kind of file keeps its own stored baseline of {rev.baseline_used_mm:g} mm."))


def _setup_table(rev):
    f = rev.facts
    w, h = rev.image_size_wh
    pattern, square = f.get("pattern"), f.get("square_mm")
    st.markdown("##### Calibration Setup")
    rows = [("Image resolution", f"{w} × {h} px"), ("Checkerboard inner corners", f"{pattern[0]} × {pattern[1]}" if pattern else None),
            ("Checkerboard square size", f"{square:g} mm" if square else None)]
    rows = [r for r in rows if r[1] is not None]                    # optional settings a file does not record are left out
    st.table({"Parameter": [r[0] for r in rows], "Value": [r[1] for r in rows]}, hide_index=True)


def _validated_saved_file(rev) -> bool:
    """A saved file that passed the compatibility checks and records no quality assessment."""
    return rev.usable and rev.level == S.NOT_ASSESSED and rev.kind not in JOB_KINDS


def _quality(rev):
    concerns = _all_concerns(rev)
    explanation = UT.quality_explanation(concerns)
    heading = UT.QUALITY_HEADING[rev.level]
    if _validated_saved_file(rev):
        heading, text = UT.VALIDATED_HEADING, f"{UT.VALIDATED_EXPLANATION} {explanation}".strip()
    elif rev.level == S.NOT_ASSESSED:
        text = f"{UT.NOT_ASSESSED_EXPLANATION} {explanation}".strip()
    elif rev.level == S.GOOD:
        text = explanation or UT.GOOD_EXPLANATION
    else:
        text = explanation or rev.headline or UT.AFFECTS
    QUALITY_BOX[rev.level](f"**{heading}**  \n{text}")
    modes = rev.contract_for_accept(True).get("capture_mode") or {}
    if not (modes.get("left") == "video" and modes.get("right") == "video"):
        st.markdown(UT.line("warn", "This calibration is not marked as **video** for both cameras, so room videos would be rejected with it."))


def _matrix(values, digits):
    st.table([[f"{v:.{digits}f}" for v in row] for row in values])


def _details(rev):
    f = rev.facts
    with st.expander("View Calibration Details"):
        st.markdown("The intrinsic parameters describe each camera's focal lengths, principal point and lens distortion. The extrinsic parameters describe the relative rotation and "
                    "translation between the two cameras.")
        for side, symbol, key in (("Left", "K_L", "K1"), ("Right", "K_R", "K2")):
            st.markdown(f"**{side} intrinsic matrix** ${symbol}$ (pixels)")
            _matrix(f[key], 4)
        st.markdown("**Distortion coefficients**")
        st.table({"Coefficient": ["k1", "k2", "p1", "p2", "k3"], "Left": [f"{v:.6f}" for v in f["D1"]], "Right": [f"{v:.6f}" for v in f["D2"]]}, hide_index=True)
        note = UT.distortion_note(f)
        if note:
            st.caption(note)
        if f.get("R"):
            st.markdown("**Stereo rotation matrix** $R$ (right camera relative to left)")
            _matrix(f["R"], 6)
        if f.get("T"):
            st.markdown("**Stereo translation vector** $T$ (mm)")
            st.table({"Component": ["Tx", "Ty", "Tz"], "Value (mm)": [f"{v:.4f}" for v in f["T"]]}, hide_index=True)
        st.caption(UT.pose_note(shown=bool(f.get("R") or f.get("T")), retained=bool(f.get("retained_extrinsics"))))
        rows = [(name, text) for name, text in (
            ("Median epipolar distance", None if f.get("epipolar_median") is None else f"{f['epipolar_median']:.3f} px"),
            ("Discarded checkerboard poses", None if f.get("discarded") is None else f"{int(f['discarded'])}")) if text is not None]
        if rows:
            st.markdown("**Diagnostics**")
            st.table({"Diagnostic": [r[0] for r in rows], "Value": [r[1] for r in rows]}, hide_index=True)


def _recommendations(rev):
    concerns = _all_concerns(rev)
    if not concerns:
        return
    with st.expander("Recommendations for Improving Calibration"):
        st.caption("These notes are advisory: this calibration can be used.")
        sync = UT.synchronization_note(rev.facts)
        notes = [*(UT.concern_evidence(c) for c in concerns), *([sync] if sync else [])]
        st.markdown("**What was detected**\n\n" + "\n".join(f"- {n}" for n in notes))
        st.markdown("**What may help**\n\n" + "\n".join(f"- {n}" for n in UT.recommendations(concerns)))


def advice(level, concerns=(), problems=()) -> list:
    """``quality_feedback`` for the notes the calibration really raised: [(item, [raw notes])], one entry per distinct recommendation."""
    out = {}
    for item in QF.calibration_feedback(level, tuple(c for c in concerns if c != S.NOT_ASSESSED_CONCERN), problems):
        if item.state in (QF.NEEDS, QF.FAILED):
            notes = out.setdefault((item.what, item.action), (item, []))[1]
            if item.detail and item.detail not in notes:
                notes.append(item.detail)
    return list(out.values())


def advice_lines(level, concerns=(), problems=()):
    """The notes of a calibration that cannot be used, each with its practical recommendation.  A blocking problem is already listed above, so only its recommendation is added."""
    for item, notes in advice(level, concerns, problems):
        failed = item.state == QF.FAILED
        st.markdown(UT.line("bad" if failed else "warn", f"{item.what} **What to do:** {item.action}"))
        if notes and not failed:
            st.caption("Calibration note: " + " | ".join(notes))


def show(rev):
    """The results of one usable calibration: metrics, setup, quality and the optional details."""
    _metrics(rev)
    _setup_table(rev)
    _quality(rev)
    _details(rev)
    _recommendations(rev)


def _download(data, file_name, key):
    if data is not None:
        st.download_button(UT.DOWNLOAD_LABEL, data, file_name=file_name, mime="application/json", key=key, icon=":material/download:")


def to_room(sess):
    """The one way on to the Wall A room page (``VisitorSession.go`` re-checks that a calibration is accepted)."""
    try:
        W.go(sess, st.session_state, "room")
    except S.ServiceError as e:
        st.session_state["f8i_msg"] = str(e)


def _keep_active(svc, sess):
    try:
        svc.keep_active(sess)
    except S.ServiceError as e:
        st.session_state["f8i_msg"] = str(e)


def _keep_button(svc, sess):
    st.button("Keep my current calibration", key="f8i_keep_cal", on_click=_keep_active, args=(svc, sess))


def candidate(svc, sess, rev):
    """A calibration waiting for a decision: results, download and acceptance.  Nothing is accepted without the button."""
    if not rev.usable:                                   # fails essential validation: its reasons only, and no way to accept it
        st.error(f"**{UT.QUALITY_HEADING[rev.level]}**" + (f"  \n{rev.headline}" if rev.headline else ""))
        for p in rev.problems:
            st.markdown(UT.line("bad", p))
        advice_lines(rev.level, _all_concerns(rev), rev.problems)
        if sess.accepted is not None:
            st.info("Your current calibration is still active, and your work is unchanged.")
            _keep_button(svc, sess)
        st.button(UT.ACCEPT_LABEL, type="primary", key="f8i_accept", disabled=True)
        return
    show(rev)
    _download(svc.result_bytes(sess, rev), DOWNLOAD_NAME, "f8i_dl_result")          # only a calibration made in this app has a saved document
    if is_accepted(svc, sess, rev):
        st.success("You accepted this calibration. Your work is kept.")
        st.button("Continue to Room Measurement", type="primary", key="f8i_to_room", on_click=to_room, args=(sess,))
        return
    key = token(rev)
    reviewed_only = _validated_saved_file(rev) and not _all_concerns(rev)      # nothing was identified as a limitation
    ack = CONF.checkbox(UT.ACKNOWLEDGE_REVIEWED if reviewed_only else UT.ACKNOWLEDGE_LIMITATIONS, key=f"f8i_ack_{key}") if rev.requires_acknowledgement else False
    replace_ok = True
    if sess.accepted is not None:
        if svc.is_active(sess, rev):
            st.info("These are the same calibration numbers as the active calibration. Your work is kept.")
        else:
            impact = svc.replacement_impact(sess)
            st.warning("Your current calibration stays active until you accept this one." + (f" Accepting it discards: {'; '.join(impact)}. Uploaded videos are kept and checked again." if impact else
                                                                                          " Accepting it replaces the current calibration; uploaded videos are kept and checked again."))
            if impact:
                replace_ok = CONF.checkbox("Replace the current calibration and discard that work.", key=f"f8i_replace_{key}")
        _keep_button(svc, sess)
    if st.button(UT.ACCEPT_LABEL, type="primary", key="f8i_accept", disabled=not (rev.can_accept(ack) and replace_ok)):
        try:
            res = svc.accept(sess, acknowledged=ack)
        except S.ServiceError as e:
            st.error(str(e))
        else:
            if res.ok:
                to_room(sess)
                st.rerun()
            st.error("This calibration was rejected by the measurement checks.")
            for m in res.problems:
                st.markdown(UT.line("bad", m))


def accepted(svc, sess):
    """The accepted calibration, shown again (reached with Back from the room page): results, download and the way on."""
    a = sess.accepted
    st.success("Calibration accepted. You are ready for room measurement.")
    if a.review is not None:
        show(a.review)
    if a.document is not None:
        _download(a.document, DOWNLOAD_NAME, "f8i_dl_contract")
    else:
        _download(svc.contract_json(sess), "calibration_contract.json", "f8i_dl_contract")
    st.button("Continue to Room Measurement", type="primary", key="f8i_to_room", on_click=to_room, args=(sess,))
