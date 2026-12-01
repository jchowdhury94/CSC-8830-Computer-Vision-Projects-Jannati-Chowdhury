"""Start the LOCAL visitor application "Measure a Room Using Your Own Stereo Videos" (calibration, room videos, Wall A and Wall B).  It is a standalone app, separate from the main website (home.py).

    python Modules/Module_7/room_measurement_question_3/run_f8_integrated_app.py [port] [--enable-full-calibration --max-tree-rss-mb=<MB>]    ->  http://127.0.0.1:8640 (default)

The app opens directly on its home page (no password).  Full calibration stays DISABLED unless ``--enable-full-calibration`` is given
(it only sets F8_ENABLE_FULL_CALIBRATION=1 for the child server).  Binds to 127.0.0.1 only; dark theme with the Module 7 red accent; no usage statistics.
Wall A (width and height) and Wall B (length) measurements run in this local app; the public website shows the saved results and the Setup Instructions.
``--enable-full-calibration`` REQUIRES ``--max-tree-rss-mb=<256..65536>`` (use the ``=`` form).  The limit applies to the app process + the calibration worker and its children
(resident memory, measured with ``ps`` on macOS); the worker is stopped when it is exceeded, and a full run is refused when the limit cannot be measured (F8_REQUIRE_MEMORY_GUARD=1 is set).
There is deliberately no default: see Modules/Module_7/README.md, "Installation and Execution"."""
import os
import socket
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent / "visitor_workflow" / "app_f8_integrated.py"
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
RSS_RANGE = (256.0, 65536.0)


def parse_rss_limit(argv):
    """-> (limit_mb | None, problem | None).  Only the ``--max-tree-rss-mb=<number>`` form; a value outside RSS_RANGE or not a finite number is a problem."""
    vals = [a.split("=", 1)[1] for a in argv if a.startswith("--max-tree-rss-mb=")]
    if not vals:
        return None, None
    try:
        v = float(vals[-1])
    except ValueError:
        return None, "--max-tree-rss-mb must be a number of megabytes"
    if not (v == v and RSS_RANGE[0] <= v <= RSS_RANGE[1]):
        return None, f"--max-tree-rss-mb must be between {RSS_RANGE[0]:g} and {RSS_RANGE[1]:g}"
    return v, None
PORT = int(ARGS[0]) if ARGS else 8640

if __name__ == "__main__":
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0: raise SystemExit(f"port {PORT} is already in use; pass another port: python {Path(__file__).name} <port>")
    env = dict(os.environ)
    limit, problem = parse_rss_limit(sys.argv[1:])
    for k in ("F8_MAX_TREE_RSS_MB", "F8_REQUIRE_MEMORY_GUARD"):
        env.pop(k, None)                                                    # only the flags below decide; an inherited value never enables or weakens the guard
    if problem:
        raise SystemExit(problem)
    if "--enable-full-calibration" in sys.argv:
        if limit is None:
            raise SystemExit("--enable-full-calibration requires an explicit memory limit, e.g. --max-tree-rss-mb=3000 (see Modules/Module_7/README.md, 'Installation and Execution')")
        env["F8_ENABLE_FULL_CALIBRATION"] = "1"; env["F8_MAX_TREE_RSS_MB"] = f"{limit:g}"; env["F8_REQUIRE_MEMORY_GUARD"] = "1"
    else:
        env.pop("F8_ENABLE_FULL_CALIBRATION", None)                          # an inherited value must not silently enable full calibration
    env["F8_LOCAL_CALIBRATION_LIMITS"] = "1"                                  # larger calibration-video limits for this local application (chunk_store.calibration_limits)
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.address", "127.0.0.1", "--server.port", str(PORT), "--server.headless", "true", "--server.maxUploadSize", "10",
           "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal", "--theme.base", "dark", "--theme.primaryColor", "#C9363E"]
    print(f"Room measurement visitor app (starting): http://127.0.0.1:{PORT}  ·  full calibration {'ENABLED (memory limit ' + env['F8_MAX_TREE_RSS_MB'] + ' MB)' if env.get('F8_ENABLE_FULL_CALIBRATION') == '1' else 'disabled'}")
    raise SystemExit(subprocess.call(cmd, env=env))
