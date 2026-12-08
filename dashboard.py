"""Streamlit dashboard for the painter/critic loop.

    streamlit run dashboard.py

Type a subject, press Draw. The agents run on a background thread (painter.jobs); this script only
starts/stops the job and renders what is in the paintings folder, re-running itself every
POLL_SECONDS while a job is active. The newest drawing is shown in the main area; every drawing is
listed in the sidebar and can be clicked to view it.
"""
import os
import time

import streamlit as st
from dotenv import load_dotenv
from PIL import Image

load_dotenv()

from painter import config  # noqa: E402  (after load_dotenv so .env is visible to the model setup)
from painter.gallery import list_drawings  # noqa: E402
from painter.jobs import DONE, ERROR, IDLE, RUNNING, STOPPED, PaintingJob  # noqa: E402

POLL_SECONDS = 1.5
VIEW_SCALE = 3          # the saved PNG is 200x200; the main view shows it enlarged 3x
THUMB_WIDTH = 200
MAX_ROUNDS = config.MAX_ITERATIONS

st.set_page_config(page_title="Davinci Studio", page_icon="🎨", layout="wide")


@st.cache_resource
def get_job() -> PaintingJob:
    """One job per server process, shared by every browser session and every script re-run."""
    return PaintingJob()


def select_drawing(name):
    """Sidebar click handler. None means 'follow the latest drawing'."""
    st.session_state["selected"] = name


def load_image(path, scale=1):
    """Open a saved PNG; returns None if it cannot be read (e.g. caught mid-write)."""
    try:
        with Image.open(path) as im:
            im.load()
            img = im.convert("RGB")
    except Exception:  # noqa: BLE001 - a bad frame must not crash the dashboard
        return None
    if scale != 1:
        img = img.resize((img.width * scale, img.height * scale), Image.LANCZOS)
    return img


# --------------------------------------------------------------------------- state
job = get_job()
snap = job.snapshot()
state = snap["state"]
running = state == RUNNING
since = snap["started_at"] if state != IDLE else None   # hide the previous run's files while a new one starts
drawings = list_drawings(config.PAINTINGS_DIR, since=since)
latest = drawings[-1] if drawings else None
selected_name = st.session_state.get("selected")
current = next((d for d in drawings if d.name == selected_name), latest)

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Drawings")
    if not drawings:
        st.caption("Nothing drawn yet. Each iteration's drawing will appear here.")
    else:
        st.caption("Click a drawing to view it in the main area.")
        for d in reversed(drawings):                      # newest first
            is_latest = d is latest
            thumb = load_image(d.path)
            if thumb is not None:
                st.image(thumb, width=THUMB_WIDTH)
            label = f"Iteration {d.iteration}"
            if d.score is not None:
                label += f" · {d.score}/10"
            if is_latest:
                label += " · latest"
            st.button(label, key=f"pick_{d.name}", on_click=select_drawing,
                      args=(None if is_latest else d.name,),
                      type="primary" if d is current else "secondary")

# --------------------------------------------------------------------------- header + input
st.title("🎨 AI Painter")
st.caption(f"A painter agent draws, a critic agent reviews it, and they repeat until the critic is satisfied "
           f"(at most {MAX_ROUNDS} rounds).")

has_key = bool(os.environ.get("LEHMUS_API_KEY"))
if not has_key:
    st.warning("`LEHMUS_API_KEY` is not set. Add it to your `.env` file and restart the dashboard.")

with st.form("draw_form"):
    subject = st.text_area("What should I draw?", key="subject_input", height=100,
                           max_chars=config.MAX_SUBJECT_CHARS, disabled=running,
                           placeholder="e.g. a red barn in a snowy field at dusk, with a lit window")
    submitted = st.form_submit_button("🎨 Draw", type="primary", disabled=running or not has_key)
st.caption("Ideas: a sailboat at sunset · a robot waving · a bowl of fruit · a lighthouse on a cliff · a bicycle")

if submitted:
    if not (subject or "").strip():
        st.warning("Type what you want drawn first.")
    elif job.start(subject):
        st.session_state["selected"] = None               # follow the new run's latest drawing
        st.rerun()
    else:
        st.warning("A drawing is already in progress.")

# --------------------------------------------------------------------------- status
if running:
    reviewed = sum(1 for d in drawings if d.critique)
    drawn = len(drawings)
    if snap["stopping"]:
        text = "Stopping after the current step..."
    elif drawn > reviewed:
        text = f"Round {drawn} of {MAX_ROUNDS}: the critic is reviewing drawing {drawn}..."
    else:
        text = f"Round {min(drawn + 1, MAX_ROUNDS)} of {MAX_ROUNDS}: the painter is drawing..."
    st.progress(min(1.0, reviewed / MAX_ROUNDS), text=f"“{snap['subject']}” — {text}")
    if not snap["stopping"] and st.button("⏹ Stop", key="stop_btn"):
        job.stop()
        st.rerun()
elif state == DONE:
    res = snap["result"] or {}
    rounds = res.get("iterations") or len(drawings)
    if not drawings:
        st.warning("The run finished but produced no drawing. Open the activity log below for details.")
    elif res.get("approved"):
        st.success(f"The critic approved it after {rounds} round(s) (score {res.get('final_score')}/10).")
    else:
        st.info(f"Finished after {rounds} round(s) without the critic's approval "
                f"(limit {MAX_ROUNDS}). Showing the latest drawing.")
elif state == STOPPED:
    st.info("Stopped. The drawings made so far are kept.")
elif state == ERROR:
    st.error(f"The painting run failed: {snap['error']}")
    if drawings:
        st.caption("Drawings made before the failure are kept.")

# --------------------------------------------------------------------------- main viewer
if current is None:
    if running:
        st.info("The painter is planning and sketching the first version. It will appear here shortly.")
    elif state == IDLE:
        st.info("Enter a subject above and press **Draw**.")
else:
    img = load_image(current.path, VIEW_SCALE)
    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"Iteration {current.iteration}" + (" · latest" if current is latest else ""))
        if img is None:
            st.caption("This image could not be read yet; it will refresh automatically.")
        else:
            st.image(img, width=img.width)
        try:
            st.download_button("⬇ Download PNG", data=current.path.read_bytes(), file_name=current.name,
                               mime="image/png", key=f"dl_{current.name}")
        except OSError:
            pass
    with right:
        crit = current.critique
        if crit:
            st.metric("Critic score", f"{crit.get('score')}/10")
            if crit.get("satisfied"):
                st.success("Approved by the critic")
            if crit.get("summary"):
                st.write(crit["summary"])
            if crit.get("strengths"):
                st.markdown("**What works**\n" + "\n".join(f"- {x}" for x in crit["strengths"]))
            if crit.get("improvements") and not crit.get("satisfied"):
                st.markdown("**To improve**\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(crit["improvements"], 1)))
        elif running and current is latest:
            st.info("The critic is reviewing this drawing...")
        else:
            st.caption("No critique recorded for this drawing.")
        if current.painter_notes:
            st.markdown("**Painter's note**")
            st.write(current.painter_notes)

if snap["log"]:
    with st.expander("Activity log"):
        st.code("\n".join(f"[{e['agent']}] {e['text']}" for e in snap["log"][-60:]), language=None)

# --------------------------------------------------------------------------- live updates
if running:
    time.sleep(POLL_SECONDS)
    st.rerun()
