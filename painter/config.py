"""Central configuration. Everything tunable lives here."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where drawingNNN.png files are written (override with PAINTINGS_DIR env var).
PAINTINGS_DIR = Path(os.getenv("PAINTINGS_DIR", PROJECT_ROOT / "paintings"))
PAINTING_FILENAME = "round_{iteration:03d}.png"
TRANSCRIPT_FILENAME = "conversation_log.md"   # full painter/critic conversation of the latest run

# Canvas
CANVAS_SIZE = 200          # logical units; the saved PNG is CANVAS_SIZE x CANVAS_SIZE pixels
SSAA = 4                   # supersampling factor for anti-aliasing
VIEW_SCALE = 4             # agents are shown the canvas upscaled by this factor (grid/rulers drawn on it)
GRID_STEP = 50             # major grid / ruler step in canvas units (minor = half)

# Longest subject description accepted (dashboard input and job manager). Override with MAX_SUBJECT_CHARS.
DEFAULT_SUBJECT = "a simple landscape"   # only used when a run is started with no subject text
MAX_SUBJECT_CHARS = int(os.getenv("MAX_SUBJECT_CHARS", "1000"))

# Loop
MAX_ITERATIONS = 30        # hard cap enforced by LoopAgent
APPROVAL_SCORE = 8         # critic may only stop the loop with a score >= this

# Safety limits
MAX_TOOL_CALLS_PER_TURN = 80   # painter tool-call budget per iteration
MAX_ERRORS_PER_TURN = 8        # after this many tool errors the painter is told to wrap up
MAX_LAYERS = 300               # layers kept on the canvas
MAX_POINTS = 150               # points per polygon / curve

# Model: an OpenAI-compatible endpoint reached through LiteLLM (key comes from LEHMUS_API_KEY in .env).
# The model MUST support tool calling and image input (both agents are sent images).
LLM_MODEL = os.getenv("LEHMUS_MODEL", "openai/wnofibsjlomanbprgbdp")
LLM_API_BASE = os.getenv("LEHMUS_API_BASE", "https://api.lehmus-ai.oulu.fi/v1")

APP_NAME = "painter"
