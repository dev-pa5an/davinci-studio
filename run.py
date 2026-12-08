"""Run the painter/critic loop from the command line.

    python run.py                      # draws the subject prompt stored in subject.txt
    python run.py "a sailboat at sunset"

Needs LEHMUS_API_KEY - put it in a .env file or export it.
Output (in paintings/): round_001.png, round_002.png, ... one image per round, conversation_log.md (the full
painter/critic conversation) and run_summary.json.
(Prefer a UI?  streamlit run dashboard.py)
"""
import asyncio
import logging
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from painter import store
from painter.runner import run_painting


def _print(event: dict) -> None:
    tag = f"[{event['agent']}]"
    if event["kind"] == "error":
        print(f"  {tag} ERROR {event['text']}")
    elif event["kind"] == "note":
        print(f"{tag} {event['text']}")
    else:
        print(f"  {tag} {event['text']}")


async def main(subject: str) -> None:
    logging.basicConfig(level=logging.WARNING)
    result = await run_painting(subject, emit=_print)
    print(f"\nStopped after {result['iterations']} iteration(s): {result['stop_reason']}")
    print(f"Final painting: {result['final_painting']}")
    print(store.format_critique(result["critique"]))


if __name__ == "__main__":
    subject = " ".join(sys.argv[1:]).strip()
    if not subject:                                   # default: the subject prompt in subject.txt
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "subject.txt"), encoding="utf-8") as f:
                subject = " ".join(f.read().split())
        except OSError:
            subject = ""
    if not subject:
        sys.exit('usage: python run.py "what to draw"   (or put the prompt in subject.txt)')
    asyncio.run(main(subject))
