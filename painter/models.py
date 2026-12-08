"""Model factory. Both agents use the same LiteLLM-served model."""
import os

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

from . import config

load_dotenv()


def make_model() -> LiteLlm:
    return LiteLlm(
        model=config.LLM_MODEL,
        api_base=config.LLM_API_BASE,
        api_key=os.environ.get("LEHMUS_API_KEY"),
    )
