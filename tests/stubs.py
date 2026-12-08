"""Minimal stand-ins for google-adk / google-genai so the tests run without them.

install() is a no-op when the real packages are importable, so on a machine with ADK
installed the tests exercise the real classes for the symbols we use.
"""
import sys
import types as pytypes
from types import SimpleNamespace


def install():
    try:
        import google.adk  # noqa: F401
        import google.genai  # noqa: F401
        return
    except ImportError:
        pass

    def mod(name, **attrs):
        m = pytypes.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class Part:
        def __init__(self, text=None, inline_data=None, function_response=None):
            self.text, self.inline_data, self.function_response = text, inline_data, function_response

        @classmethod
        def from_bytes(cls, *, data, mime_type):
            return cls(inline_data=SimpleNamespace(data=data, mime_type=mime_type))

    class Content:
        def __init__(self, role=None, parts=None):
            self.role, self.parts = role, parts or []

    class _Agent:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class ToolContext:  # type annotation only
        pass

    class LiteLlm:
        def __init__(self, **kw):
            self.kw = kw

    if "dotenv" not in sys.modules:
        try:
            import dotenv  # noqa: F401
        except ImportError:
            mod("dotenv", load_dotenv=lambda *a, **k: False)

    google = sys.modules.get("google") or mod("google")
    google.__path__ = getattr(google, "__path__", [])
    types_mod = mod("google.genai.types", Part=Part, Content=Content)
    genai = mod("google.genai", types=types_mod)
    adk = mod("google.adk")
    agents = mod("google.adk.agents", LlmAgent=type("LlmAgent", (_Agent,), {}),
                 LoopAgent=type("LoopAgent", (_Agent,), {}))
    models = mod("google.adk.models")
    lite = mod("google.adk.models.lite_llm", LiteLlm=LiteLlm)
    models.lite_llm = lite
    adk.models = models
    tools = mod("google.adk.tools")
    tool_context = mod("google.adk.tools.tool_context", ToolContext=ToolContext)
    google.genai, google.adk = genai, adk
    adk.agents, adk.tools = agents, tools
    tools.tool_context = tool_context


class FakeActions:
    escalate = False
    skip_summarization = False


class FakeToolContext:
    def __init__(self, state=None):
        self.state = {} if state is None else state
        self.actions = FakeActions()


class FakeCallbackContext:
    def __init__(self, state=None, user_text=None):
        self.state = {} if state is None else state
        self.user_content = None
        if user_text is not None:
            from google.genai import types
            self.user_content = types.Content(role="user", parts=[types.Part(text=user_text)])


class FakeLlmRequest:
    def __init__(self, contents=None):
        self.contents = contents or []


class FakeTool:
    def __init__(self, name):
        self.name = name
