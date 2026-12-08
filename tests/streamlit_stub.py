"""A recording fake of the parts of Streamlit that dashboard.py uses.

It lets the real dashboard script run (and be asserted on) without Streamlit installed. It is NOT a
substitute for running the app in a browser: it checks our logic, not Streamlit's rendering.
"""
import types


class RerunSignal(Exception):
    """Raised by st.rerun(), like Streamlit's RerunException."""


class SessionState(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


class _Ctx:
    def __init__(self, st, name):
        self.st, self.name = st, name

    def __enter__(self):
        self.st._stack.append(self.name)
        return self

    def __exit__(self, *a):
        self.st._stack.pop()
        return False


class FakeStreamlit(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state = SessionState()
        self.calls = []
        self._stack = ["main"]
        self._cache = {}
        self.callbacks = {}          # button key -> (on_click, args), as registered by the last run
        self.pressed = set()         # non-callback buttons that read as clicked in the next run
        self.text_input_value = ""
        self.submit = False
        self.rerun_requested = False
        self.sidebar = _Ctx(self, "sidebar")

    # ---- recording helpers ----
    def _rec(self, name, args, kwargs):
        self.calls.append((self._stack[-1], name, args, kwargs))

    def find(self, name, container=None):
        return [(a, k) for c, n, a, k in self.calls if n == name and (container is None or c == container)]

    def texts(self, *names):
        """First positional arg of every call to the given element names."""
        return [a[0] for c, n, a, k in self.calls if n in names and a]

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def element(*args, **kwargs):
            self._rec(name, args, kwargs)
        return element

    # ---- elements with behaviour ----
    def cache_resource(self, fn=None, **kw):
        def deco(f):
            def wrapper(*a, **k):
                if f.__name__ not in self._cache:
                    self._cache[f.__name__] = f(*a, **k)
                return self._cache[f.__name__]
            return wrapper
        return deco(fn) if callable(fn) else deco

    def button(self, label, *a, key=None, on_click=None, args=(), **kw):
        self._rec("button", (label,), {"key": key, **kw})
        if on_click is not None:
            self.callbacks[key] = (on_click, args)
        return key in self.pressed

    def form(self, key, **kw):
        self._rec("form", (key,), kw)
        return _Ctx(self, "form")

    def text_input(self, label, **kw):
        self._rec("text_input", (label,), kw)
        return self.text_input_value

    def text_area(self, label, **kw):
        self._rec("text_area", (label,), kw)
        return self.text_input_value

    def form_submit_button(self, label, **kw):
        self._rec("form_submit_button", (label,), kw)
        return self.submit

    def columns(self, spec, **kw):
        n = spec if isinstance(spec, int) else len(spec)
        return [_Ctx(self, f"col{i}") for i in range(n)]

    def expander(self, label, **kw):
        self._rec("expander", (label,), kw)
        return _Ctx(self, "expander")

    def rerun(self):
        self.rerun_requested = True
        raise RerunSignal()
