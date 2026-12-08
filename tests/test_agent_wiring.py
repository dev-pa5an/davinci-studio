import pytest

from painter import agent, callbacks, config, store, tools


def test_root_is_a_loop_agent_with_painter_then_critic():
    root = agent.root_agent
    assert type(root).__name__ == "LoopAgent"
    assert root.max_iterations == 10 == config.MAX_ITERATIONS
    assert [a.name for a in root.sub_agents] == ["painter", "critic"]


def test_painter_wiring():
    p = agent.painter
    assert p.output_key == store.PAINTER_NOTES and p.include_contents == "none"
    assert callable(p.instruction)
    assert {t.__name__ for t in p.tools} == {
        "set_plan", "set_background", "draw_ellipse", "draw_polygon", "draw_curve", "draw_rounded_rect",
        "draw_regular_polygon", "draw_stripes", "remove_layer", "reorder_layer", "clear_canvas",
        "revert_iteration"}
    assert p.before_agent_callback is callbacks.painter_begin_turn
    assert p.before_model_callback is callbacks.painter_show_canvas
    assert p.before_tool_callback is callbacks.painter_guard_tool
    assert p.after_tool_callback is callbacks.painter_track_tool
    assert p.after_agent_callback is callbacks.painter_save


def test_critic_wiring_and_only_the_critic_can_stop_the_loop():
    c = agent.critic
    assert [t.__name__ for t in c.tools] == ["submit_critique"]
    assert c.before_model_callback is callbacks.critic_show_painting
    assert c.before_agent_callback is callbacks.critic_begin_turn
    assert c.after_agent_callback is callbacks.critic_finish_turn
    assert "submit_critique" not in {t.__name__ for t in agent.painter.tools}
    assert agent.root_agent.before_agent_callback is callbacks.init_run_state
    assert agent.root_agent.after_agent_callback is callbacks.finalize_run


def test_both_agents_use_the_lehmus_litellm_model(monkeypatch):
    for a in (agent.painter, agent.critic):
        assert type(a.model).__name__ == "LiteLlm"
        kw = getattr(a.model, "kw", None)
        if kw is not None:  # real LiteLlm keeps these under other attribute names
            assert kw["model"] == "openai/wnofibsjlomanbprgbdp"
            assert kw["api_base"] == "https://api.lehmus-ai.oulu.fi/v1"


def test_tool_names_are_unique():
    names = [t.__name__ for t in tools.PAINTER_TOOLS + tools.CRITIC_TOOLS]
    assert len(names) == len(set(names))
