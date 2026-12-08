"""Agent wiring: LoopAgent([painter, critic]) sharing state.

State flow per iteration
    painter  reads  subject, plan, palette, layers, critic_feedback   (via its instruction provider)
             writes layers, plan, palette, painter_notes (output_key), current_painting_path, history
    critic   reads  current_painting_path (image), painter_notes, plan, layers, previous critique
             writes critique, critic_feedback; may set escalate=True to stop the loop
"""
from google.adk.agents import LlmAgent, LoopAgent

from . import callbacks, config, prompts, store, tools
from .models import make_model

painter = LlmAgent(
    name="painter",
    model=make_model(),
    description="Plans and paints the subject on the canvas using drawing tools, then improves it "
                "using the critic's feedback.",
    instruction=prompts.painter_instruction,
    tools=tools.PAINTER_TOOLS,
    output_key=store.PAINTER_NOTES,
    include_contents="none",  # everything it needs comes from state + the injected canvas image
    before_agent_callback=callbacks.painter_begin_turn,
    before_model_callback=callbacks.painter_show_canvas,
    before_tool_callback=callbacks.painter_guard_tool,
    after_tool_callback=callbacks.painter_track_tool,
    after_agent_callback=callbacks.painter_save,
)

critic = LlmAgent(
    name="critic",
    model=make_model(),
    description="Reviews the saved painting and either approves it or lists concrete improvements.",
    instruction=prompts.critic_instruction,
    tools=tools.CRITIC_TOOLS,
    output_key=store.CRITIC_TEXT,  # only used as a fallback if submit_critique is never called
    include_contents="none",
    before_agent_callback=callbacks.critic_begin_turn,
    before_model_callback=callbacks.critic_show_painting,
    after_agent_callback=callbacks.critic_finish_turn,
)

root_agent = LoopAgent(
    name="painting_loop",
    description="Iteratively paints a subject: painter draws, critic reviews, repeat until approved "
                f"or {config.MAX_ITERATIONS} iterations.",
    sub_agents=[painter, critic],
    max_iterations=config.MAX_ITERATIONS,
    before_agent_callback=callbacks.init_run_state,
    after_agent_callback=callbacks.finalize_run,
)
