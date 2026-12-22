"""
agent_format — the output format of the target behavior (plan with expected observations, per-step check,
revision on deviation) shared by rollouts, training data, GRPO and evaluation. See docs/agent-format.md.

    agent_format.spec    vocabulary and syntax
    agent_format.prompt  build_system_prompt(): the one system prompt for every condition and model
    agent_format.parser  parse_trace(): trajectory -> structured trace + format validity
"""
