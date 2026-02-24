import os

_ENV_PROMPT = "PROMPT"
_DEFAULT = "Explain GPUs simply."
_DEFAULT_PROMPTS = [
    _DEFAULT,
    "Explain neural networks in detail.",
    "Write a long essay about AI systems.",
]


def get_prompt():
    """Prompt from environment; no hardcoded value in logic."""
    return os.environ.get(_ENV_PROMPT, "").strip() or _DEFAULT


def get_prompts_list():
    """List of prompts for stress test: single prompt if PROMPT set, else default list."""
    if os.environ.get(_ENV_PROMPT, "").strip():
        return [get_prompt()]
    return list(_DEFAULT_PROMPTS)


def set_prompt_for_run(prompt: str):
    """Use this prompt for the current process (e.g. from app/CLI)."""
    if prompt and prompt.strip():
        os.environ[_ENV_PROMPT] = prompt.strip()
