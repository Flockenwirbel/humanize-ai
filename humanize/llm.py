"""The workbench's model client (DeepSeek and the other roles in .env), for steps that call the GENERATOR role."""

import os


def workbench_llm():
    """workbench.llm with .env loaded; GENERATOR_* and *_MODEL values already set in the shell win over .env."""
    keep = {k: v for k, v in os.environ.items() if k.startswith("GENERATOR_") or k.endswith("_MODEL")}
    from workbench import llm

    llm.load_env()
    os.environ.update(keep)
    return llm
