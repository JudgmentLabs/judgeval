"""Sends each Harbor trial to Judgment as a trace when it ends.

    harbor run ... --plugin judgment --plugin-kwarg project_name=PROJECT

Harbor finds ``JudgmentPlugin`` through the ``harbor.plugins`` entry point. It
runs in the Harbor process, never in the sandbox, so the task and the agent are
unchanged. For runs that already finished, use ``judgeval harbor import``.
"""

from judgeval.integrations.harbor._plugin import JudgmentPlugin

__all__ = ["JudgmentPlugin"]
