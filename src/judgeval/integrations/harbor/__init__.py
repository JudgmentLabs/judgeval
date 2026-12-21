"""Sends each Harbor trial to Judgment as a trace when it ends.

    harbor run ... --plugin judgment --plugin-kwarg project_name=PROJECT

Harbor finds ``plugin.JudgmentPlugin`` through the ``harbor.plugins`` entry
point. It runs in the Harbor process, never in the sandbox, so the task and the
agent are unchanged. It is not imported here, because importing it changes the
environment. For finished runs, use ``judgeval harbor import``.
"""
