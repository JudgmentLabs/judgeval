"""Sends each Harbor trial to Judgment as a trace when it ends.

    harbor run ... --plugin judgment --plugin-kwarg project_name=PROJECT

Harbor finds ``plugin.JudgmentPlugin`` through the ``harbor.plugins`` entry
point. It runs in the Harbor process, never in the sandbox, so the task and the
agent are unchanged. For finished runs, use ``judgeval harbor import``.

Nothing here may import ``judgeval``, which loads the nearest .env into the
process. Harbor's agents read that environment, so it could change the run.
"""
