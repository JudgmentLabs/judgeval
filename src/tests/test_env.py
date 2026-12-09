import os
import subprocess
import sys


def test_judgeval_reads_the_env_file_of_the_folder_it_runs_in(tmp_path):
    (tmp_path / ".env").write_text("JUDGMENT_ORG_ID=org-from-here\n")
    (tmp_path / "agent").mkdir()
    # A script, like the judgeval command: with `python -c`, python-dotenv
    # treats the session as interactive and searches from the folder anyway.
    script = tmp_path / "agent" / "show.py"
    script.write_text("import judgeval.env as e\nprint(e.JUDGMENT_ORG_ID)\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("JUDGMENT_")}

    printed = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path / "agent",
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert printed.strip() == "org-from-here"
