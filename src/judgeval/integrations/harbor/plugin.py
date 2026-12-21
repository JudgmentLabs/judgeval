from __future__ import annotations

import asyncio
import logging
import os
import shlex
from pathlib import Path
from typing import Any, Optional

from judgeval.env import DOTENV_ADDED
from judgeval.integrations.harbor._trials import run_labels, trial_traces
from judgeval.integrations.harbor._upload import Uploader, UploadError

# A child of Harbor's logger, so warnings appear in the job's log.
logger = logging.getLogger("harbor.judgment")

# Importing judgeval loaded the nearest .env. Harbor's agents read this
# environment, so leaving those in could change the run being traced. A custom
# agent that imported judgeval before this loses what that import added too.
for _name, _value in DOTENV_ADDED.items():
    if os.environ.get(_name) == _value:
        del os.environ[_name]


class JudgmentPlugin:
    """The Harbor job plugin. Each argument is a ``--plugin-kwarg``.

    Args:
        project_name: The Judgment project to send to, created if it is new.
        benchmark: Defaults to the name of the trial's dataset.
        experiment: Defaults to the job's name.
        customer: The customer the benchmark is run for.
        user: Who ran it.
    """

    def __init__(
        self,
        project_name: str,
        benchmark: Optional[str] = None,
        experiment: Optional[str] = None,
        customer: Optional[str] = None,
        user: Optional[str] = None,
    ):
        self.project_name = str(project_name)
        # Harbor parses each value as JSON, so a customer named 0 arrives as a number.
        self.benchmark, self.experiment, self.customer, self.user = (
            None if label in (None, "") else str(label)
            for label in (benchmark, experiment, customer, user)
        )
        self.sent, self.outage = 0, False
        self.unsent: list[Path] = []

    async def on_job_start(self, job: Any) -> None:
        try:
            self.uploader = Uploader(self.project_name)
            # An empty upload finds a wrong key before any trial has cost money.
            await asyncio.to_thread(self.uploader.send, [])
        except UploadError as error:
            if not error.outage:
                raise SystemExit(
                    f"Cannot send to Judgment, so no trial was started: {error}"
                ) from None
            self.outage = True
            logger.warning("Judgment cannot be reached yet: %s", error)
        self.retry = job.config.retry
        self.experiment = self.experiment or job.config.job_name
        self.labels = run_labels(
            self.benchmark, self.experiment, self.customer, self.user
        )
        job.on_trial_ended(self.on_trial_ended)

    async def on_trial_ended(self, event: Any) -> None:
        folder = event.config.trials_dir / event.config.trial_name
        # A retried trial uses the same folder again.
        if folder not in self.unsent:
            self.unsent.append(folder)
        errors = event.result.recorded_exceptions()
        may_retry = (
            self.retry.max_retries
            and errors
            and all(self.retry.is_retryable(e.exception_type) for e in errors)
        )
        # Harbor may delete this attempt and run the trial again, so a trial it
        # could retry is sent when the job ends, with only its last attempt.
        if not may_retry:
            await self.upload(folder)

    async def upload(self, folder: Path) -> None:
        # Harbor waits for this while holding the trial's slot, so one timeout
        # is enough to stop trying until the job ends.
        if self.outage:
            return
        # Harbor does not catch a callback's errors, so one raised here would
        # break the benchmark run.
        try:
            for spans in await asyncio.to_thread(trial_traces, folder, self.labels):
                await asyncio.to_thread(self.uploader.send, spans)
        except Exception as error:
            if isinstance(error, UploadError) and error.outage:
                self.outage = True
            logger.warning("Could not send %s to Judgment: %s", folder.name, error)
        else:
            self.sent += 1
            self.unsent.remove(folder)

    async def on_job_end(self, job_result: Any) -> None:
        self.outage = False
        for folder in list(self.unsent):
            await self.upload(folder)
        # Harbor has closed its log by now, so these go straight to the terminal.
        print(f"Judgment: sent {self.sent} trials")
        if self.unsent:
            print(
                f"Judgment: {len(self.unsent)} trials were not sent: "
                f"{', '.join(folder.name for folder in self.unsent)}. "
                f"To send the whole job again:\n{self.import_command()}"
            )

    def import_command(self) -> str:
        """Sends this job's trials with the labels they would have had."""
        options = {
            "--project": self.project_name,
            "--benchmark": self.benchmark,
            "--experiment": self.experiment,
            "--customer": self.customer,
            "--user": self.user,
        }
        return shlex.join(
            ["judgeval", "harbor", "import", str(self.unsent[0].parent)]
            + [f"{name}={value}" for name, value in options.items() if value]
        )
