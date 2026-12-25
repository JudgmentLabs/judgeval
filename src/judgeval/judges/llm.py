"""Model calls for class judges, made by Judgment while the judge runs."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Union

import httpx

# Where Judgment listens for this judge's calls, set only while it runs there.
_LLM_URL_VARIABLE = "JUDGMENT_LLM_URL"


def llm_many(calls: Sequence[Mapping[str, Any]]) -> List[Union[Any, RuntimeError]]:
    """Asks models several questions at once.

    Args:
        calls: One mapping per call, with the arguments of `llm()`.

    Returns:
        One answer per call, in order. A call that failed has a `RuntimeError`
        in its place, so the others can still be used.

    Raises:
        RuntimeError: none of the calls could be made, for example because one
            names an unknown model, or the judge is not running on Judgment.
    """
    if not calls:
        return []
    url = os.environ.get(_LLM_URL_VARIABLE)
    if not url:
        raise RuntimeError(
            "llm() works only while Judgment runs the judge, for organizations "
            "that have it enabled"
        )
    # Judgment limits how long each call takes, so this does not. trust_env is
    # off because the address is local and a proxy could not reach it.
    with httpx.Client(timeout=None, trust_env=False) as client:
        response = client.post(url, json={"calls": [dict(call) for call in calls]})
    body = response.json()
    if response.is_error:
        raise RuntimeError(body["error"])
    return [
        RuntimeError(answer["error"]) if "error" in answer else answer["value"]
        for answer in body["answers"]
    ]


def llm(
    prompt: str,
    model: str,
    effort: Literal["low", "medium", "high"] = "medium",
    schema: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Asks a model one question from inside a class judge.

    Judgment makes the call and retries temporary failures. A judge can make 20
    calls in all. This blocks until the answer arrives; to ask several questions
    at once, use `llm_many()`.

    Args:
        prompt: The whole prompt.
        model: A model that agent judges offer, by the same name.
        effort: How much the model reasons before it answers.
        schema: JSON Schema the answer must match.

    Returns:
        The model's text, or the parsed JSON when `schema` is given.

    Raises:
        RuntimeError: the call failed.
    """
    call: Dict[str, Any] = {
        "prompt": prompt,
        "model": model,
        "effort": effort,
        "schema": schema,
    }
    [answer] = llm_many([call])
    if isinstance(answer, RuntimeError):
        raise answer
    return answer
