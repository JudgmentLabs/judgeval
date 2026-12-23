"""
This is a modified version of https://docs.powertools.aws.dev/lambda/python/2.35.1/api/event_handler/openapi/encoders.html
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
from collections import defaultdict, deque
from decimal import Decimal
from enum import Enum
from pathlib import Path, PurePath
from re import Pattern
from types import GeneratorType
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Type,
    Union,
)
from uuid import UUID

try:
    from pydantic import BaseModel
    from pydantic.types import SecretBytes, SecretStr

    _HAS_PYDANTIC = True
except ImportError:
    _HAS_PYDANTIC = False
    BaseModel = None  # type: ignore[assignment,misc]
    SecretBytes = None  # type: ignore[assignment,misc]
    SecretStr = None  # type: ignore[assignment,misc]

from judgeval.logger import judgeval_logger


"""
This module contains the encoders used by jsonable_encoder to convert Python objects to JSON serializable data types.
"""


def _model_dump(
    model: BaseModel, mode: Literal["json", "python"] = "json", **kwargs: Any
) -> Any:
    return model.model_dump(mode=mode, **kwargs)


def json_encoder(
    obj: Any,
    custom_serializer: Optional[Callable[[Any], str]] = None,
) -> Any:
    """
    JSON encodes an arbitrary Python object into JSON serializable data types.

    This is a modified version of fastapi.encoders.jsonable_encoder that supports
    encoding of pydantic.BaseModel objects.

    Parameters
    ----------
    obj : Any
        The object to encode
    custom_serializer : Callable, optional
        A custom serializer to use for encoding the object, when everything else fails.

    Returns
    -------
    Any
        The JSON serializable data types
    """
    # Pydantic models
    if _HAS_PYDANTIC and isinstance(obj, BaseModel):
        return _dump_base_model(
            obj=obj,
        )

    # Dataclasses
    if dataclasses.is_dataclass(obj):
        obj_dict = dataclasses.asdict(obj)  # type: ignore[arg-type]
        return json_encoder(
            obj_dict,
        )

    # Enums
    if isinstance(obj, Enum):
        return json_encoder(obj.value)

    # Paths
    if isinstance(obj, PurePath):
        return str(obj)

    # Scalars
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (str, int, type(None))):
        return obj

    # Dictionaries
    if isinstance(obj, dict):
        return _dump_dict(
            obj=obj,
        )

    # Sequences
    if isinstance(obj, (list, set, frozenset, tuple, deque)):
        return _dump_sequence(
            obj=obj,
        )

    # Other types
    if type(obj) in ENCODERS_BY_TYPE:
        return ENCODERS_BY_TYPE[type(obj)](obj)

    for encoder, classes_tuple in encoders_by_class_tuples.items():
        if isinstance(obj, classes_tuple):
            return encoder(obj)

    # Use custom serializer if present
    if custom_serializer:
        return custom_serializer(obj)

    # Default
    return _dump_other(
        obj=obj,
    )


def _has_non_string_keys(obj: Any) -> bool:
    if _HAS_PYDANTIC and isinstance(obj, BaseModel):
        return _has_non_string_keys(vars(obj)) or _has_non_string_keys(
            obj.model_extra or {}
        )
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return any(
            _has_non_string_keys(getattr(obj, field.name))
            for field in dataclasses.fields(obj)
        )
    if isinstance(obj, dict):
        return any(
            not isinstance(key, str) or _has_non_string_keys(value)
            for key, value in obj.items()
        )
    if isinstance(obj, (list, tuple, set, frozenset, deque)):
        return any(_has_non_string_keys(value) for value in obj)
    return False


def _replace_invalid_utf8(obj: Any) -> Any:
    """Repair failing byte values on copies, retaining model JSON serializers."""
    if isinstance(obj, bytes):
        return obj.decode(errors="replace").encode()
    if _HAS_PYDANTIC and isinstance(obj, BaseModel):
        # Model serializers can ignore include, and JSON key coercion can lose
        # entries before our dictionary encoder sees them. Keep the repr fallback
        # when the failing byte field cannot be repaired without guessing.
        if _has_non_string_keys(obj):
            raise ValueError(
                "Cannot safely repair model with non-string dictionary keys"
            )
        try:
            _model_dump(obj, mode="json")
        except UnicodeDecodeError:
            pass
        else:
            return obj
        if type(obj).__pydantic_decorators__.model_serializers:
            raise ValueError("Cannot safely repair bytes in a custom model serializer")
        updates = {}
        for name in (*type(obj).model_fields, *(obj.model_extra or {})):
            try:
                _model_dump(obj, mode="json", include={name})
            except UnicodeDecodeError:
                updates[name] = _replace_invalid_utf8(getattr(obj, name))
        return obj.model_copy(update=updates)
    if isinstance(obj, dict):
        result = {}
        encoded_keys = set()
        for key, value in obj.items():
            repaired_key = _replace_invalid_utf8(key)
            encoded_key = json_encoder(repaired_key)
            if encoded_key in encoded_keys:
                raise ValueError("Dictionary keys collide after JSON encoding")
            encoded_keys.add(encoded_key)
            result[repaired_key] = _replace_invalid_utf8(value)
        return result
    if isinstance(obj, (list, tuple)):
        return type(obj)(_replace_invalid_utf8(value) for value in obj)
    return obj


def _dump_base_model(
    *,
    obj: Any,
):
    """
    Dump a BaseModel object to a dict, using the same parameters as jsonable_encoder
    """
    try:
        obj_dict = _model_dump(obj, mode="json")
    except UnicodeDecodeError:
        obj_dict = _model_dump(_replace_invalid_utf8(obj), mode="json")
    if "__root__" in obj_dict:
        obj_dict = obj_dict["__root__"]

    return json_encoder(
        obj_dict,
    )


def _dump_dict(
    *,
    obj: Any,
) -> Dict[str, Any]:
    """
    Dump a dict to a dict, using the same parameters as jsonable_encoder
    """
    encoded_dict = {}
    allowed_keys = set(obj.keys())
    for key, value in obj.items():
        if key in allowed_keys:
            encoded_key = json_encoder(
                key,
            )
            if encoded_key in encoded_dict:
                raise ValueError("Dictionary keys collide after JSON encoding")
            encoded_value = json_encoder(
                value,
            )
            encoded_dict[encoded_key] = encoded_value
    return encoded_dict


def _dump_sequence(
    *,
    obj: Any,
) -> List[Any]:
    """
    Dump a sequence to a list, using the same parameters as jsonable_encoder
    """
    encoded_list = []
    for item in obj:
        encoded_list.append(
            json_encoder(
                item,
            ),
        )
    return encoded_list


def _dump_other(
    *,
    obj: Any,
) -> Any:
    """
    Dump an object to a representation without iterating it.

    Avoids calling dict(obj) which can consume iterators/generators or
    invoke user-defined iteration protocols.
    """
    try:
        return repr(obj)
    except Exception:
        return str(obj)


def iso_format(o: Union[datetime.date, datetime.time]) -> str:
    """
    ISO format for date and time
    """
    return o.isoformat()


def decimal_encoder(dec_value: Decimal) -> Optional[Union[int, float]]:
    """
    Encodes a Decimal as int of there's no exponent, otherwise float

    This is useful when we use ConstrainedDecimal to represent Numeric(x,0)
    where an integer (but not int typed) is used. Encoding this as a float
    results in failed round-tripping between encode and parse.

    >>> decimal_encoder(Decimal("1.0"))
    1.0

    >>> decimal_encoder(Decimal("1"))
    1
    """
    if not dec_value.is_finite():
        return None
    if dec_value.as_tuple().exponent >= 0:  # type: ignore[operator]
        return int(dec_value)
    else:
        return float(dec_value)


ENCODERS_BY_TYPE: Dict[Type[Any], Callable[[Any], Any]] = {
    bytes: lambda o: o.decode(errors="replace"),
    datetime.date: iso_format,
    datetime.datetime: iso_format,
    datetime.time: iso_format,
    datetime.timedelta: lambda td: td.total_seconds(),
    Decimal: decimal_encoder,
    Enum: lambda o: o.value,
    frozenset: list,
    deque: list,
    GeneratorType: repr,
    Path: str,
    Pattern: lambda o: o.pattern,
    set: list,
    UUID: str,
}

if _HAS_PYDANTIC:
    ENCODERS_BY_TYPE[SecretBytes] = str
    ENCODERS_BY_TYPE[SecretStr] = str


# Generates a mapping of encoders to a tuple of classes that they can encode
def generate_encoders_by_class_tuples(
    type_encoder_map: Dict[Any, Callable[[Any], Any]],
) -> Dict[Callable[[Any], Any], Tuple[Any, ...]]:
    encoders: Dict[Callable[[Any], Any], Tuple[Any, ...]] = defaultdict(tuple)
    for type_, encoder in type_encoder_map.items():
        encoders[encoder] += (type_,)
    return encoders


# Mapping of encoders to a tuple of classes that they can encode
encoders_by_class_tuples = generate_encoders_by_class_tuples(ENCODERS_BY_TYPE)


def _normalize_strict_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (str, int, type(None))):
        return obj
    if isinstance(obj, dict):
        return {k: _normalize_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_strict_json(item) for item in obj]
    if isinstance(obj, Enum):
        return _normalize_strict_json(obj.value)
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        return obj.isoformat()
    if isinstance(obj, UUID):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _normalize_strict_json(dataclasses.asdict(obj))
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dump_json(obj: Any, *, indent: Optional[int] = None) -> str:
    normalized = _normalize_strict_json(obj)
    if indent is not None:
        return json.dumps(
            normalized, indent=indent, ensure_ascii=False, allow_nan=False
        )
    return json.dumps(
        normalized, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {value}")


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite float value in JSON: {value}")
    return parsed


def load_json_strict(raw: Union[bytes, bytearray, str]) -> Any:
    return json.loads(
        raw,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_float,
    )


def safe_serialize(obj: Any) -> str:
    try:
        return json.dumps(
            json_encoder(obj),
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except Exception as e:
        judgeval_logger.warning(f"Error serializing object: {e}")
        return repr(obj)


def serialize_attribute(
    obj: Any, serializer: Callable[[Any], str] = safe_serialize
) -> Any:
    if isinstance(obj, (str, int, float, bool)):
        return obj
    return serializer(obj)
