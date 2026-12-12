from dataclasses import dataclass, field
from typing import Any, Callable, Literal


class ProtocolError(ValueError):
    """A frame that does not match the protocol (missing field, wrong type, bad enum value)."""


class UnknownVariant(ProtocolError):
    """An unknown message type or variant tag. Answer with `req_error` or log it; never crash."""

    def __init__(self, where: str, tag: Any) -> None:
        super().__init__(f"{where}: unknown variant {tag!r}")
        self.where = where
        self.tag = tag


def _id(v: Any) -> Any:
    return v


def _int(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ProtocolError(f"expected an integer, got {type(v).__name__}")
    return v


def _float(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProtocolError(f"expected a number, got {type(v).__name__}")
    return float(v)


def _str(v: Any) -> str:
    if not isinstance(v, str):
        raise ProtocolError(f"expected a string, got {type(v).__name__}")
    return v


def _bool(v: Any) -> bool:
    if not isinstance(v, bool):
        raise ProtocolError(f"expected a boolean, got {type(v).__name__}")
    return v


def _bytes(v: Any) -> bytes:
    if not isinstance(v, (bytes, bytearray, memoryview)):
        raise ProtocolError(f"expected binary data, got {type(v).__name__}")
    return bytes(v)


def _map_of(v: Any) -> dict[str, Any]:
    if not isinstance(v, dict):
        raise ProtocolError(f"expected a map, got {type(v).__name__}")
    return v


def _opt(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return lambda v: None if v is None else fn(v)


def _list(fn: Callable[[Any], Any]) -> Callable[[Any], list[Any]]:
    def dec(v: Any) -> list[Any]:
        if not isinstance(v, (list, tuple)):
            raise ProtocolError(f"expected a list, got {type(v).__name__}")
        return [fn(x) for x in v]

    return dec


def _tuple(*fns: Callable[[Any], Any]) -> Callable[[Any], tuple[Any, ...]]:
    def dec(v: Any) -> tuple[Any, ...]:
        if not isinstance(v, (list, tuple)) or len(v) != len(fns):
            raise ProtocolError(f"expected a list of {len(fns)} items")
        return tuple(fn(x) for fn, x in zip(fns, v))

    return dec


def _map(fn: Callable[[Any], Any]) -> Callable[[Any], dict[str, Any]]:
    return lambda v: {_str(k): fn(x) for k, x in _map_of(v).items()}


def _elist(fn: Callable[[Any], Any]) -> Callable[[Any], list[Any]]:
    return lambda v: [fn(x) for x in v]


def _etuple(*fns: Callable[[Any], Any]) -> Callable[[Any], list[Any]]:
    return lambda v: [fn(x) for fn, x in zip(fns, v)]


def _emap(fn: Callable[[Any], Any]) -> Callable[[Any], dict[str, Any]]:
    return lambda v: {k: fn(x) for k, x in v.items()}


def _eopt(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return lambda v: None if v is None else fn(v)


def _enum(name: str, values: tuple[str, ...], fallback: str | None) -> Callable[[Any], str]:
    def dec(v: Any) -> str:
        if v in values:
            return v
        if fallback is not None:
            return fallback
        raise ProtocolError(f"{name}: unexpected value {v!r}")

    return dec


def _field(d: dict[str, Any], key: str, fn: Callable[[Any], Any], where: str) -> Any:
    try:
        v = d[key]
    except KeyError:
        raise ProtocolError(f"{where}: missing field {key!r}") from None
    try:
        return fn(v)
    except ProtocolError as e:
        raise ProtocolError(f"{where}.{key}: {e}") from None


def _field_or(d: dict[str, Any], key: str, fn: Callable[[Any], Any], where: str, default: Any) -> Any:
    return _field(d, key, fn, where) if key in d else default() if callable(default) else default


def _union_dec(where: str, key: str, table: dict[str, Callable[[Any], Any]]) -> Callable[[Any], Any]:
    def dec(v: Any) -> Any:
        d = _map_of(v)
        tag = d.get(key)
        fn = table.get(tag) if isinstance(tag, str) else None
        if fn is None:
            raise UnknownVariant(where, tag)
        return fn(d)

    return dec


def _union_enc(where: str, key: str, table: dict[type, str]) -> Callable[[Any], dict[str, Any]]:
    def enc(v: Any) -> dict[str, Any]:
        tag = table.get(type(v))
        if tag is None:
            raise ProtocolError(f"{where}: {type(v).__name__} is not a variant")
        return {key: tag, **v.to_wire()}

    return enc
