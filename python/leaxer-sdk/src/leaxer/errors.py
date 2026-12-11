"""Exceptions a node may raise; the worker maps them to protocol error kinds."""


class UserError(Exception):
    """Bad input the user can fix (maps to `invalid_input`)."""


class Cancelled(Exception):
    """Raised by `ctx.check_cancelled()`; never catch it in node code."""


class Dependency(Exception):
    """A missing optional dependency (maps to `dependency`)."""
