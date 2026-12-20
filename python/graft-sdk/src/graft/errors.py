"""Exceptions a node may raise; the worker maps them to protocol error kinds."""


class GraftError(Exception):
    """Any error a node reports to the user. `Cancelled` is not one, so catching this never swallows a cancel."""


class UserError(GraftError):
    """Bad input the user can fix (maps to `invalid_input`)."""


class Cancelled(Exception):
    """Raised by `ctx.check_cancelled()`; never catch it in node code."""


class Dependency(GraftError):
    """A missing optional dependency (maps to `dependency`)."""


class ModelLoadError(GraftError):
    """A model file could not be read or does not fit the loader (maps to `model_load`)."""


class Unsupported(GraftError):
    """A valid request this implementation cannot serve (maps to `unsupported`)."""
