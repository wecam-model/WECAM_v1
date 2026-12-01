"""Execution controller public API."""

def execute(config, *, resume=False):
    """Load the controller lazily so scientific backends can share helpers safely."""

    from .orchestrator import execute as _execute

    return _execute(config, resume=resume)


__all__ = ["execute"]
