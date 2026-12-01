"""Public exception hierarchy and stable process exit codes."""


class WECAMError(Exception):
    """Base class for expected, user-actionable WECAM errors."""

    exit_code = 1


class ConfigurationError(WECAMError):
    """The YAML configuration violates the public contract."""

    exit_code = 2


class PreflightError(WECAMError):
    """Required runtime data or project resources are unavailable."""

    exit_code = 3


class ScientificCoreUnavailableError(WECAMError):
    """The public scientific kernel has not yet been connected."""

    exit_code = 4


class DataContractError(WECAMError):
    """Input data, parameters, units, or dimensions violate the model contract."""

    exit_code = 5


class ValidationGateError(WECAMError):
    """A completed calculation failed a blocking scientific validation."""

    exit_code = 6
