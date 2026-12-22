"""Exceptions raised on purpose by this project.

Catching ``MDDError`` handles every expected failure while letting real bugs
surface with a full traceback.
"""


class MDDError(Exception):
    """Base class for all expected project errors."""


class ConfigError(MDDError):
    """A configuration file is missing, unreadable or invalid."""
