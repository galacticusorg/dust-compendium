"""Reporting a missing Hyperion in a way that says what to do about it.

Hyperion is an optional dependency of this package -- reading and analysing a
tabulation does not need it -- so it may well be absent, and the commonest way
for that to go wrong is having it in one environment and running from another. The
message therefore names the interpreter it looked in, which is the fact that
identifies the mistake.
"""

import sys

__all__ = ["missing_hyperion"]

#: Which commands need it, so the message can say whether the one being run does.
NEEDED_BY = "`build` and `collect` need it; `validate`, `run`, `plot` and `compare` do not"


def missing_hyperion(action: str) -> ImportError:
    """The error to raise when Hyperion is needed and absent."""
    return ImportError(
        f"{action} needs Hyperion, which is not installed in {sys.executable}. "
        f"{NEEDED_BY}. If it is installed elsewhere, you are running from the "
        "wrong environment. Otherwise install it with "
        "`pip install 'dust-compendium[hyperion]'` (Hyperion 1.0 or later)."
    )
