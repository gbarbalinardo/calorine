"""
Helpers for asserting on the warnings that calorine raises.

Third-party libraries emit warnings of their own, and those land in the record of a
``pytest.warns`` block together with the warnings under test.
Counting or indexing the raw record therefore couples a test to whatever the
dependencies happen to warn about, and such a test breaks on an unrelated upgrade.
Select the category of interest first and compare the resulting messages.
"""

import warnings
from collections.abc import Iterable


def get_warning_messages(
    record: Iterable[warnings.WarningMessage],
    category: type = UserWarning,
) -> list[str]:
    """Returns the messages of the recorded warnings of a given category, in the
    order in which they were raised.

    Parameters
    ----------
    record
        Warnings collected by a ``pytest.warns`` block or the ``recwarn`` fixture.
    category
        Warning category to select; subclasses are included.
        Defaults to :class:`UserWarning`, which is what :func:`warnings.warn`
        raises when no category is given, and hence what calorine raises.

    Returns
    -------
        Messages of the matching warnings.

    Example
    -------
    >>> with pytest.warns(UserWarning) as record:
    ...     read_structures(directory)
    >>> assert get_warning_messages(record) == ['File train.xyz not found.']
    """
    return [str(w.message) for w in record if issubclass(w.category, category)]
