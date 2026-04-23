"""`Enum` inheriting from `str`.

Copyright (c) 2024 Stroma Vision Inc.
"""

from __future__ import annotations

import re
from enum import Enum, auto
from typing import Final, Self, TypeVar, cast, final, override

__all__: list[str] = [
    "KebabCaseStrEnum",
    "NameMangler",
    "StrEnum",
    "UppercaseStrEnum",
    "auto",
]


class NameMangler:
    """A class for converting names between different cases."""

    __slots__: tuple[()] = ()
    _regex: Final[re.Pattern[str]] = re.compile(r"([A-Z]?[a-z]+)|([A-Z]+(?![a-z]))")

    @classmethod
    def words(cls, name: str) -> list[str]:
        """Split a string into words."""
        if "_" in name:
            parts = name.split("_")
            result: list[str] = []
            for part in parts:
                if any(c.isdigit() for c in part):
                    result.append(part)
                else:
                    result.extend(m.group(0) for m in cls._regex.finditer(part))
            return result

        if any(c.isdigit() for c in name):
            return [name]

        return [m.group(0) for m in cls._regex.finditer(name)]

    @staticmethod
    def kebab(name: str) -> str:
        """Convert a name to kebab-case."""
        return "-".join([w.lower() for w in NameMangler.words(name)])


S = TypeVar("S", bound="StrEnum")


@final
class InvalidStrValueError(ValueError):
    """Raised when a non-string value is passed to StrEnum."""

    def __init__(self, value: object) -> None:
        err_msg = f"{value} is not a string"
        super().__init__(err_msg)


@final
class InvalidEncodingValueError(ValueError):
    """Raised when a non-string value is passed to StrEnum as the encoding."""

    def __init__(self, value: object) -> None:
        err_msg = f"encoding must be a string, not {value}"
        super().__init__(err_msg)


@final
class InvalidErrorsValueError(ValueError):
    """Raised when a non-string value is passed to StrEnum as the errors argument."""

    def __init__(self, value: object) -> None:
        err_msg = f"errors must be a string, not {value}"
        super().__init__(err_msg)


@final
class InvalidEnumValueError(ValueError):
    """Raised when a non-string value is passed to StrEnum as the value."""

    def __init__(self, value: object, cls: type[StrEnum]) -> None:
        err_msg = f"{value} is not a valid {cls.__name__}, please select one of {list(cls._value2member_map_.keys())}"
        super().__init__(err_msg)


@final
class EnumInstanceMissingValueError(ValueError):  # pragma: no cover
    """Raised when a StrEnum instance is missing a 'value' attribute."""

    def __init__(self, cls: type[StrEnum]) -> None:
        err_msg = f"{cls.__name__} instance must have a 'value' attribute."
        super().__init__(err_msg)


class StrEnum(str, Enum):  # noqa: UP042
    """StrEnum is a Python `Enum` inheriting from `str`.

    The default `auto()` behavior uses the member name as its value.

    Example:
    >>> class Example(StrEnum):
    ...     value_a = "value_a"
    ...     value_b = "value_b"
    ...     value_c = "value_c"
    >>> assert Example.value_a == "value_a"
    >>> assert Example.value_b == "value_b"
    >>> assert Example.value_c == "value_c"

    ### Customizing how Enum acts when compared to other objects:

    For this Subclasses must implement a `_cmp_values` method which takes the Enum
    member's value and the other value and manipulates them into the actual
    values that can be compared.

    #### A case-insensitive StrEnum might look like this:
    >>> class HTTPHeader(KebabCaseStrEnum):
    ...     ContentType = auto()
    ...     Host = auto()
    ...     Accept = auto()
    ...     XForwardedFor = auto()
    ...
    ...     def _cmp_values(self, other):
    ...         return self.value.lower(), str(other).lower()
    >>> assert "Content-Type" == HTTPHeader.ContentType
    >>> assert "content-type" == HTTPHeader.ContentType
    >>> assert "coNtEnt-tyPe" == HTTPHeader.ContentType

    Raises
    ------
        TypeError: When too many arguments are passed to `str()`.
        InvalidStrValueError: When the first argument is not a string.
        InvalidEncodingValueError: When the second argument is not a string.
        InvalidErrorsValueError: When the third argument is not a string.
    """

    __slots__: tuple[()] = ()

    def __new__(cls, *values: str) -> Self:
        """Check if str and Create a new instance of the StrEnum."""
        if len(values) > 3:  # noqa: PLR2004
            err_msg = f"too many arguments for str(): {values}"
            raise TypeError(err_msg)
        if len(values) == 1 and not isinstance(values[0], str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise InvalidStrValueError(values[0])
        if len(values) >= 2 and not isinstance(values[1], str):  # pyright: ignore[reportUnnecessaryIsInstance]  # noqa: PLR2004
            raise InvalidEncodingValueError(values[1])
        if len(values) == 3 and not isinstance(values[2], str):  # pyright: ignore[reportUnnecessaryIsInstance]  # noqa: PLR2004
            raise InvalidErrorsValueError(values[2])
        value = str(*values)
        member = str.__new__(cls, value)
        member._value_ = value
        return member

    @override
    @staticmethod
    def _generate_next_value_(name: str, start: int, count: int, last_values: list[str]) -> str:
        """Return the lower - cased version of the member name."""
        del start, count, last_values
        return name

    @classmethod
    @override
    def _missing_(cls, value: object) -> Self:
        for member in cls.__members__.values():
            if member.name == str(value).upper():  # pragma: no cover
                return member
        raise InvalidEnumValueError(value, cls)

    def _cmp_values(self, other: object) -> tuple[str, str]:
        """Do not return self as one of the values to be compared.

        This would result in infinite recursion. Instead, perform operations on `self.value` and return that.
        """
        try:
            return cast("str", self.value).lower(), cast("str", other).lower()
        except (AttributeError, TypeError):
            return cast("str", self.value), cast("str", other)

    @classmethod
    def match(cls, pattern: str | StrEnum) -> list[Self]:
        """Get a list of all members whose names match the given pattern.

        Args:
            pattern (str | StrEnum): The pattern to match against member names.

        Returns
        -------
            list[_S]: A list of all members whose names match the pattern.
        """
        if isinstance(pattern, StrEnum):
            pattern = pattern.value
        return [m for m in cls.__members__.values() if re.search(pattern, m.name)]

    @override
    def __lt__(self, other: object) -> bool:
        value, other = self._cmp_values(other)
        return value < other

    @override
    def __le__(self, other: object) -> bool:
        value, other = self._cmp_values(other)
        return value <= other

    @override
    def __eq__(self, other: object) -> bool:
        if other is Ellipsis:
            return False
        value, other = self._cmp_values(other)
        return value == other

    @override
    def __ne__(self, other: object) -> bool:
        value, other = self._cmp_values(other)
        return value != other

    @override
    def __gt__(self, other: object) -> bool:
        value, other = self._cmp_values(other)
        return value > other

    @override
    def __ge__(self, other: object) -> bool:
        value, other = self._cmp_values(other)
        return value >= other

    @override
    def __hash__(self) -> int:
        """Return the hash of the enum member.

        This implementation relies on the fact that enum members are unique and immutable.
        """
        if not hasattr(self, "value"):  # pragma: no cover
            raise EnumInstanceMissingValueError(type(self))
        return hash(self.value)

    @override
    def __repr__(self) -> str:
        """Return the value of the member as a string."""
        return str.__repr__(self.value)

    @override
    def __str__(self) -> str:
        """Return the value of the member as a string."""
        return str.__str__(self.value)


class KebabCaseStrEnum(StrEnum):
    """A `StrEnum` where `auto()` will convert the name to `kebab-case` to produce each member's value.

    Example:
    >>> class Example(KebabCaseStrEnum):
    ...     __slots__ = ()
    ...     UPPER_CASE = auto()
    ...     lower_case = auto()
    ...     MixedCase = auto()
    >>> assert Example.UPPER_CASE == "upper-case"
    >>> assert Example.lower_case == "lower-case"
    >>> assert Example.MixedCase == "mixed-case"
    """

    __slots__: tuple[()] = ()

    @override
    @staticmethod
    def _generate_next_value_(name: str, start: int, count: int, last_values: list[str]) -> str:
        del start, count, last_values
        return NameMangler.kebab(name)

    @override
    def _cmp_values(self, other: object) -> tuple[str, str]:
        return self.value, NameMangler.kebab(str(other))


class UppercaseStrEnum(StrEnum):
    """A `StrEnum` where `auto()` will convert the name to `UPPERCASE` to produce each member's value.

    Example:
    >>> class Example(UppercaseStrEnum):
    ...     __slots__ = ()
    ...     UPPER_CASE = auto()
    ...     lower_case = auto()
    ...     MixedCase = auto()
    >>> assert Example.UPPER_CASE == "UPPER_CASE"
    >>> assert Example.lower_case == "LOWER_CASE"
    >>> assert Example.MixedCase == "MIXEDCASE"
    """

    __slots__: tuple[()] = ()

    @override
    @staticmethod
    def _generate_next_value_(name: str, start: int, count: int, last_values: list[str]) -> str:
        return name.upper()

    @override
    def _cmp_values(self, other: object) -> tuple[str, str]:
        return self.value.upper(), str(other).upper()
