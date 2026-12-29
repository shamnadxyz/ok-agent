from collections.abc import Callable
from dataclasses import dataclass, field

from ok_agent.utils import Style
from ok_agent.validator import ObjectSchema


@dataclass(slots=True)
class ArgumentState:
    """Argument display state.

    Attributes:
        is_complete: If completed printing argument.
        offset: Length of previously displayed argument slice.
        initialized: Whether the argument prefix has been displayed.
        ends_with_newline: Whether the displayed argument ends with a newline.

    """

    is_complete: bool = False
    initialized: bool = False
    offset: int = 0
    ends_with_newline: bool = False


@dataclass(slots=True)
class PartialJsonState:
    """Scanner position and open delimiters for JSON stream."""

    offset: int = 0
    closing_delimiters: list[str] = field(default_factory=list)
    in_string: bool = False
    escape_next: bool = False
    invalid: bool = False


@dataclass(slots=True)
class ToolDisplayState:
    """Tool display state.

    Attributes:
        argument_states: Display state for each argument name.
        initialized: Whether the tool call prefix has been displayed.
        current_argument: Currently formatting argument name.
        json_state: Scanner state for the accumulated arguments.

    """

    argument_states: dict[str, ArgumentState]
    current_argument: str | None = None
    initialized: bool = False
    json_state: PartialJsonState = field(default_factory=PartialJsonState)


type ToolDisplayStates = dict[int, ToolDisplayState]


@dataclass(frozen=True)
class ArgumentFormat:
    """Specification for the display format of a tool call argument.

    Attributes:
        style: Style to use for formatting.
        prefix: Initial text to print.
        ensure_newline: Whether to print a newline after the end of the argument.

    """

    style: Style | None = None
    prefix: str | None = None
    ensure_newline: bool = True


@dataclass(frozen=True, slots=True)
class FormatSpec:
    """Specification for the display format of the tool call.

    Attributes:
        prefix: Initial text to print.
        arguments: Dictionary of argument format specifications.

    """

    prefix: str
    arguments: dict[str, ArgumentFormat]


@dataclass(frozen=True, slots=True)
class Tool:
    """Tool specification.

    Attributes:
        name: Tool name.
        description: Tool description.
        parameters: JSON schema for the parameters.
        function: Function to execute.
        format_spec: Specification for the display format of the tool call.

    """

    name: str
    parameters: ObjectSchema
    function: Callable
    format_spec: FormatSpec
    description: str | None = None
