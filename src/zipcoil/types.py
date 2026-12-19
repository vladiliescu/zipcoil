from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Protocol, TypeAlias, Union, overload, runtime_checkable

from openai.types.chat import ChatCompletionToolParam

JSONValue: TypeAlias = Union[str, int, float, bool, None, list["JSONValue"], dict[str, "JSONValue"]]


@dataclass(frozen=True)
class ToolResult:
    content: str
    data: dict[str, JSONValue] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ToolResultEvent:
    tool_call_id: str
    tool_name: str
    status: Literal["success", "error"]
    content: str
    data: dict[str, JSONValue] | None = field(default=None, repr=False)


ToolResultObserver: TypeAlias = Callable[[ToolResultEvent], Awaitable[None]]


@runtime_checkable
class ToolProtocol(Protocol):
    tool_schema: ChatCompletionToolParam

    def __call__(self, **kwargs: Any) -> Any: ...


@runtime_checkable
class AsyncToolProtocol(Protocol):
    tool_schema: ChatCompletionToolParam

    async def __call__(self, **kwargs: Any) -> Any: ...


class ToolDecoratorProtocol(Protocol):
    @overload
    def __call__(self, func: Callable[..., Awaitable[Any]]) -> AsyncToolProtocol: ...

    @overload
    def __call__(self, func: Callable[..., Any]) -> ToolProtocol: ...
