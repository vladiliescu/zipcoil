from collections.abc import AsyncGenerator, AsyncIterator, Generator, Iterator
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Protocol, TypeAlias, Union, overload, runtime_checkable

from openai._compat import get_model_fields
from openai._models import add_request_id
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionToolParam
from pydantic import PrivateAttr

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


ToolResultObserver: TypeAlias = Callable[[ToolResultEvent], None | Awaitable[None]]


class AgentCompletion(ChatCompletion):
    _tool_results: list[ToolResultEvent] = PrivateAttr(default_factory=list)

    @property
    def tool_results(self) -> list[ToolResultEvent]:
        return self._tool_results

    @classmethod
    def from_completion(cls, completion: ChatCompletion, tool_results: list[ToolResultEvent]) -> "AgentCompletion":
        fields_set = (
            completion.model_fields_set if hasattr(completion, "model_fields_set") else completion.__fields_set__
        )
        fields = get_model_fields(ChatCompletion)
        values = {name: value for name, value in completion if name in fields_set or name not in fields}
        values.pop("_request_id", None)
        values.pop("__exclude_fields__", None)
        result = cls.construct(_fields_set=fields_set.copy(), **values)
        if hasattr(result, "model_post_init") and getattr(result, "__pydantic_private__", None) is None:
            result.model_post_init(None)
        result._tool_results = tool_results
        if hasattr(completion, "_request_id"):
            add_request_id(result, completion._request_id)
        return result


class AgentStream(Iterator[ChatCompletionChunk]):
    def __init__(self, stream: Generator[ChatCompletionChunk, None, None], tool_results: list[ToolResultEvent]) -> None:
        self._stream = stream
        self.tool_results = tool_results

    def __iter__(self) -> "AgentStream":
        return self

    def __next__(self) -> ChatCompletionChunk:
        return next(self._stream)

    def close(self) -> None:
        self._stream.close()


class AsyncAgentStream(AsyncIterator[ChatCompletionChunk]):
    def __init__(self, stream: AsyncGenerator[ChatCompletionChunk, None], tool_results: list[ToolResultEvent]) -> None:
        self._stream = stream
        self.tool_results = tool_results

    def __aiter__(self) -> "AsyncAgentStream":
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        return await anext(self._stream)

    async def aclose(self) -> None:
        await self._stream.aclose()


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
