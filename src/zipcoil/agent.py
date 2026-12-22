import inspect
import json
import logging
import math
from copy import deepcopy
from dataclasses import replace
from functools import partial
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    Generator,
    Generic,
    Iterable,
    List,
    Literal,
    Optional,
    TypeVar,
    Union,
    cast,
    overload,
)

from openai import NOT_GIVEN, AsyncOpenAI, NotGiven, OpenAI, Timeout
from openai._types import Body, Headers, Query
from openai.lib.streaming.chat import AsyncChatCompletionStream, ChatCompletionStream
from openai.types import ChatModel, Metadata, ReasoningEffort
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAudioParam,
    ChatCompletionChunk,
    ChatCompletionMessageParam,
    ChatCompletionMessageToolCall,
    ChatCompletionPredictionContentParam,
    ChatCompletionStreamOptionsParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolParam,
    completion_create_params,
)

from zipcoil.core import _validate_tool_arguments
from zipcoil.types import (
    AgentCompletion,
    AgentStream,
    AsyncAgentStream,
    AsyncToolProtocol,
    ToolProtocol,
    ToolResult,
    ToolResultEvent,
    ToolResultObserver,
)

ClientT = TypeVar("ClientT", OpenAI, AsyncOpenAI)
ToolT = TypeVar("ToolT", bound=Union[ToolProtocol, AsyncToolProtocol])


def _is_json_value(value: object) -> bool:
    if value is None or type(value) in (str, int, bool):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_is_json_value(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _is_json_value(item) for key, item in value.items())
    return False


class BaseAgent(Generic[ClientT, ToolT]):
    def __init__(
        self,
        model: Union[str, ChatModel],
        client: ClientT,
        tools: Iterable[ToolT],
    ):
        self.model = model
        self.client = client
        self.tools: list[ToolT] = list(tools)  # Convert to list to ensure it's iterable multiple times
        self.tool_schemas: list[ChatCompletionToolParam] = []
        self.tool_map: dict[str, ToolT] = {}
        self.log = logging.getLogger(__name__)

        for tool_func in self.tools:
            try:
                schema = tool_func.tool_schema  # typed via the protocols
            except AttributeError as exc:
                raise ValueError(f"Tool {tool_func} is not decorated with @tool") from exc

            tool_name = schema["function"]["name"]
            if tool_name in self.tool_map:
                raise ValueError(f"Duplicate tool name: {tool_name}")

            self.tool_map[tool_name] = tool_func
            self.tool_schemas.append(schema)

    # _call_tool components
    def _prep_tool_call(self, tool_call_id: str, name: str, args: dict[str, Any]) -> ToolT | ToolResultEvent:
        self.log.info("Calling tool `%s`", name)
        user_tool = self.tool_map.get(name)
        if user_tool is None:
            return self._tool_error(tool_call_id, name, "Error: unknown tool.")
        if error := _validate_tool_arguments(user_tool, args):
            return self._tool_error(tool_call_id, name, error)
        return user_tool

    def _tool_error(self, tool_call_id: str, name: str, content: str) -> ToolResultEvent:
        self.log.info("Tool `%s` failed", name)
        return ToolResultEvent(tool_call_id, name, "error", content)

    def _finalize_tool_result(self, tool_call_id: str, name: str, result: object) -> ToolResultEvent:
        if isinstance(result, ToolResult):
            if not isinstance(result.content, str) or not result.content:
                return self._tool_error(tool_call_id, name, "Error: invalid tool result.")
            content, data = result.content, result.data
            try:
                valid_data = data is None or (type(data) is dict and _is_json_value(data))
            except RecursionError:
                valid_data = False
            if not valid_data:
                self.log.warning(
                    "Tool `%s` returned invalid metadata for call `%s`; metadata discarded", name, tool_call_id
                )
                data = None
        else:
            content, data = result if isinstance(result, str) else str(result), None

        self.log.info("Tool `%s` completed", name)
        return ToolResultEvent(tool_call_id, name, "success", content, data)

    # run components
    def _run_prep_tool_name_and_args(
        self, tool_call: ChatCompletionMessageToolCall
    ) -> tuple[str, dict[str, Any] | None]:
        name = tool_call.function.name

        try:
            args = json.loads(tool_call.function.arguments)
            return name, args if isinstance(args, dict) and _is_json_value(args) else None
        except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
            return name, None

    def _record_tool_result(
        self,
        result: ToolResultEvent,
        tool_results: list[ToolResultEvent],
        on_tool_result: ToolResultObserver | None,
        no_tool_results: bool,
    ) -> ToolResultEvent:
        if not no_tool_results:
            tool_results.append(replace(result, data=deepcopy(result.data)) if result.data is not None else result)
        if on_tool_result is not None and result.data is not None:
            return replace(result, data=deepcopy(result.data))
        return result


class Agent(BaseAgent[OpenAI, ToolProtocol]):
    """An abstractization of the OpenAI tool-calling loop"""

    def __init__(
        self,
        model: Union[str, ChatModel],
        client: OpenAI,
        tools: Iterable[ToolProtocol],
    ) -> None:
        super().__init__(model, client, tools)

        for tool_func in self.tools:
            if inspect.iscoroutinefunction(tool_func):
                tool_name = tool_func.tool_schema["function"]["name"]
                raise ValueError(
                    f"Tool `{tool_name}` is an async function, but this agent is synchronous. Please use AsyncAgent instead."
                )

    def _call_tool(self, tool_call_id: str, name: str, args: dict[str, Any]) -> ToolResultEvent:
        user_tool = self._prep_tool_call(tool_call_id, name, args)
        if isinstance(user_tool, ToolResultEvent):
            return user_tool

        try:
            result = user_tool(**args)
            return self._finalize_tool_result(tool_call_id, name, result)
        except Exception:
            return self._tool_error(tool_call_id, name, "Error: tool execution failed.")

    def _create_completion(
        self,
        mutable_messages: list[ChatCompletionMessageParam],
        audio: Optional[ChatCompletionAudioParam] | NotGiven,
        frequency_penalty: Optional[float] | NotGiven,
        logit_bias: Optional[Dict[str, int]] | NotGiven,
        logprobs: Optional[bool] | NotGiven,
        max_completion_tokens: Optional[int] | NotGiven,
        max_tokens: Optional[int] | NotGiven,
        metadata: Optional[Metadata] | NotGiven,
        modalities: Optional[List[Literal["text", "audio"]]] | NotGiven,
        prediction: Optional[ChatCompletionPredictionContentParam] | NotGiven,
        presence_penalty: Optional[float] | NotGiven,
        reasoning_effort: Optional[ReasoningEffort] | NotGiven,
        response_format: completion_create_params.ResponseFormat | NotGiven,
        seed: Optional[int] | NotGiven,
        service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] | NotGiven,
        stop: Union[Optional[str], List[str], None] | NotGiven,
        store: Optional[bool] | NotGiven,
        stream_options: Optional[ChatCompletionStreamOptionsParam] | NotGiven,
        temperature: Optional[float] | NotGiven,
        top_logprobs: Optional[int] | NotGiven,
        top_p: Optional[float] | NotGiven,
        user: str | NotGiven,
        extra_headers: Headers | None,
        extra_query: Query | None,
        extra_body: Body | None,
        timeout: float | Timeout | None | NotGiven,
    ) -> ChatCompletion:
        return self.client.chat.completions.create(
            model=self.model,
            messages=mutable_messages,
            tools=self.tool_schemas,
            n=1,  # Only one completion at a time otherwise the logic gets messy
            audio=audio,
            frequency_penalty=frequency_penalty,
            logit_bias=logit_bias,
            logprobs=logprobs,
            max_completion_tokens=max_completion_tokens,
            max_tokens=max_tokens,
            metadata=metadata,
            modalities=modalities,
            prediction=prediction,
            presence_penalty=presence_penalty,
            reasoning_effort=reasoning_effort,
            response_format=response_format,
            seed=seed,
            service_tier=service_tier,
            stop=stop,
            store=store,
            stream_options=stream_options,
            temperature=temperature,
            top_logprobs=top_logprobs,
            top_p=top_p,
            user=user,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
        )

    def _append_tool_results(
        self,
        completion: ChatCompletion,
        mutable_messages: list[ChatCompletionMessageParam],
        tool_results: list[ToolResultEvent],
        on_tool_result: Callable[[ToolResultEvent], None] | None,
        no_tool_results: bool,
    ) -> bool:
        completion_choice = completion.choices[0]
        if completion_choice.finish_reason == "stop":
            return True

        if completion_choice.finish_reason != "tool_calls":
            raise ValueError(f"Unexpected finish reason: {completion_choice.finish_reason}")

        mutable_messages.append(cast(ChatCompletionMessageParam, completion_choice.message))
        assert completion_choice.message.tool_calls is not None  # type guard

        for tool_call in completion_choice.message.tool_calls:
            name, args = self._run_prep_tool_name_and_args(tool_call)
            result = (
                self._call_tool(tool_call.id, name, args)
                if args is not None
                else self._tool_error(tool_call.id, name, "Error: invalid tool arguments.")
            )
            mutable_messages.append(
                ChatCompletionToolMessageParam(role="tool", tool_call_id=tool_call.id, content=result.content)
            )
            result = self._record_tool_result(result, tool_results, on_tool_result, no_tool_results)
            if on_tool_result is not None:
                notification = on_tool_result(result)
                if inspect.isawaitable(notification):
                    if inspect.iscoroutine(notification):
                        notification.close()
                    raise ValueError(
                        "Tool result callback returned an awaitable, but this agent is synchronous. "
                        "Please use AsyncAgent instead."
                    )

        return False

    def _stream_run(
        self,
        mutable_messages: list[ChatCompletionMessageParam],
        audio: Optional[ChatCompletionAudioParam] | NotGiven,
        frequency_penalty: Optional[float] | NotGiven,
        logit_bias: Optional[Dict[str, int]] | NotGiven,
        logprobs: Optional[bool] | NotGiven,
        max_completion_tokens: Optional[int] | NotGiven,
        max_tokens: Optional[int] | NotGiven,
        metadata: Optional[Metadata] | NotGiven,
        modalities: Optional[List[Literal["text", "audio"]]] | NotGiven,
        prediction: Optional[ChatCompletionPredictionContentParam] | NotGiven,
        presence_penalty: Optional[float] | NotGiven,
        reasoning_effort: Optional[ReasoningEffort] | NotGiven,
        response_format: completion_create_params.ResponseFormat | NotGiven,
        seed: Optional[int] | NotGiven,
        service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] | NotGiven,
        stop: Union[Optional[str], List[str], None] | NotGiven,
        store: Optional[bool] | NotGiven,
        stream_options: Optional[ChatCompletionStreamOptionsParam] | NotGiven,
        temperature: Optional[float] | NotGiven,
        top_logprobs: Optional[int] | NotGiven,
        top_p: Optional[float] | NotGiven,
        user: str | NotGiven,
        extra_headers: Headers | None,
        extra_query: Query | None,
        extra_body: Body | None,
        timeout: float | Timeout | None | NotGiven,
        max_iterations: int,
        tool_results: list[ToolResultEvent],
        on_tool_result: Callable[[ToolResultEvent], None] | None,
        no_tool_results: bool,
    ) -> Generator[ChatCompletionChunk, None, None]:
        for _ in range(max_iterations):
            raw_stream = self.client.chat.completions.create(
                model=self.model,
                messages=mutable_messages,
                tools=self.tool_schemas,
                stream=True,
                n=1,  # Only one completion at a time otherwise the logic gets messy
                audio=audio,
                frequency_penalty=frequency_penalty,
                logit_bias=logit_bias,
                logprobs=logprobs,
                max_completion_tokens=max_completion_tokens,
                max_tokens=max_tokens,
                metadata=metadata,
                modalities=modalities,
                prediction=prediction,
                presence_penalty=presence_penalty,
                reasoning_effort=reasoning_effort,
                response_format=response_format,
                seed=seed,
                service_tier=service_tier,
                stop=stop,
                store=store,
                stream_options=stream_options,
                temperature=temperature,
                top_logprobs=top_logprobs,
                top_p=top_p,
                user=user,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                timeout=timeout,
            )
            with ChatCompletionStream(
                raw_stream=raw_stream,
                response_format=response_format,
                input_tools=[],  # Zipcoil owns argument parsing and tool errors.
            ) as completion_stream:
                for event in completion_stream:
                    if event.type == "chunk":
                        yield event.chunk
                completion = completion_stream.get_final_completion()

            if self._append_tool_results(completion, mutable_messages, tool_results, on_tool_result, no_tool_results):
                return

        raise RuntimeError(f"Maximum iterations ({max_iterations}) reached without completion")

    @overload
    def run(
        self,
        messages: Iterable[ChatCompletionMessageParam],
        *,
        audio: Optional[ChatCompletionAudioParam] | NotGiven = NOT_GIVEN,
        frequency_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        logit_bias: Optional[Dict[str, int]] | NotGiven = NOT_GIVEN,
        logprobs: Optional[bool] | NotGiven = NOT_GIVEN,
        max_completion_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        max_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        metadata: Optional[Metadata] | NotGiven = NOT_GIVEN,
        modalities: Optional[List[Literal["text", "audio"]]] | NotGiven = NOT_GIVEN,
        prediction: Optional[ChatCompletionPredictionContentParam] | NotGiven = NOT_GIVEN,
        presence_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        reasoning_effort: Optional[ReasoningEffort] | NotGiven = NOT_GIVEN,
        response_format: completion_create_params.ResponseFormat | NotGiven = NOT_GIVEN,
        seed: Optional[int] | NotGiven = NOT_GIVEN,
        service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] | NotGiven = NOT_GIVEN,
        stop: Union[Optional[str], List[str], None] | NotGiven = NOT_GIVEN,
        store: Optional[bool] | NotGiven = NOT_GIVEN,
        stream: Literal[True],
        stream_options: Optional[ChatCompletionStreamOptionsParam] | NotGiven = NOT_GIVEN,
        temperature: Optional[float] | NotGiven = NOT_GIVEN,
        top_logprobs: Optional[int] | NotGiven = NOT_GIVEN,
        top_p: Optional[float] | NotGiven = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | Timeout | None | NotGiven = NOT_GIVEN,
        max_iterations: int = 10,
        on_tool_result: Callable[[ToolResultEvent], None] | None = None,
        no_tool_results: bool = False,
    ) -> AgentStream: ...

    @overload
    def run(
        self,
        messages: Iterable[ChatCompletionMessageParam],
        *,
        audio: Optional[ChatCompletionAudioParam] | NotGiven = NOT_GIVEN,
        frequency_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        logit_bias: Optional[Dict[str, int]] | NotGiven = NOT_GIVEN,
        logprobs: Optional[bool] | NotGiven = NOT_GIVEN,
        max_completion_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        max_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        metadata: Optional[Metadata] | NotGiven = NOT_GIVEN,
        modalities: Optional[List[Literal["text", "audio"]]] | NotGiven = NOT_GIVEN,
        prediction: Optional[ChatCompletionPredictionContentParam] | NotGiven = NOT_GIVEN,
        presence_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        reasoning_effort: Optional[ReasoningEffort] | NotGiven = NOT_GIVEN,
        response_format: completion_create_params.ResponseFormat | NotGiven = NOT_GIVEN,
        seed: Optional[int] | NotGiven = NOT_GIVEN,
        service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] | NotGiven = NOT_GIVEN,
        stop: Union[Optional[str], List[str], None] | NotGiven = NOT_GIVEN,
        store: Optional[bool] | NotGiven = NOT_GIVEN,
        stream: Literal[False] = False,
        stream_options: Optional[ChatCompletionStreamOptionsParam] | NotGiven = NOT_GIVEN,
        temperature: Optional[float] | NotGiven = NOT_GIVEN,
        top_logprobs: Optional[int] | NotGiven = NOT_GIVEN,
        top_p: Optional[float] | NotGiven = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | Timeout | None | NotGiven = NOT_GIVEN,
        max_iterations: int = 10,
        on_tool_result: Callable[[ToolResultEvent], None] | None = None,
        no_tool_results: bool = False,
    ) -> AgentCompletion: ...

    def run(
        self,
        messages: Iterable[ChatCompletionMessageParam],
        audio: Optional[ChatCompletionAudioParam] | NotGiven = NOT_GIVEN,
        frequency_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        logit_bias: Optional[Dict[str, int]] | NotGiven = NOT_GIVEN,
        logprobs: Optional[bool] | NotGiven = NOT_GIVEN,
        max_completion_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        max_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        metadata: Optional[Metadata] | NotGiven = NOT_GIVEN,
        modalities: Optional[List[Literal["text", "audio"]]] | NotGiven = NOT_GIVEN,
        # n: Optional[int] | NotGiven = NOT_GIVEN,
        # parallel_tool_calls: bool | NotGiven = NOT_GIVEN,
        prediction: Optional[ChatCompletionPredictionContentParam] | NotGiven = NOT_GIVEN,
        presence_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        reasoning_effort: Optional[ReasoningEffort] | NotGiven = NOT_GIVEN,
        response_format: completion_create_params.ResponseFormat | NotGiven = NOT_GIVEN,
        seed: Optional[int] | NotGiven = NOT_GIVEN,
        service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] | NotGiven = NOT_GIVEN,
        stop: Union[Optional[str], List[str], None] | NotGiven = NOT_GIVEN,
        store: Optional[bool] | NotGiven = NOT_GIVEN,
        stream: bool = False,
        stream_options: Optional[ChatCompletionStreamOptionsParam] | NotGiven = NOT_GIVEN,
        temperature: Optional[float] | NotGiven = NOT_GIVEN,
        # tool_choice: ChatCompletionToolChoiceOptionParam | NotGiven = NOT_GIVEN,
        # tools: Iterable[ChatCompletionToolParam] | NotGiven = NOT_GIVEN,
        top_logprobs: Optional[int] | NotGiven = NOT_GIVEN,
        top_p: Optional[float] | NotGiven = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | Timeout | None | NotGiven = NOT_GIVEN,
        max_iterations: int = 10,
        *,
        on_tool_result: Callable[[ToolResultEvent], None] | None = None,
        no_tool_results: bool = False,
    ) -> AgentCompletion | AgentStream:
        callback = on_tool_result
        while isinstance(callback, partial):
            callback = callback.func
        if inspect.iscoroutinefunction(callback) or inspect.iscoroutinefunction(getattr(callback, "__call__", None)):
            raise ValueError(
                "Tool result callback is async, but this agent is synchronous. Please use AsyncAgent instead."
            )
        mutable_messages = list(messages)
        tool_results: list[ToolResultEvent] = []
        if stream:
            return AgentStream(
                self._stream_run(
                    mutable_messages=mutable_messages,
                    audio=audio,
                    frequency_penalty=frequency_penalty,
                    logit_bias=logit_bias,
                    logprobs=logprobs,
                    max_completion_tokens=max_completion_tokens,
                    max_tokens=max_tokens,
                    metadata=metadata,
                    modalities=modalities,
                    prediction=prediction,
                    presence_penalty=presence_penalty,
                    reasoning_effort=reasoning_effort,
                    response_format=response_format,
                    seed=seed,
                    service_tier=service_tier,
                    stop=stop,
                    store=store,
                    stream_options=stream_options,
                    temperature=temperature,
                    top_logprobs=top_logprobs,
                    top_p=top_p,
                    user=user,
                    extra_headers=extra_headers,
                    extra_query=extra_query,
                    extra_body=extra_body,
                    timeout=timeout,
                    max_iterations=max_iterations,
                    tool_results=tool_results,
                    on_tool_result=on_tool_result,
                    no_tool_results=no_tool_results,
                ),
                tool_results,
            )

        for _ in range(max_iterations):
            completion = self._create_completion(
                mutable_messages=mutable_messages,
                audio=audio,
                frequency_penalty=frequency_penalty,
                logit_bias=logit_bias,
                logprobs=logprobs,
                max_completion_tokens=max_completion_tokens,
                max_tokens=max_tokens,
                metadata=metadata,
                modalities=modalities,
                prediction=prediction,
                presence_penalty=presence_penalty,
                reasoning_effort=reasoning_effort,
                response_format=response_format,
                seed=seed,
                service_tier=service_tier,
                stop=stop,
                store=store,
                stream_options=stream_options,
                temperature=temperature,
                top_logprobs=top_logprobs,
                top_p=top_p,
                user=user,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                timeout=timeout,
            )

            if self._append_tool_results(completion, mutable_messages, tool_results, on_tool_result, no_tool_results):
                return AgentCompletion.from_completion(completion, tool_results)

        raise RuntimeError(f"Maximum iterations ({max_iterations}) reached without completion")


class AsyncAgent(BaseAgent[AsyncOpenAI, Union[ToolProtocol, AsyncToolProtocol]]):
    """An async abstractization of the OpenAI tool-calling loop.

    Allows using both sync and async tools.
    """

    def __init__(
        self,
        model: Union[str, ChatModel],
        client: AsyncOpenAI,
        tools: Iterable[Union[ToolProtocol, AsyncToolProtocol]],
    ) -> None:
        super().__init__(model, client, tools)

    async def _call_tool(self, tool_call_id: str, name: str, args: dict[str, Any]) -> ToolResultEvent:
        user_tool = self._prep_tool_call(tool_call_id, name, args)
        if isinstance(user_tool, ToolResultEvent):
            return user_tool

        try:
            if inspect.iscoroutinefunction(user_tool):
                result = await user_tool(**args)
            else:
                result = user_tool(**args)
            return self._finalize_tool_result(tool_call_id, name, result)
        except Exception:
            return self._tool_error(tool_call_id, name, "Error: tool execution failed.")

    async def _create_completion(
        self,
        mutable_messages: list[ChatCompletionMessageParam],
        audio: Optional[ChatCompletionAudioParam] | NotGiven,
        frequency_penalty: Optional[float] | NotGiven,
        logit_bias: Optional[Dict[str, int]] | NotGiven,
        logprobs: Optional[bool] | NotGiven,
        max_completion_tokens: Optional[int] | NotGiven,
        max_tokens: Optional[int] | NotGiven,
        metadata: Optional[Metadata] | NotGiven,
        modalities: Optional[List[Literal["text", "audio"]]] | NotGiven,
        prediction: Optional[ChatCompletionPredictionContentParam] | NotGiven,
        presence_penalty: Optional[float] | NotGiven,
        reasoning_effort: Optional[ReasoningEffort] | NotGiven,
        response_format: completion_create_params.ResponseFormat | NotGiven,
        seed: Optional[int] | NotGiven,
        service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] | NotGiven,
        stop: Union[Optional[str], List[str], None] | NotGiven,
        store: Optional[bool] | NotGiven,
        stream_options: Optional[ChatCompletionStreamOptionsParam] | NotGiven,
        temperature: Optional[float] | NotGiven,
        top_logprobs: Optional[int] | NotGiven,
        top_p: Optional[float] | NotGiven,
        user: str | NotGiven,
        extra_headers: Headers | None,
        extra_query: Query | None,
        extra_body: Body | None,
        timeout: float | Timeout | None | NotGiven,
    ) -> ChatCompletion:
        return await self.client.chat.completions.create(
            model=self.model,
            messages=mutable_messages,
            tools=self.tool_schemas,
            n=1,  # Only one completion at a time otherwise the logic gets messy
            audio=audio,
            frequency_penalty=frequency_penalty,
            logit_bias=logit_bias,
            logprobs=logprobs,
            max_completion_tokens=max_completion_tokens,
            max_tokens=max_tokens,
            metadata=metadata,
            modalities=modalities,
            prediction=prediction,
            presence_penalty=presence_penalty,
            reasoning_effort=reasoning_effort,
            response_format=response_format,
            seed=seed,
            service_tier=service_tier,
            stop=stop,
            store=store,
            stream_options=stream_options,
            temperature=temperature,
            top_logprobs=top_logprobs,
            top_p=top_p,
            user=user,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
        )

    async def _append_tool_results(
        self,
        completion: ChatCompletion,
        mutable_messages: list[ChatCompletionMessageParam],
        tool_results: list[ToolResultEvent],
        on_tool_result: ToolResultObserver | None,
        no_tool_results: bool,
    ) -> bool:
        completion_choice = completion.choices[0]
        if completion_choice.finish_reason == "stop":
            return True

        if completion_choice.finish_reason != "tool_calls":
            raise ValueError(f"Unexpected finish reason: {completion_choice.finish_reason}")

        mutable_messages.append(cast(ChatCompletionMessageParam, completion_choice.message))
        assert completion_choice.message.tool_calls is not None  # type guard

        for tool_call in completion_choice.message.tool_calls:
            name, args = self._run_prep_tool_name_and_args(tool_call)
            result = (
                await self._call_tool(tool_call.id, name, args)
                if args is not None
                else self._tool_error(tool_call.id, name, "Error: invalid tool arguments.")
            )
            mutable_messages.append(
                ChatCompletionToolMessageParam(role="tool", tool_call_id=tool_call.id, content=result.content)
            )
            result = self._record_tool_result(result, tool_results, on_tool_result, no_tool_results)
            if on_tool_result is not None:
                notification = on_tool_result(result)
                if inspect.isawaitable(notification):
                    await notification

        return False

    async def _stream_run(
        self,
        mutable_messages: list[ChatCompletionMessageParam],
        audio: Optional[ChatCompletionAudioParam] | NotGiven,
        frequency_penalty: Optional[float] | NotGiven,
        logit_bias: Optional[Dict[str, int]] | NotGiven,
        logprobs: Optional[bool] | NotGiven,
        max_completion_tokens: Optional[int] | NotGiven,
        max_tokens: Optional[int] | NotGiven,
        metadata: Optional[Metadata] | NotGiven,
        modalities: Optional[List[Literal["text", "audio"]]] | NotGiven,
        prediction: Optional[ChatCompletionPredictionContentParam] | NotGiven,
        presence_penalty: Optional[float] | NotGiven,
        reasoning_effort: Optional[ReasoningEffort] | NotGiven,
        response_format: completion_create_params.ResponseFormat | NotGiven,
        seed: Optional[int] | NotGiven,
        service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] | NotGiven,
        stop: Union[Optional[str], List[str], None] | NotGiven,
        store: Optional[bool] | NotGiven,
        stream_options: Optional[ChatCompletionStreamOptionsParam] | NotGiven,
        temperature: Optional[float] | NotGiven,
        top_logprobs: Optional[int] | NotGiven,
        top_p: Optional[float] | NotGiven,
        user: str | NotGiven,
        extra_headers: Headers | None,
        extra_query: Query | None,
        extra_body: Body | None,
        timeout: float | Timeout | None | NotGiven,
        max_iterations: int,
        tool_results: list[ToolResultEvent],
        on_tool_result: ToolResultObserver | None,
        no_tool_results: bool,
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        # The SDK's async .stream() helper rejects non-strict tools; use its wrapper directly.
        for _ in range(max_iterations):
            raw_stream = await self.client.chat.completions.create(
                model=self.model,
                messages=mutable_messages,
                tools=self.tool_schemas,
                stream=True,
                n=1,  # Only one completion at a time otherwise the logic gets messy
                audio=audio,
                frequency_penalty=frequency_penalty,
                logit_bias=logit_bias,
                logprobs=logprobs,
                max_completion_tokens=max_completion_tokens,
                max_tokens=max_tokens,
                metadata=metadata,
                modalities=modalities,
                prediction=prediction,
                presence_penalty=presence_penalty,
                reasoning_effort=reasoning_effort,
                response_format=response_format,
                seed=seed,
                service_tier=service_tier,
                stop=stop,
                store=store,
                stream_options=stream_options,
                temperature=temperature,
                top_logprobs=top_logprobs,
                top_p=top_p,
                user=user,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                timeout=timeout,
            )
            async with AsyncChatCompletionStream(
                raw_stream=raw_stream,
                response_format=response_format,
                input_tools=[],  # Zipcoil owns argument parsing and tool errors.
            ) as completion_stream:
                async for event in completion_stream:
                    if event.type == "chunk":
                        yield event.chunk
                completion = await completion_stream.get_final_completion()

            if await self._append_tool_results(
                completion, mutable_messages, tool_results, on_tool_result, no_tool_results
            ):
                return

        raise RuntimeError(f"Maximum iterations ({max_iterations}) reached without completion")

    @overload
    async def run(
        self,
        messages: Iterable[ChatCompletionMessageParam],
        *,
        audio: Optional[ChatCompletionAudioParam] | NotGiven = NOT_GIVEN,
        frequency_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        logit_bias: Optional[Dict[str, int]] | NotGiven = NOT_GIVEN,
        logprobs: Optional[bool] | NotGiven = NOT_GIVEN,
        max_completion_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        max_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        metadata: Optional[Metadata] | NotGiven = NOT_GIVEN,
        modalities: Optional[List[Literal["text", "audio"]]] | NotGiven = NOT_GIVEN,
        prediction: Optional[ChatCompletionPredictionContentParam] | NotGiven = NOT_GIVEN,
        presence_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        reasoning_effort: Optional[ReasoningEffort] | NotGiven = NOT_GIVEN,
        response_format: completion_create_params.ResponseFormat | NotGiven = NOT_GIVEN,
        seed: Optional[int] | NotGiven = NOT_GIVEN,
        service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] | NotGiven = NOT_GIVEN,
        stop: Union[Optional[str], List[str], None] | NotGiven = NOT_GIVEN,
        store: Optional[bool] | NotGiven = NOT_GIVEN,
        stream: Literal[True],
        stream_options: Optional[ChatCompletionStreamOptionsParam] | NotGiven = NOT_GIVEN,
        temperature: Optional[float] | NotGiven = NOT_GIVEN,
        top_logprobs: Optional[int] | NotGiven = NOT_GIVEN,
        top_p: Optional[float] | NotGiven = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | Timeout | None | NotGiven = NOT_GIVEN,
        max_iterations: int = 10,
        on_tool_result: ToolResultObserver | None = None,
        no_tool_results: bool = False,
    ) -> AsyncAgentStream: ...

    @overload
    async def run(
        self,
        messages: Iterable[ChatCompletionMessageParam],
        *,
        audio: Optional[ChatCompletionAudioParam] | NotGiven = NOT_GIVEN,
        frequency_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        logit_bias: Optional[Dict[str, int]] | NotGiven = NOT_GIVEN,
        logprobs: Optional[bool] | NotGiven = NOT_GIVEN,
        max_completion_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        max_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        metadata: Optional[Metadata] | NotGiven = NOT_GIVEN,
        modalities: Optional[List[Literal["text", "audio"]]] | NotGiven = NOT_GIVEN,
        prediction: Optional[ChatCompletionPredictionContentParam] | NotGiven = NOT_GIVEN,
        presence_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        reasoning_effort: Optional[ReasoningEffort] | NotGiven = NOT_GIVEN,
        response_format: completion_create_params.ResponseFormat | NotGiven = NOT_GIVEN,
        seed: Optional[int] | NotGiven = NOT_GIVEN,
        service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] | NotGiven = NOT_GIVEN,
        stop: Union[Optional[str], List[str], None] | NotGiven = NOT_GIVEN,
        store: Optional[bool] | NotGiven = NOT_GIVEN,
        stream: Literal[False] = False,
        stream_options: Optional[ChatCompletionStreamOptionsParam] | NotGiven = NOT_GIVEN,
        temperature: Optional[float] | NotGiven = NOT_GIVEN,
        top_logprobs: Optional[int] | NotGiven = NOT_GIVEN,
        top_p: Optional[float] | NotGiven = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | Timeout | None | NotGiven = NOT_GIVEN,
        max_iterations: int = 10,
        on_tool_result: ToolResultObserver | None = None,
        no_tool_results: bool = False,
    ) -> AgentCompletion: ...

    async def run(
        self,
        messages: Iterable[ChatCompletionMessageParam],
        audio: Optional[ChatCompletionAudioParam] | NotGiven = NOT_GIVEN,
        frequency_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        logit_bias: Optional[Dict[str, int]] | NotGiven = NOT_GIVEN,
        logprobs: Optional[bool] | NotGiven = NOT_GIVEN,
        max_completion_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        max_tokens: Optional[int] | NotGiven = NOT_GIVEN,
        metadata: Optional[Metadata] | NotGiven = NOT_GIVEN,
        modalities: Optional[List[Literal["text", "audio"]]] | NotGiven = NOT_GIVEN,
        # n: Optional[int] | NotGiven = NOT_GIVEN,
        # parallel_tool_calls: bool | NotGiven = NOT_GIVEN,
        prediction: Optional[ChatCompletionPredictionContentParam] | NotGiven = NOT_GIVEN,
        presence_penalty: Optional[float] | NotGiven = NOT_GIVEN,
        reasoning_effort: Optional[ReasoningEffort] | NotGiven = NOT_GIVEN,
        response_format: completion_create_params.ResponseFormat | NotGiven = NOT_GIVEN,
        seed: Optional[int] | NotGiven = NOT_GIVEN,
        service_tier: Optional[Literal["auto", "default", "flex", "scale", "priority"]] | NotGiven = NOT_GIVEN,
        stop: Union[Optional[str], List[str], None] | NotGiven = NOT_GIVEN,
        store: Optional[bool] | NotGiven = NOT_GIVEN,
        stream: bool = False,
        stream_options: Optional[ChatCompletionStreamOptionsParam] | NotGiven = NOT_GIVEN,
        temperature: Optional[float] | NotGiven = NOT_GIVEN,
        # tool_choice: ChatCompletionToolChoiceOptionParam | NotGiven = NOT_GIVEN,
        # tools: Iterable[ChatCompletionToolParam] | NotGiven = NOT_GIVEN,
        top_logprobs: Optional[int] | NotGiven = NOT_GIVEN,
        top_p: Optional[float] | NotGiven = NOT_GIVEN,
        user: str | NotGiven = NOT_GIVEN,
        extra_headers: Headers | None = None,
        extra_query: Query | None = None,
        extra_body: Body | None = None,
        timeout: float | Timeout | None | NotGiven = NOT_GIVEN,
        max_iterations: int = 10,
        *,
        on_tool_result: ToolResultObserver | None = None,
        no_tool_results: bool = False,
    ) -> AgentCompletion | AsyncAgentStream:
        mutable_messages = list(messages)
        tool_results: list[ToolResultEvent] = []
        if stream:
            return AsyncAgentStream(
                self._stream_run(
                    mutable_messages=mutable_messages,
                    audio=audio,
                    frequency_penalty=frequency_penalty,
                    logit_bias=logit_bias,
                    logprobs=logprobs,
                    max_completion_tokens=max_completion_tokens,
                    max_tokens=max_tokens,
                    metadata=metadata,
                    modalities=modalities,
                    prediction=prediction,
                    presence_penalty=presence_penalty,
                    reasoning_effort=reasoning_effort,
                    response_format=response_format,
                    seed=seed,
                    service_tier=service_tier,
                    stop=stop,
                    store=store,
                    stream_options=stream_options,
                    temperature=temperature,
                    top_logprobs=top_logprobs,
                    top_p=top_p,
                    user=user,
                    extra_headers=extra_headers,
                    extra_query=extra_query,
                    extra_body=extra_body,
                    timeout=timeout,
                    max_iterations=max_iterations,
                    tool_results=tool_results,
                    on_tool_result=on_tool_result,
                    no_tool_results=no_tool_results,
                ),
                tool_results,
            )

        for _ in range(max_iterations):
            completion = await self._create_completion(
                mutable_messages=mutable_messages,
                audio=audio,
                frequency_penalty=frequency_penalty,
                logit_bias=logit_bias,
                logprobs=logprobs,
                max_completion_tokens=max_completion_tokens,
                max_tokens=max_tokens,
                metadata=metadata,
                modalities=modalities,
                prediction=prediction,
                presence_penalty=presence_penalty,
                reasoning_effort=reasoning_effort,
                response_format=response_format,
                seed=seed,
                service_tier=service_tier,
                stop=stop,
                store=store,
                stream_options=stream_options,
                temperature=temperature,
                top_logprobs=top_logprobs,
                top_p=top_p,
                user=user,
                extra_headers=extra_headers,
                extra_query=extra_query,
                extra_body=extra_body,
                timeout=timeout,
            )
            if await self._append_tool_results(
                completion, mutable_messages, tool_results, on_tool_result, no_tool_results
            ):
                return AgentCompletion.from_completion(completion, tool_results)

        raise RuntimeError(f"Maximum iterations ({max_iterations}) reached without completion")
