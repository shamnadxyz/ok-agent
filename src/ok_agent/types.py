from dataclasses import dataclass
from enum import IntEnum
from typing import Literal, NotRequired, TypedDict

import ok_agent.llama_cpp.types as lt


class ToolStatus(IntEnum):
    SUCCESS = 0
    FAIL = 1
    INTERRUPTED = 2


class SystemMessage(TypedDict):
    type: Literal['system_message']
    message: lt.SystemMessage


class SubAgentInstructionMetadata(TypedDict):
    name: str
    sender: Literal['agent']


class UserInstructionMetadata(TypedDict):
    name: NotRequired[str]
    sender: Literal['human']


class UserMessage(TypedDict):
    type: Literal['user_message']
    message: lt.UserMessage
    metadata: SubAgentInstructionMetadata | UserInstructionMetadata


class ToolResultMetadata(TypedDict):
    duration: float
    status: ToolStatus


class ToolResult(TypedDict):
    type: Literal['tool_result']
    message: lt.ToolMessage
    metadata: ToolResultMetadata


class AgentResponseMetadata(TypedDict):
    finish_reason: lt.FinishReason
    model: str
    created: int
    finished: int
    usage: NotRequired[lt.CompletionUsage]
    timings: NotRequired[lt.CompletionTimings]


class AgentMessage(TypedDict):
    type: Literal['agent_message']
    message: lt.AssistantMessage
    metadata: AgentResponseMetadata


@dataclass(slots=False, frozen=True)
class ModelResponse:
    id: str
    message: lt.AssistantMessage
    finish_reason: lt.FinishReason
    model: str
    created: int
    finished: int
    timings: lt.CompletionTimings | None = None
    usage: lt.CompletionUsage | None = None
