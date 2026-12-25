"""Structured multi-agent communication protocol and message bus for CNS-MAFSI."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List


@dataclass
class AgentMessage:
    sender: str
    receiver: str
    step: int
    scenario_id: int
    msg_type: str
    payload: Dict[str, Any]
    priority: int = 1  # 1=normal, 2=elevated, 3=critical

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MessageBus:
    """In-memory synchronous message bus with structured audit trail."""

    def __init__(self, record_history: bool = True) -> None:
        self.record_history = record_history
        self._inbox: Dict[str, List[AgentMessage]] = {}
        self.history: List[AgentMessage] = []

    def send(self, msg: AgentMessage) -> None:
        self._inbox.setdefault(msg.receiver, []).append(msg)
        if self.record_history:
            self.history.append(msg)

    def receive(self, agent_name: str, msg_type: str | None = None) -> List[AgentMessage]:
        msgs = self._inbox.get(agent_name, [])
        if msg_type is None:
            self._inbox[agent_name] = []
            return msgs
        matched = [m for m in msgs if m.msg_type == msg_type]
        remaining = [m for m in msgs if m.msg_type != msg_type]
        self._inbox[agent_name] = remaining
        return matched

    def clear(self) -> None:
        self._inbox.clear()
        self.history.clear()

    def stats(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for m in self.history:
            key = f"{m.sender}->{m.receiver}:{m.msg_type}"
            counts[key] = counts.get(key, 0) + 1
        return counts
