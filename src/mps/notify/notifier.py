"""알림 인터페이스. 지금은 로그 알림만 있다 (텔레그램은 키 발급 후 같은 인터페이스로 추가)."""

from __future__ import annotations

import abc
import logging


class Notifier(abc.ABC):
    """비동기 알림 인터페이스. level: "info" | "warning" | "critical"."""

    @abc.abstractmethod
    async def send(self, level: str, message: str) -> None: ...


class LogNotifier(Notifier):
    """로거로 알림을 남긴다. 보낸 메시지는 sent 에도 쌓는다 (테스트·요약용)."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger("mps.notify")
        self.sent: list[tuple[str, str]] = []

    async def send(self, level: str, message: str) -> None:
        self.sent.append((level, message))
        lv = {"info": logging.INFO, "warning": logging.WARNING, "critical": logging.CRITICAL}.get(level, logging.INFO)
        self.logger.log(lv, message)
