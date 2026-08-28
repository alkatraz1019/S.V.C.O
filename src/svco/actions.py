"""Mapping gesto → azione con cooldown.

Supporta callable arbitrari e comandi shell.

Example:
    >>> from svco.actions import GestureActionMapper
    >>> mapper = GestureActionMapper(cooldown=1.0)
    >>> mapper.register("fist", lambda: None)
    >>> mapper.trigger("fist")
    True
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class GestureActionMapper:
    """Mappa gesture a azioni con anti-rimbalzo.

    Attributes:
        mapping: Dict ``gesto → callable``.
        cooldown: Secondi minimi tra trigger dello stesso gesto.
        _last_trigger: Timestamp ultimo trigger per gesto (interno).
        _last_gesture: Ultimo gesto triggerato (interno).

    Example:
        >>> from svco.actions import GestureActionMapper
        >>> m = GestureActionMapper(cooldown=0.5)
        >>> m.register("open", lambda: print("mano aperta"))
        >>> "open" in m.mapping
        True
    """

    mapping: dict[str, Callable[[], None]] = field(default_factory=dict)
    cooldown: float = 1.0
    _last_trigger: dict[str, float] = field(default_factory=dict, init=False)
    _last_gesture: str | None = field(default=None, init=False)

    def register(self, gesture: str, action: Callable[[], None]) -> None:
        """Registra azione per gesto.

        Args:
            gesture: Nome gesto (es. ``"fist"``, ``"peace"``).
            action: Callable senza argomenti.

        Example:
            >>> from svco.actions import GestureActionMapper
            >>> m = GestureActionMapper()
            >>> m.register("peace", lambda: print("✌️"))
            >>> callable(m.mapping["peace"])
            True
        """
        self.mapping[gesture] = action

    def register_command(self, gesture: str, command: list[str]) -> None:
        """Registra comando shell per gesto.

        Args:
            gesture: Nome gesto.
            command: Lista comando per ``subprocess.Popen`` (es. ``["notepad.exe"]``).

        Example:
            >>> from svco.actions import GestureActionMapper
            >>> m = GestureActionMapper()
            >>> m.register_command("ok", ["echo", "hello"])  # doctest: +SKIP
        """

        def _run() -> None:
            subprocess.Popen(command)

        self.mapping[gesture] = _run

    def trigger(self, gesture: str) -> bool:
        """Tenta di eseguire azione per gesto rispettando cooldown.

        Args:
            gesture: Nome gesto rilevato.

        Returns:
            True se azione eseguita, False se in cooldown o gesto sconosciuto.

        Example:
            >>> from svco.actions import GestureActionMapper
            >>> m = GestureActionMapper(cooldown=10.0)
            >>> m.register("fist", lambda: None)
            >>> m.trigger("fist")
            True
            >>> m.trigger("fist")
            False
        """
        now = time.monotonic()
        last = self._last_trigger.get(gesture, 0)
        if now - last < self.cooldown:
            return False
        if gesture == self._last_gesture and now - last < self.cooldown:
            return False
        action = self.mapping.get(gesture)
        if action is None:
            return False
        action()
        self._last_trigger[gesture] = now
        self._last_gesture = gesture
        return True

    @staticmethod
    def default_mapping() -> dict[str, str]:
        """Descrizione mapping di default.

        Returns:
            Dict ``gesto → descrizione umana``.

        Example:
            >>> from svco.actions import GestureActionMapper
            >>> "fist" in GestureActionMapper.default_mapping()
            True
        """
        return {
            "open": "mano aperta -> nessuna azione",
            "fist": "pugno -> pausa/play",
            "peace": "peace -> volume up",
            "point": "indice -> volume down",
            "ok": "ok -> screenshot",
        }
