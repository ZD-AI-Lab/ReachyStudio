"""Resolving configuration from defaults, the database and the environment.

Where a value came from is part of the answer. Moving the database between
machines makes "I configured that and it is not taking effect" a routine
question, and the usual cause is a stale environment variable on the new
machine shadowing the stored value. So resolution records a source for every
setting, and the config API reports it.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from ..core.config import SECRET_KEYS, Config, ConfigError
from .db import SettingsStore

logger = logging.getLogger("reachy_claw.store.settings")

#: Environment overrides, kept explicit rather than derived from key names so
#: an unrelated variable can never quietly change the robot's behaviour.
ENV_OVERRIDES: dict[str, str] = {
    "REACHY_CLAW_HOST": "robot.host",
    "REACHY_CLAW_PORT": "robot.port",
    "REACHY_CLAW_LOG_LEVEL": "logging.level",
    "DOUBAO_TTS_API_KEY": "audio.doubao_api_key",
    "DOUBAO_TTS_APP_ID": "audio.doubao_app_id",
}


@dataclass(frozen=True, slots=True)
class Resolved:
    key: str
    value: Any
    source: str            # "default" | "database" | "environment"
    secret: bool

    def masked(self) -> Any:
        if not self.secret or not self.value:
            return self.value
        return "••••"


@dataclass(slots=True)
class ResolvedConfig:
    config: Config
    sources: dict[str, Resolved]
    unknown: list[str]     # rows in the database this build does not recognise

    def public(self) -> list[dict[str, Any]]:
        """Every setting with its source, secrets masked."""
        return [
            {
                "key": r.key,
                "value": r.masked(),
                "source": r.source,
                "secret": r.secret,
                "is_set": bool(r.value) if r.secret else True,
            }
            for r in sorted(self.sources.values(), key=lambda r: r.key)
        ]


def resolve(store: SettingsStore | None = None) -> ResolvedConfig:
    """Defaults, then the database, then the environment."""
    config = Config()
    sources = {
        key: Resolved(key, value, "default", key in SECRET_KEYS)
        for key, value in config.flatten().items()
    }
    unknown: list[str] = []

    if store is not None:
        for key, setting in store.all().items():
            if key not in sources:
                # Never silently dropped: the user believes this applied.
                unknown.append(key)
                logger.warning(
                    "database contains %r, which this build does not recognise", key
                )
                continue
            try:
                config.apply(key, setting.value)
            except ConfigError as exc:
                logger.warning("ignoring stored setting: %s", exc)
                unknown.append(key)
                continue
            sources[key] = Resolved(
                key, getattr_flat(config, key), "database",
                setting.secret or key in SECRET_KEYS,
            )

    for variable, key in ENV_OVERRIDES.items():
        raw = os.environ.get(variable)
        if not raw or key not in sources:
            continue
        try:
            config.apply(key, raw)
        except ConfigError as exc:
            logger.warning("ignoring %s: %s", variable, exc)
            continue
        sources[key] = Resolved(
            key, getattr_flat(config, key), "environment", key in SECRET_KEYS
        )

    return ResolvedConfig(config=config, sources=sources, unknown=unknown)


def getattr_flat(config: Config, key: str) -> Any:
    section, _, field = key.partition(".")
    return getattr(getattr(config, section), field)
