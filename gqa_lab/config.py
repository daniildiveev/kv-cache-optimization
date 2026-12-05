"""Benchmark configuration and GQA monitoring settings for vps-metrics."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import (BaseModel, ConfigDict, Field, HttpUrl, PositiveFloat, PositiveInt,
                      SecretStr, field_validator, model_validator)
from pydantic_settings import BaseSettings, SettingsConfigDict


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(pattern=r"^[a-zA-Z0-9_-]+/[a-zA-Z0-9._-]+$")
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    contexts: tuple[PositiveInt, ...] = Field(min_length=1)
    examples: int = Field(default=40, ge=1, le=40)
    seed: int = 42
    device: str = Field(pattern=r"^(cpu|cuda:(0|[1-9][0-9]*))$")
    gpu_memory_limit_gib: float | None = Field(default=None, ge=2**-30, allow_inf_nan=False, strict=True)
    dtype: Literal["float16", "float32"]
    attention_backend: Literal["sdpa", "eager"] = "sdpa"
    prescale_query: bool = False
    policy: Literal["keep_all"] = "keep_all"
    batch_size: Literal[1] = 1
    max_new_tokens: int = Field(default=24, ge=2)
    warmup: PositiveInt = 1
    cpu_threads: PositiveInt = 2

    @model_validator(mode="after")
    def check_settings(self) -> Self:
        if self.device == "cpu" and self.gpu_memory_limit_gib is not None:
            raise ValueError("gpu_memory_limit_gib requires a CUDA device")
        if self.prescale_query and self.attention_backend != "eager":
            raise ValueError("Query prescaling requires eager attention")
        return self

    @field_validator("contexts")
    @classmethod
    def unique_lengths(cls, lengths):
        if len(set(lengths)) != len(lengths):
            raise ValueError("Duplicate context lengths")
        return lengths

    @classmethod
    def load(cls, path: Path | str, *, device=None, gpu_memory_limit_gib=None) -> Self:
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if device is not None:
            values["device"] = device
        if gpu_memory_limit_gib is not None:
            values["gpu_memory_limit_gib"] = gpu_memory_limit_gib
        return cls.model_validate(values)


MONITOR_ENV_PREFIX = "GQA_KV_MONITOR_"


class MonitorSettings(BaseSettings):
    """Set both endpoint and token to enable remote series alerts."""

    model_config = SettingsConfigDict(
        env_prefix=MONITOR_ENV_PREFIX, frozen=True, hide_input_in_errors=True,
        allow_inf_nan=False,
    )
    endpoint: HttpUrl | None = None
    token: SecretStr | None = Field(default=None, min_length=1)
    disk_path: Path | None = None
    disk_threshold_gib: PositiveFloat | None = None
    disk_margin_gib: PositiveFloat = 1

    @field_validator("disk_path")
    @classmethod
    def resolve_disk_path(cls, path: Path | None) -> Path | None:
        return path.resolve() if path is not None else None

    @model_validator(mode="after")
    def validate_connection(self) -> Self:
        url = self.endpoint
        if (url is None) != (self.token is None):
            raise ValueError("Set both monitoring endpoint and bearer token")
        if url and (url.scheme != "https" or url.username or url.password or url.query or url.fragment):
            raise ValueError("Use an HTTPS endpoint without credentials, query or fragment")
        if (self.disk_path is None) != (self.disk_threshold_gib is None):
            raise ValueError("Set both monitored disk path and threshold")
        return self
