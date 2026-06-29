#!/usr/bin/env python3
from __future__ import annotations

from typing import Any
import os
import sys
from pathlib import Path
from typing import Sequence

try:
    from dotenv import dotenv_values
except ImportError:
    dotenv_values = None


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_REPO_ROOT))


from config.settings import settings


_RUNTIME_ENV_FILES = (
    settings.repo_root / ".env",
    settings.annotation_dir / ".env",
    settings.regcom_dir / ".env",
)
_VLM_ENV_ALIASES = {
    "endpoint": ("GPT_54_ENDPOINT", "AZURE_OPENAI_ENDPOINT", "OPENAI_ENDPOINT"),
    "api_key": ("GPT_54_KEY", "AZURE_OPENAI_API_KEY", "OPENAI_API_KEY"),
    "deployment": ("GPT_54_DEPLOYMENT", "AZURE_OPENAI_DEPLOYMENT", "OPENAI_DEPLOYMENT"),
}
_DEFAULT_DEPLOYMENT = "gpt-4.1"


def _load_runtime_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if dotenv_values is not None:
        for env_path in _RUNTIME_ENV_FILES:
            if not env_path.exists():
                continue
            for key, value in dotenv_values(env_path).items():
                if value is not None:
                    env[str(key)] = str(value)

    for key, value in os.environ.items():
        if value:
            env[key] = value
    return env


def _resolve_alias(env: dict[str, str], aliases: Sequence[str]) -> tuple[str, str]:
    for key in aliases:
        value = env.get(key, "")
        if value:
            return value, key
    return "", ""


def _infer_provider(endpoint: str, sources: Sequence[str]) -> str:
    populated_sources = [source for source in sources if source]
    if any(source.startswith(("AZURE_OPENAI_", "GPT_54_")) for source in populated_sources):
        return "azure_openai"
    if endpoint:
        return "openai_compatible"
    if any(source.startswith("OPENAI_") for source in populated_sources):
        return "openai"
    return "unknown"


def resolve_vlm_runtime_config(propagate: bool = False) -> dict[str, str | bool]:
    env = _load_runtime_env()
    endpoint, endpoint_source = _resolve_alias(env, _VLM_ENV_ALIASES["endpoint"])
    api_key, api_key_source = _resolve_alias(env, _VLM_ENV_ALIASES["api_key"])
    deployment, deployment_source = _resolve_alias(env, _VLM_ENV_ALIASES["deployment"])

    if not deployment:
        deployment = _DEFAULT_DEPLOYMENT
        deployment_source = f"default:{_DEFAULT_DEPLOYMENT}"

    provider = _infer_provider(
        endpoint,
        (endpoint_source, api_key_source, deployment_source),
    )
    endpoint_required = provider in {"azure_openai", "openai_compatible"}
    propagated = False
    if propagate:
        if endpoint and not os.environ.get("AZURE_OPENAI_ENDPOINT"):
            os.environ["AZURE_OPENAI_ENDPOINT"] = endpoint
            propagated = True
        if api_key and not os.environ.get("AZURE_OPENAI_API_KEY"):
            os.environ["AZURE_OPENAI_API_KEY"] = api_key
            propagated = True
        if deployment and not os.environ.get("AZURE_OPENAI_DEPLOYMENT"):
            os.environ["AZURE_OPENAI_DEPLOYMENT"] = deployment
            propagated = True

    return {
        "endpoint": endpoint,
        "api_key": api_key,
        "deployment": deployment,
        "endpoint_source": endpoint_source,
        "api_key_source": api_key_source,
        "deployment_source": deployment_source,
        "provider": provider,
        "endpoint_required": endpoint_required,
        "propagated": propagated,
        "vlm_ready": bool(api_key and deployment and (endpoint if endpoint_required else True)),
    }


def build_vlm_client(
    requested_model: str | None = None,
    *,
    propagate: bool = True,
) -> tuple[Any, dict[str, str | bool]]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is required for VLM-backed RegCOM runners") from exc

    runtime = resolve_vlm_runtime_config(propagate=propagate)
    endpoint = str(runtime.get("endpoint") or "")
    api_key = str(runtime.get("api_key") or "")
    endpoint_required = bool(runtime.get("endpoint_required"))
    requested_model_text = (requested_model or "").strip()
    effective_model = requested_model_text or str(runtime.get("deployment") or "")

    if not api_key:
        raise RuntimeError(
            "No API key configured for RegCOM VLM use. "
            "Set GPT_54_KEY, AZURE_OPENAI_API_KEY, or OPENAI_API_KEY."
        )
    if endpoint_required and not endpoint:
        raise RuntimeError(
            "No endpoint configured for RegCOM VLM use. "
            "Set GPT_54_ENDPOINT, AZURE_OPENAI_ENDPOINT, or OPENAI_ENDPOINT."
        )
    if not effective_model:
        raise RuntimeError(
            "No deployment or model configured for RegCOM VLM use. "
            "Set GPT_54_DEPLOYMENT / AZURE_OPENAI_DEPLOYMENT / OPENAI_DEPLOYMENT or pass --model."
        )

    client_kwargs: dict[str, Any] = {"api_key": api_key}
    if endpoint:
        client_kwargs["base_url"] = endpoint
    client = OpenAI(**client_kwargs)

    client_runtime = dict(runtime)
    client_runtime.update(
        {
            "requested_model": requested_model_text,
            "effective_model": effective_model,
        }
    )
    return client, client_runtime