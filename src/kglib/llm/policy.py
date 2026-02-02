from __future__ import annotations

from dataclasses import dataclass
import ipaddress
from urllib.parse import urlparse


_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _extract_host(base_url: str) -> str | None:
    if not base_url:
        return None
    target = base_url.strip()
    if "://" not in target:
        target = f"http://{target}"
    parsed = urlparse(target)
    return parsed.hostname


def is_local_endpoint(base_url: str) -> bool:
    host = _extract_host(base_url)
    if host is None:
        return True
    host = host.strip().lower()
    if not host:
        return True
    if host in _LOCAL_HOSTS or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback


@dataclass(frozen=True)
class LLMEndpointPolicy:
    data_boundary: str = "local"
    allow_external: bool = False

    def __post_init__(self) -> None:
        boundary = (self.data_boundary or "local").strip().lower()
        if boundary not in {"local", "external"}:
            raise ValueError("data_boundary must be 'local' or 'external'")
        object.__setattr__(self, "data_boundary", boundary)

    def allows(self, base_url: str) -> bool:
        if not base_url or is_local_endpoint(base_url):
            return True
        if self.allow_external:
            return True
        return self.data_boundary == "external"


def resolve_endpoint_policy(
    policy: LLMEndpointPolicy | dict | None = None,
    *,
    data_boundary: str | None = None,
    allow_external: bool | None = None,
) -> LLMEndpointPolicy:
    if isinstance(policy, LLMEndpointPolicy):
        return policy
    if isinstance(policy, dict):
        return LLMEndpointPolicy(**policy)
    boundary = data_boundary if data_boundary is not None else "local"
    allow = allow_external if allow_external is not None else False
    return LLMEndpointPolicy(data_boundary=boundary, allow_external=allow)


def ensure_endpoint_allowed(base_url: str, policy: LLMEndpointPolicy) -> None:
    if policy.allows(base_url):
        return
    raise ValueError(
        "Refusing to send data to non-local LLM endpoint. "
        "Set data_boundary='external' or allow_external=True to acknowledge the data boundary."
    )
