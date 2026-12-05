"""Security controls: SSRF prevention, upload validation, and prompt-injection isolation."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from pathlib import Path
from urllib.parse import urlparse


ALLOWED_UPLOAD_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf"}
_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "169.254.169.254",
}
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _is_forbidden_ip(ip_str: str) -> bool:
    """Return True if IP address is non-public, loopback, link-local, or reserved."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return True

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped:
        ip_obj = ip_obj.ipv4_mapped

    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def validate_public_url(
    url: str,
    resolve_dns: bool = True,
    allowed_domains: list[str] | None = None,
) -> tuple[bool, str]:
    """Validate an outbound URL against SSRF and optional domain allowlists."""
    if not url or len(url) > 2048:
        return False, "URL is empty or exceeds maximum length."

    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False, "Malformed URL."

    if parsed.scheme not in {"http", "https"}:
        return False, f"Disallowed URL scheme: {parsed.scheme or 'none'}."

    if parsed.username or parsed.password:
        return False, "URL credentials are not allowed."

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return False, "URL is missing a hostname."

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith((".local", ".internal", ".localhost")):
        return False, f"Blocked internal hostname: {hostname}."

    if parsed.port is not None and parsed.port not in {80, 443}:
        return False, f"Disallowed port: {parsed.port}."

    if allowed_domains:
        if not any(hostname == d or hostname.endswith(f".{d}") for d in allowed_domains):
            return False, f"Domain '{hostname}' is not in the approved domain list."

    # Direct IP literal check
    try:
        ipaddress.ip_address(hostname)
        if _is_forbidden_ip(hostname):
            return False, f"Blocked non-public IP address: {hostname}."
        return True, ""
    except ValueError:
        pass

    if resolve_dns:
        try:
            addr_info = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
        except socket.gaierror:
            return False, f"DNS resolution failed for '{hostname}'."
        if not addr_info:
            return False, f"No addresses resolved for '{hostname}'."
        for item in addr_info:
            ip_addr = item[4][0]
            if _is_forbidden_ip(ip_addr):
                return False, f"Hostname '{hostname}' resolves to blocked non-public IP."

    return True, ""


def sanitize_filename(filename: str) -> str:
    """Return a safe basename without path traversal characters."""
    base = Path(os.path.basename(filename or "document.txt")).name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        return "document.txt"
    return cleaned[:120]


def validate_upload(filename: str, content: bytes, max_bytes: int) -> tuple[str, str]:
    """Validate uploaded research file size, extension, and basic content safety."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}")

    if not content:
        raise ValueError("Uploaded file is empty.")

    if len(content) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise ValueError(f"File exceeds maximum allowed size of {max_mb} MB.")

    if ext == ".pdf":
        if not content.lstrip()[:5].startswith(b"%PDF-"):
            raise ValueError("Invalid PDF header.")
    else:
        if b"\x00" in content[:4096]:
            raise ValueError("Binary data detected in text-based upload.")

    return safe_name, ext


def wrap_untrusted_content(source_id: str, origin: str, text: str) -> str:
    """Wrap external web/document content in explicit untrusted delimiters."""
    safe_text = (text or "").replace("</untrusted_evidence>", "[/untrusted_evidence]")
    safe_text = safe_text.replace("<untrusted_evidence", "[untrusted_evidence")
    return (
        f'<untrusted_evidence source_id="{source_id}" origin="{origin}">\n'
        f"{safe_text}\n"
        f"</untrusted_evidence>"
    )
