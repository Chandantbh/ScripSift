"""Offline URL and email-header indicators for scanner triage."""

import html
import ipaddress
import re
from email import message_from_bytes, message_from_string
from email.header import decode_header, make_header
from email.message import Message
from email.policy import default
from email.utils import parseaddr
from urllib.parse import urlsplit


URL_PATTERN = re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+", re.IGNORECASE)
URL_TRAILING_PUNCTUATION = ".,;:!?)]}"
SHORTENER_DOMAINS = frozenset(
    {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd"}
)


def _decoded_header(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except (LookupError, UnicodeDecodeError, ValueError):
        return value


def _sender_domain(address: str) -> str | None:
    _, parsed_address = parseaddr(address)
    if "@" not in parsed_address:
        return None
    domain = parsed_address.rsplit("@", 1)[1].strip().lower().rstrip(".")
    return domain or None


def _domain_matches(host: str, sender_domain: str) -> bool:
    return (
        host == sender_domain
        or host.endswith("." + sender_domain)
        or sender_domain.endswith("." + host)
    )


def extract_urls(text: str) -> list[str]:
    """Extract unique HTTP(S) and www links without contacting them."""
    urls = []
    seen = set()
    for match in URL_PATTERN.finditer(text):
        url = match.group(0).rstrip(URL_TRAILING_PUNCTUATION)
        if url.lower() not in seen:
            seen.add(url.lower())
            urls.append(url)
    return urls


def inspect_url(url: str, sender_domain: str | None = None) -> dict:
    candidate = url if "://" in url else "http://" + url
    try:
        parsed = urlsplit(candidate)
        host = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return {
            "url": url,
            "host": "",
            "suspicious": True,
            "reasons": ["URL is malformed"],
            "domain_mismatch": False,
            "sender_domain": sender_domain,
        }
    reasons = []
    if parsed.scheme.lower() != "https":
        reasons.append("link does not use HTTPS")
    if parsed.username is not None or parsed.password is not None:
        reasons.append("URL contains embedded credentials")
    if host.startswith("xn--") or ".xn--" in host:
        reasons.append("hostname uses internationalized/punycode encoding")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        reasons.append("link uses a raw IP address")
    if host in SHORTENER_DOMAINS:
        reasons.append("link uses a URL-shortening service")

    domain_mismatch = bool(
        sender_domain and host and not _domain_matches(host, sender_domain)
    )
    return {
        "url": url,
        "host": host,
        "suspicious": bool(reasons),
        "reasons": reasons,
        "domain_mismatch": domain_mismatch,
        "sender_domain": sender_domain,
    }


def analyze_urls(text: str, sender_domain: str | None = None) -> dict:
    links = [inspect_url(url, sender_domain) for url in extract_urls(text)]
    return {
        "links": links,
        "suspicious_links": [link for link in links if link["suspicious"]],
        "domain_mismatches": [link for link in links if link["domain_mismatch"]],
        "domain_mismatch": any(link["domain_mismatch"] for link in links),
    }


def _message_body(message: Message) -> str:
    plain_parts = []
    html_parts = []
    for part in message.walk():
        if part.get_content_maintype() == "multipart":
            continue
        if part.get_content_disposition() == "attachment":
            continue
        if part.get_content_type() not in ("text/plain", "text/html"):
            continue
        payload = part.get_payload(decode=True)
        charset = part.get_content_charset() or "utf-8"
        if payload is None:
            raw_payload = part.get_payload()
            content = raw_payload if isinstance(raw_payload, str) else ""
        else:
            try:
                content = payload.decode(charset, errors="replace")
            except LookupError as error:
                raise ValueError(f"Email body uses an unsupported charset: {charset}") from error
        if part.get_content_type() == "text/plain":
            plain_parts.append(content)
        else:
            html_parts.append(content)

    if plain_parts:
        return "\n".join(plain_parts)
    if html_parts:
        text = re.sub(r"<[^>]+>", " ", "\n".join(html_parts))
        return html.unescape(re.sub(r"\s+", " ", text)).strip()
    return ""


def parse_eml(raw_email: bytes | str) -> tuple[str, dict]:
    """Return decoded message body and a header/URL analysis summary."""
    message = (
        message_from_bytes(raw_email, policy=default)
        if isinstance(raw_email, bytes)
        else message_from_string(raw_email, policy=default)
    )
    from_header = _decoded_header(message.get("From"))
    reply_to = _decoded_header(message.get("Reply-To"))
    sender_domain = _sender_domain(from_header)
    reply_to_domain = _sender_domain(reply_to) if reply_to else None
    body = _message_body(message)
    analysis = analyze_urls(body, sender_domain)
    return body, {
        "from": from_header,
        "from_domain": sender_domain,
        "reply_to": reply_to,
        "reply_to_domain": reply_to_domain,
        "reply_to_mismatch": bool(
            sender_domain
            and reply_to_domain
            and not _domain_matches(reply_to_domain, sender_domain)
        ),
        **analysis,
    }


def analyze_email_headers(raw_email: str) -> dict:
    """Inspect pasted raw headers/message text and its links, without network lookups."""
    _, analysis = parse_eml(raw_email)
    if not analysis["links"]:
        analysis = analyze_urls(raw_email, analysis["from_domain"])
        analysis["from"] = ""
        analysis["from_domain"] = None
        analysis["reply_to"] = ""
        analysis["reply_to_domain"] = None
        analysis["reply_to_mismatch"] = False
    return analysis
