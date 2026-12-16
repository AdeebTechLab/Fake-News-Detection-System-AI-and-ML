"""Extract checkable text from a pasted link.

Supported sources
-----------------
* **YouTube** — video title + captions/transcript in English, Urdu
  or Punjabi (via yt-dlp, metadata only, nothing is downloaded).
  If a video has no supported captions, the title + description are
  used and that limitation is reported to the user.  Transcripts are
  spoken words, not written news, and the result says so.
* **X (Twitter) post** — post text via X's public oEmbed endpoint.
* **News article / web page** — headline + article paragraphs extracted
  from the page HTML (Open Graph title, JSON-LD ``articleBody`` when
  present, otherwise readable ``<p>`` text).

Safety
------
Only ``http``/``https`` URLs are accepted, embedded credentials are
rejected, and every host (including redirect targets) must resolve to a
public IP address — this blocks SSRF attempts against localhost or a
private network when the app is deployed.  Responses are size-capped
and time-limited.  For YouTube and X the app never fetches the raw
user-supplied URL directly; it rebuilds a canonical URL from the parsed
video/post ID first.
"""

from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
MAX_RESPONSE_BYTES = 3_000_000
MAX_TEXT_CHARS = 30_000
FETCH_TIMEOUT_SECONDS = 20

YOUTUBE_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com",
    "music.youtube.com", "youtu.be", "www.youtu.be",
}
X_HOSTS = {"x.com", "www.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"}


class LinkExtractionError(ValueError):
    """User-facing extraction failure (bad link, blocked page, no text)."""


@dataclass
class ExtractedContent:
    source_type: str          # "youtube" | "x" | "article"
    title: str
    text: str
    url: str
    author: str = ""
    note: str = ""            # limitation the user should know about
    content_type: str = "article"  # article | youtube_transcript | youtube_description | x_post
    publisher: str = ""       # og:site_name / JSON-LD publisher / channel
    published_at: str = ""    # ISO date when the page supplies one
    modified_at: str = ""

    @property
    def word_count(self) -> int:
        return len(self.text.split())


# ----------------------------------------------------------------------
# URL validation / safe fetching
# ----------------------------------------------------------------------
def normalise_url(raw: str) -> str:
    url = (raw or "").strip()
    if not url:
        raise LinkExtractionError("Paste a YouTube, X or news-article link first.")
    if "://" not in url:
        url = "https://" + url
    if len(url) > 2048:
        raise LinkExtractionError("That link is too long. Paste a normal web link.")
    return url


def _assert_public_host(hostname: str) -> None:
    host = hostname.lower().rstrip(".")
    if host in {"localhost"} or host.endswith((".local", ".internal", ".lan")):
        raise LinkExtractionError("Local or private-network links cannot be checked.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise LinkExtractionError(
            "That website could not be found. Check the link and try again."
        ) from None
    # Explicit private/reserved ranges.  (ip.is_private is not used: it
    # also flags 198.18.0.0/15, the fake-IP range many VPNs and some
    # networks use for ordinary public websites, which would break
    # legitimate link checking there.)
    blocked = [
        ipaddress.ip_network(cidr)
        for cidr in (
            "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8",
            "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24",
            "192.0.2.0/24", "192.168.0.0/16", "198.51.100.0/24",
            "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4",
            "::1/128", "64:ff9b::/96", "100::/64", "2001:db8::/32",
            "fc00::/7", "fe80::/10", "ff00::/8",
        )
    ]
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if any(ip.version == net.version and ip in net for net in blocked):
            raise LinkExtractionError(
                "Local or private-network links cannot be checked."
            )


def validate_public_url(url: str) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise LinkExtractionError("Only http:// or https:// links can be checked.")
    if not parsed.hostname:
        raise LinkExtractionError("That does not look like a valid link.")
    if parsed.username or parsed.password:
        raise LinkExtractionError("Links with embedded passwords cannot be checked.")
    _assert_public_host(parsed.hostname)
    return parsed


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_public_url(newurl)  # every redirect target is re-checked
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def safe_fetch(url: str, accept: str = "text/html,application/json,*/*") -> str:
    validate_public_url(url)
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": accept,
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    try:
        with opener.open(request, timeout=FETCH_TIMEOUT_SECONDS) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            charset = response.headers.get_content_charset() or "utf-8"
    except urllib.error.HTTPError as exc:
        raise LinkExtractionError(
            f"The website refused the request (HTTP {exc.code}). "
            "It may be paywalled or blocking automated access — "
            "copy the article text and paste it in the Text tab instead."
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise LinkExtractionError(
            "Could not reach that website. Check the link and your "
            "internet connection, or paste the text manually."
        ) from None
    if len(raw) > MAX_RESPONSE_BYTES:
        raw = raw[:MAX_RESPONSE_BYTES]
    return raw.decode(charset, errors="ignore")


# ----------------------------------------------------------------------
# YouTube
# ----------------------------------------------------------------------
_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def parse_youtube_id(parsed: urllib.parse.ParseResult) -> str | None:
    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        return None
    if host.endswith("youtu.be"):
        candidate = parsed.path.strip("/").split("/")[0]
        return candidate if _YOUTUBE_ID_RE.match(candidate) else None
    query = urllib.parse.parse_qs(parsed.query)
    if query.get("v") and _YOUTUBE_ID_RE.match(query["v"][0]):
        return query["v"][0]
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 2 and parts[0] in {"shorts", "live", "embed", "v"}:
        return parts[1] if _YOUTUBE_ID_RE.match(parts[1]) else None
    return None


def _clean_transcript(transcript: str) -> str:
    transcript = re.sub(r"\[[^\]]{1,30}\]", " ", transcript)  # [Music], [Applause]
    transcript = transcript.replace("♪", " ")
    return re.sub(r"\s+", " ", transcript).strip()


def parse_caption_json3(payload: str) -> str:
    """Turn YouTube's json3 caption format into plain transcript text."""
    try:
        document = json.loads(payload)
    except json.JSONDecodeError:
        return ""
    pieces: list[str] = []
    for event in document.get("events", []) or []:
        for segment in event.get("segs", []) or []:
            text = (segment.get("utf8") or "").strip()
            if text:
                pieces.append(text)
    return _clean_transcript(" ".join(pieces))


def parse_caption_vtt(payload: str) -> str:
    """Turn WebVTT captions into plain transcript text.

    Cue timings, cue numbers, NOTE/STYLE blocks and inline tags are
    dropped.  Auto-captions repeat rolling lines, so consecutive
    duplicate lines are collapsed.
    """
    lines: list[str] = []
    for raw in (payload or "").replace("\r\n", "\n").split("\n"):
        line = raw.strip()
        if (not line or line == "WEBVTT" or "-->" in line
                or line.startswith(("NOTE", "STYLE", "REGION"))
                or line.isdigit()):
            continue
        line = html.unescape(re.sub(r"<[^>]+>", " ", line)).strip()
        if line and (not lines or lines[-1] != line):
            lines.append(line)
    return _clean_transcript(" ".join(lines))


def parse_caption_srv(payload: str) -> str:
    """Turn srv1/srv2/srv3/TTML caption XML into plain text.

    srv1/srv2 put words in ``<text>`` elements, srv3 in ``<p><s>``
    elements and TTML in ``<p>`` elements; all are read the same way.
    """
    pieces = []
    for match in re.finditer(
            r"<(?:text|p)(?:\s[^>]*)?>(.*?)</(?:text|p)>",
            payload or "", re.S | re.I):
        inner = re.sub(r"<[^>]+>", " ", match.group(1))
        text = html.unescape(inner).strip()
        if text:
            pieces.append(text)
    return _clean_transcript(" ".join(pieces))


_CAPTION_PARSERS = {
    "json3": parse_caption_json3,
    "vtt": parse_caption_vtt,
    "srv1": parse_caption_srv,
    "srv2": parse_caption_srv,
    "srv3": parse_caption_srv,
    "ttml": parse_caption_srv,
}
# Preferred fetch order when a track offers several formats.
_CAPTION_FORMATS = ("json3", "vtt", "srv3", "srv2", "srv1", "ttml")

CAPTION_LANGUAGES = {
    "ur": "Urdu", "pa": "Punjabi", "en": "English",
}


def _caption_candidates(info: dict) -> list[dict]:
    """Ordered caption tracks SignalLens may legitimately check.

    Manual (uploaded) English/Urdu/Punjabi tracks first, then
    automatic captions **only in the video's original language**
    (``en-orig``/``ur-orig``/``pa-orig``).  Machine-translated
    automatic tracks are deliberately skipped: checking a translation
    with the wrong language model gives a meaningless verdict, and a
    video whose original speech is in a removed/unsupported language
    must not sneak in through a translated track.  Each candidate
    lists every format URL offered for that track so a failed json3
    fetch can fall back to vtt/srv for the same track.
    """
    preferred = str(info.get("language") or "")[:2].lower()
    order = [preferred] if preferred in CAPTION_LANGUAGES else []
    order += [code for code in ("ur", "pa", "en") if code not in order]

    def formats(tracks) -> list[tuple[str, str]]:
        by_ext = {str(t.get("ext") or ""): t.get("url")
                  for t in tracks or [] if t.get("url")}
        return [(ext, by_ext[ext]) for ext in _CAPTION_FORMATS
                if by_ext.get(ext)]

    candidates: list[dict] = []
    manual = info.get("subtitles") or {}
    for code in order:
        for language, tracks in manual.items():
            base = str(language).lower().split("-")[0]
            if base != code:
                continue
            offered = formats(tracks)
            if offered:
                candidates.append({
                    "language": CAPTION_LANGUAGES[code],
                    "kind": "manual", "formats": offered})
    automatic = info.get("automatic_captions") or {}
    for code in order:
        offered = formats(automatic.get(f"{code}-orig"))
        if offered:
            candidates.append({
                "language": CAPTION_LANGUAGES[code],
                "kind": "automatic", "formats": offered})
    return candidates


def _caption_url(info: dict) -> tuple[str, str] | None:
    """First supported caption track (kept for compatibility)."""
    candidates = _caption_candidates(info)
    if not candidates:
        return None
    first = candidates[0]
    return first["formats"][0][1], first["language"]


def _youtube_error_message(exc: Exception) -> str:
    """Classify a yt-dlp failure into a clear, honest user message.

    SignalLens never bypasses YouTube protections (no cookies, no
    sign-in, no age-gate tricks); blocked videos get a plain
    explanation plus the manual-transcript fallback.
    """
    detail = str(exc).lower()
    manual = ("Copy the transcript manually (video page → ...more → "
              "Open transcript) and use the Text tab.")
    if "age" in detail and ("restrict" in detail or "confirm" in detail):
        return ("That YouTube video is age-restricted and needs a "
                "signed-in account. SignalLens does not sign in. "
                + manual)
    if "not a bot" in detail:
        return ("YouTube blocked automatic reading of this video "
                "(sign-in / not-a-bot check). SignalLens does not "
                "bypass that protection. " + manual)
    if "429" in detail or "too many requests" in detail:
        return ("YouTube is rate-limiting automatic reading right now "
                "(HTTP 429). Wait a few minutes and try once more, or "
                + manual[0].lower() + manual[1:])
    if "private video" in detail or "this video is private" in detail:
        return ("That YouTube video is private, so SignalLens cannot "
                "read it. Only public videos can be checked by link.")
    if "members-only" in detail or "join this channel" in detail:
        return ("That YouTube video is members-only, so SignalLens "
                "cannot read it. " + manual)
    if "live event will begin" in detail or "premieres in" in detail \
            or "is upcoming" in detail:
        return ("That YouTube video has not started yet (live/upcoming), "
                "so there is no transcript to check. Try again after "
                "the broadcast.")
    if "not available in your country" in detail \
            or "blocked it in your country" in detail:
        return ("That YouTube video is blocked in this region, so "
                "SignalLens cannot read it. " + manual)
    if "removed" in detail or "no longer available" in detail \
            or "video unavailable" in detail or "does not exist" in detail:
        return ("That YouTube video is removed or unavailable. Check "
                "the link, or paste the news text in the Text tab.")
    if "copyright" in detail:
        return ("That YouTube video is blocked for copyright reasons, "
                "so SignalLens cannot read it. " + manual)
    return ("Could not read that YouTube video. It may be private, "
            "age-restricted or removed. " + manual)


def extract_youtube(video_id: str) -> ExtractedContent:
    canonical = f"https://www.youtube.com/watch?v={video_id}"
    try:
        import yt_dlp
    except ImportError:
        raise LinkExtractionError(
            "YouTube link support is not installed. Run: pip install -r requirements.txt"
        ) from None

    options = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": FETCH_TIMEOUT_SECONDS,
        "retries": 1,
        "extractor_retries": 1,
        # Metadata/captions only: a video with no downloadable format
        # can still have a readable title, description and captions.
        "ignore_no_formats_error": True,
        "writesubtitles": False,
        "writeautomaticsub": False,
        "http_headers": {"Accept-Language": "en-US,en;q=0.9,ur;q=0.8"},
    }
    try:
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(canonical, download=False)
    except Exception as exc:
        raise LinkExtractionError(_youtube_error_message(exc)) from None
    if not info:
        raise LinkExtractionError(_youtube_error_message(
            Exception("video unavailable")))

    title = (info.get("title") or "").strip()
    author = (info.get("channel") or info.get("uploader") or "").strip()
    description = (info.get("description") or "").strip()
    from .content_signals import parse_publication_date
    published = parse_publication_date(
        info.get("upload_date") or info.get("timestamp")
        or info.get("release_timestamp"))
    published_at = published.isoformat() if published else ""
    is_live = bool(info.get("is_live")) or \
        str(info.get("live_status") or "") in {"is_live", "post_live"}

    # Try each supported caption track, and each format it offers.
    # A blocked/failed caption fetch must never kill the whole check:
    # fall through to the next format/track, then to the description.
    caption_blocked = False
    best_short: tuple[str, str] | None = None
    fetches = 0
    for candidate in _caption_candidates(info):
        for ext, caption_url in candidate["formats"]:
            if fetches >= 8 or caption_blocked:
                break
            fetches += 1
            try:
                payload = safe_fetch(
                    caption_url,
                    accept="application/json,text/vtt,application/xml,*/*")
            except LinkExtractionError as exc:
                if "429" in str(exc):
                    # Rate-limited: stop asking YouTube for captions
                    # and use the description instead of hammering it.
                    caption_blocked = True
                continue
            transcript = _CAPTION_PARSERS[ext](payload)
            words = len(transcript.split())
            if words >= 40:
                return ExtractedContent(
                    source_type="youtube",
                    title=title,
                    text=transcript[:MAX_TEXT_CHARS],
                    url=canonical,
                    author=author,
                    note=(
                        f"Checked the video title and "
                        f"{candidate['language']} transcript. "
                        "Spoken transcripts differ from written news "
                        "articles, so this result is weaker."
                        + (" Transcript was shortened for analysis."
                           if len(transcript) > MAX_TEXT_CHARS else "")
                    ),
                    content_type="youtube_transcript",
                    publisher=author, published_at=published_at,
                )
            if words >= 25 and (best_short is None
                                or words > len(best_short[0].split())):
                best_short = (transcript, candidate["language"])
        if caption_blocked:
            break

    if best_short is not None:
        transcript, caption_language = best_short
        return ExtractedContent(
            source_type="youtube",
            title=title,
            text=transcript[:MAX_TEXT_CHARS],
            url=canonical,
            author=author,
            note=(
                f"Checked the video title and short "
                f"{caption_language} transcript. Short spoken text "
                "gives a weaker result than a full article."
            ),
            content_type="youtube_transcript",
            publisher=author, published_at=published_at,
        )

    if len(description.split()) >= 40:
        if caption_blocked:
            reason = ("YouTube rate-limited the caption download "
                      "(HTTP 429), so only the video title and "
                      "description were checked. ")
        elif _caption_candidates(info):
            reason = ("The available captions were too short or could "
                      "not be read, so only the video title and "
                      "description were checked. ")
        else:
            reason = ("No original English, Urdu or Punjabi captions "
                      "were available, so only the video title and "
                      "description were checked. ")
        return ExtractedContent(
            source_type="youtube",
            title=title,
            text=description[:MAX_TEXT_CHARS],
            url=canonical,
            author=author,
            note=(
                reason
                + "The result is less reliable than a full transcript "
                "check."
                + (" This is a live/recent broadcast; captions may "
                   "appear later." if is_live else "")
            ),
            content_type="youtube_description",
            publisher=author, published_at=published_at,
        )
    if caption_blocked:
        raise LinkExtractionError(
            "YouTube is rate-limiting automatic reading right now "
            "(HTTP 429) and this video's description is too short to "
            "check instead. Wait a few minutes and try once more, or "
            "copy the transcript manually (video page → ...more → "
            "Open transcript) and use the Text tab.")
    raise LinkExtractionError(
        "That video has no English, Urdu or Punjabi captions and "
        "its description is too "
        "short to check. Copy the transcript manually and use the Text tab."
    )


# ----------------------------------------------------------------------
# X (Twitter)
# ----------------------------------------------------------------------
_X_STATUS_RE = re.compile(r"^/(?:[^/]+/status|i/web/status)/(\d+)")


def parse_x_status(parsed: urllib.parse.ParseResult) -> tuple[str, str] | None:
    host = (parsed.hostname or "").lower()
    if host not in X_HOSTS:
        return None
    match = _X_STATUS_RE.match(parsed.path)
    if not match:
        return None
    username = parsed.path.strip("/").split("/")[0]
    return username, match.group(1)


def parse_x_oembed(payload: str) -> tuple[str, str]:
    """Return (author, post_text) from X's oEmbed JSON response."""
    try:
        document = json.loads(payload)
    except json.JSONDecodeError:
        return "", ""
    author = (document.get("author_name") or "").strip()
    blockquote = document.get("html") or ""
    paragraph = re.search(r"<p[^>]*>(.*?)</p>", blockquote, re.S | re.I)
    raw = paragraph.group(1) if paragraph else blockquote
    raw = re.sub(r"<br\s*/?>", "\n", raw, flags=re.I)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    text = re.sub(r"https?://\S+", " ", text)          # t.co media links
    text = re.sub(r"[ \t]+", " ", text).strip()
    return author, text


def extract_x(username: str, status_id: str) -> ExtractedContent:
    canonical = f"https://x.com/{username}/status/{status_id}"
    oembed_url = (
        "https://publish.x.com/oembed?omit_script=true&url="
        + urllib.parse.quote(canonical, safe="")
    )
    author, text = parse_x_oembed(safe_fetch(oembed_url, accept="application/json"))
    if not text:
        raise LinkExtractionError(
            "Could not read that X post. It may be protected, deleted or "
            "from a private account. Copy the post text and use the Text tab."
        )
    from datetime import datetime, timezone
    try:
        stamp = ((int(status_id) >> 22) + 1288834974657) / 1000
        published_at = datetime.fromtimestamp(
            stamp, tz=timezone.utc).date().isoformat()
    except (ValueError, OverflowError, OSError):
        published_at = ""
    return ExtractedContent(
        source_type="x",
        title=f"X post by {author or username}",
        text=text[:MAX_TEXT_CHARS],
        url=canonical,
        author=author or username,
        note=(
            "Checked the post text only. Short posts give a less reliable "
            "result; a full article or thread works better."
            if len(text.split()) < 60 else "Checked the full post text."
        ),
        content_type="x_post",
        publisher="X", published_at=published_at,
    )


# ----------------------------------------------------------------------
# News article / web page
# ----------------------------------------------------------------------
class _ArticleParser(HTMLParser):
    """Collect title, meta description, JSON-LD body and <p> text."""

    _IGNORED = {"script", "style", "nav", "footer", "header", "aside",
                "form", "noscript", "svg", "button"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.meta_title = ""
        self.meta_description = ""
        self.paragraphs: list[str] = []
        self.json_ld_blocks: list[str] = []
        self.meta: dict[str, str] = {}
        self.time_datetime = ""
        self._stack: list[str] = []
        self._capture: str | None = None
        self._buffer: list[str] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "meta":
            key = (attributes.get("property") or attributes.get("name") or "").lower()
            content = (attributes.get("content") or "").strip()
            if key and content and key not in self.meta:
                self.meta[key] = content
            if key in {"og:title", "twitter:title"} and content:
                self.meta_title = content
            elif key in {"og:description", "twitter:description", "description"} and content:
                self.meta_description = content
            return
        if tag == "time" and attributes.get("datetime") and not self.time_datetime:
            self.time_datetime = attributes["datetime"].strip()
        self._stack.append(tag)
        if tag == "title":
            self._capture, self._buffer = "title", []
        elif tag == "p" and not (set(self._stack) & self._IGNORED):
            self._capture, self._buffer = "p", []
        elif tag == "script" and "ld+json" in (attributes.get("type") or ""):
            self._capture, self._buffer = "jsonld", []

    def handle_endtag(self, tag):
        if self._capture == "title" and tag == "title":
            self.title = " ".join("".join(self._buffer).split())
            self._capture = None
        elif self._capture == "p" and tag == "p":
            text = " ".join("".join(self._buffer).split())
            if len(text) >= 40:
                self.paragraphs.append(text)
            self._capture = None
        elif self._capture == "jsonld" and tag == "script":
            self.json_ld_blocks.append("".join(self._buffer))
            self._capture = None
        if tag in self._stack:
            while self._stack and self._stack.pop() != tag:
                pass

    def handle_data(self, data):
        if self._capture:
            self._buffer.append(data)


def _json_ld_article_body(blocks: list[str]) -> str:
    def search(node) -> str:
        if isinstance(node, dict):
            body = node.get("articleBody")
            if isinstance(body, str) and len(body.split()) >= 60:
                return body
            for value in node.values():
                found = search(value)
                if found:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = search(item)
                if found:
                    return found
        return ""

    for block in blocks:
        try:
            found = search(json.loads(block))
        except (json.JSONDecodeError, TypeError):
            continue
        if found:
            return re.sub(r"\s+", " ", html.unescape(found)).strip()
    return ""


def _json_ld_metadata(blocks: list[str]) -> dict:
    """Publisher/author/date fields from JSON-LD, when present."""
    found: dict[str, str] = {}

    def name_of(value) -> str:
        if isinstance(value, dict):
            return str(value.get("name") or "").strip()
        if isinstance(value, list):
            for item in value:
                name = name_of(item)
                if name:
                    return name
            return ""
        return str(value or "").strip()

    def search(node) -> None:
        if isinstance(node, dict):
            for key, field in (("publisher", "publisher"),
                               ("author", "author"),
                               ("datePublished", "published_at"),
                               ("dateModified", "modified_at")):
                if field not in found and node.get(key):
                    value = name_of(node[key]) if field in {
                        "publisher", "author"} else str(node[key]).strip()
                    if value:
                        found[field] = value
            for value in node.values():
                search(value)
        elif isinstance(node, list):
            for item in node:
                search(item)

    for block in blocks:
        try:
            search(json.loads(block))
        except (json.JSONDecodeError, TypeError):
            continue
    return found


def parse_article_metadata(page_html: str, url: str = "") -> dict:
    """Publisher, author and publication/modified dates from a page.

    Sources, in order: Open Graph / article meta tags, JSON-LD, a
    ``<time datetime>`` element, then the host name as publisher.
    Dates are normalised to ISO ``YYYY-MM-DD``; unparseable page dates
    are reported as empty rather than guessed.
    """
    from .content_signals import parse_publication_date

    parser = _ArticleParser()
    try:
        parser.feed(page_html)
    except Exception:
        pass
    meta = parser.meta
    structured = _json_ld_metadata(parser.json_ld_blocks)
    publisher = (meta.get("og:site_name") or meta.get("publisher")
                 or structured.get("publisher") or "")
    if not publisher and url:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        publisher = host[4:] if host.startswith("www.") else host
    author = (meta.get("author") or meta.get("article:author")
              or structured.get("author") or "")
    published_raw = (meta.get("article:published_time")
                     or meta.get("datepublished") or meta.get("date")
                     or structured.get("published_at")
                     or parser.time_datetime or "")
    modified_raw = (meta.get("article:modified_time")
                    or meta.get("datemodified")
                    or structured.get("modified_at") or "")
    published = parse_publication_date(published_raw)
    modified = parse_publication_date(modified_raw)
    return {
        "publisher": publisher.strip(),
        "author": author.strip(),
        "published_at": published.isoformat() if published else "",
        "modified_at": modified.isoformat() if modified else "",
    }


def parse_article_html(page_html: str) -> tuple[str, str]:
    """Return (headline, article_text) extracted from page HTML."""
    parser = _ArticleParser()
    try:
        parser.feed(page_html)
    except Exception:
        pass
    title = parser.meta_title or parser.title
    body = _json_ld_article_body(parser.json_ld_blocks)
    if not body:
        seen: set[str] = set()
        unique = []
        for paragraph in parser.paragraphs:
            if paragraph not in seen:
                seen.add(paragraph)
                unique.append(paragraph)
        body = "\n\n".join(unique)
    if len(body.split()) < 40 and parser.meta_description:
        body = (parser.meta_description + "\n\n" + body).strip()
    return title.strip(), body.strip()


def extract_article(url: str) -> ExtractedContent:
    page_html = safe_fetch(url)
    title, text = parse_article_html(page_html)
    metadata = parse_article_metadata(page_html, url)
    if len(text.split()) < 40:
        raise LinkExtractionError(
            "Could not extract enough article text from that page. It may "
            "be paywalled, a homepage, or blocking automated access. Open "
            "the article, copy its text, and use the Text tab instead."
        )
    return ExtractedContent(
        source_type="article",
        title=title or "Web article",
        text=text[:MAX_TEXT_CHARS],
        url=url,
        note="Checked the headline and article text extracted from the page."
        + (" Article was shortened for analysis." if len(text) > MAX_TEXT_CHARS else ""),
        author=metadata["author"],
        publisher=metadata["publisher"],
        published_at=metadata["published_at"],
        modified_at=metadata["modified_at"],
    )


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
def extract_from_url(raw_url: str) -> ExtractedContent:
    url = normalise_url(raw_url)
    parsed = validate_public_url(url)
    host = (parsed.hostname or "").lower()

    if host in YOUTUBE_HOSTS:
        video_id = parse_youtube_id(parsed)
        if not video_id:
            raise LinkExtractionError(
                "That YouTube link does not point to a single video. "
                "Open the video, copy its link, and paste that."
            )
        return extract_youtube(video_id)

    if host in X_HOSTS:
        status = parse_x_status(parsed)
        if not status:
            raise LinkExtractionError(
                "That X link does not point to a single post. Open the "
                "post, copy its link (it contains /status/), and paste that."
            )
        return extract_x(*status)

    return extract_article(url)
