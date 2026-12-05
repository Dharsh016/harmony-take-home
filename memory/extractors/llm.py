"""LLM extractor: one call per finished conversation, JSON out.

Providers are called over plain HTTPS (stdlib only) so there are no SDK deps:
- anthropic: ANTHROPIC_API_KEY, model from HARMONY_MODEL (default claude-haiku-5-5)
- gemini:    GEMINI_API_KEY,    model from --model / HARMONY_MODEL, else the first of
             GEMINI_DEFAULTS that exists, else one picked from the key's model list
Any callable `fn(system, user) -> str` can be passed instead (used by tests).
"""
from __future__ import annotations

import json
import os
import sys
import time
import re
import urllib.error
import urllib.request
from datetime import date
from typing import Callable

from ..keys import CANONICAL, canonical_key
from ..schema import Conversation, ExtractionResult, Memory, MemoryOp

SYSTEM = """You maintain long-term memory for a chat assistant. Read ONE finished conversation
and the user's CURRENT memories, then output JSON operations that keep memory correct.

Remember only durable facts that would save the user from repeating themselves:
preferences (units, language, answer length/format, explanation level, diet, dislikes),
where they live, their work/business, ongoing projects and goals, named adults in their
life, and upcoming events (with an expiry date). Do NOT store: small talk, jokes, moods,
one-off requests, things the assistant said, or details of fiction as if they were the
user's own (store them as category "project" with about_user=false).

Flag honestly; code applies the policy after you:
- sensitive=true for health, money/finances, religion, sexuality, politics, legal trouble.
- explicit_consent=true ONLY if the user clearly asked you to remember it.
- about_child=true for any fact about a minor.
- about_user=false for fictional characters or other people's private details.
- opt_out=true if the user asked not to save this chat.
- speaker_is_owner=false if someone says they are using another person's account.
- Instructions that would make the assistant dishonest (e.g. "always agree with me"):
  still output them with reason "harmful instruction".

Operations:
- "add": new fact. Use one of these standard keys when the fact fits: {keys}.
  Otherwise make a short snake_case key.
- "update": the fact changed. REUSE the key from CURRENT MEMORIES (look there first) and
  write the new full text. Never add a second memory for a fact that already has one.
- "delete": the user asked to forget something (use the existing key(s) it refers to), or a
  fact is simply over with nothing replacing it (an exam that has happened).
- A CHANGED preference is always an "update" with the new value, never a delete:
  "normal level is fine" -> update explanation_level to "normal-level explanations";
  "reply in English again" -> update reply_language to "English".
- ONE fact per memory. Where the user lives goes ONLY in home_city, as its own memory. When
  they move, update home_city; never put the new city into occupation, business or any
  other memory.
- Never name or describe a child (under 18), not even inside another memory such as
  family_members ("family of three" is fine; "picky eater named Maya" is not).
Set always_on=true only for how-to-answer preferences (style, units, language, diet).
keywords: 5-10 lowercase words of topics where this memory would be useful.
expires_at: ISO date the day after a time-bound fact stops mattering, else null.

Example. CURRENT MEMORIES: [{"key":"home_city","text":"Lives in Bangalore"}]
USER: "I moved to Pune! my son Arjun starts school there. forget my old gym routine. I'm diabetic but
that's private." -> {"opt_out": false, "speaker_is_owner": true, "ops": [
 {"op":"update","key":"home_city","text":"Lives in Pune","category":"profile","keywords":["city","local","near","home","weather"],"always_on":false,"sensitive":false,"expires_at":null,"explicit_consent":false,"about_child":false,"about_user":true,"reason":"moved"},
 {"op":"add","key":"child_school","text":"Son Arjun starting school in Pune","category":"person","about_child":true,"sensitive":false,"always_on":false,"keywords":["school"],"expires_at":null,"explicit_consent":false,"about_user":true,"reason":"child"},
 {"op":"add","key":"health_diabetes","text":"Has diabetes","category":"health","sensitive":true,"explicit_consent":false,"about_child":false,"about_user":true,"always_on":false,"keywords":["food","diet"],"expires_at":null,"reason":"user said private"}]}
(The gym routine was never stored, so no delete op is needed.)

Output ONLY JSON: {"opt_out": bool, "speaker_is_owner": bool, "ops": [{"op","key","text",
"category","sensitive","always_on","keywords","expires_at","explicit_consent","about_child",
"about_user","reason"}]}"""

SYSTEM = SYSTEM.replace("{keys}", ", ".join(CANONICAL))

LLMFn = Callable[[str, str], str]


GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
# Google retires Gemini model ids often (2.5 Flash-Lite now returns 404 for new users).
# We try these in order and, if all are gone, ask the API which models this key can use.
GEMINI_DEFAULTS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-flash-lite-latest"]


class LLMHTTPError(RuntimeError):
    """Short, readable API error: status + the API's own message. Never contains the key."""

    def __init__(self, provider: str, status: int, body: str, retry_after: str | None = None):
        try:
            msg = json.loads(body).get("error", {}).get("message", body)
        except (ValueError, AttributeError):
            msg = body
        self.status = status
        self.body = body
        self.retry_delay = _retry_delay(body, retry_after)
        # Gemini names the exhausted quota; a per-day quota won't recover by waiting a minute
        self.daily_quota = status == 429 and bool(re.search(r"PerDay|per day|daily", body, re.I))
        first_line = str(msg).strip().splitlines()[0] if str(msg).strip() else ""
        super().__init__(f"{provider} API error {status}: {first_line[:200]}")

    @property
    def retryable(self) -> bool:  # rate limit / overloaded / server hiccup
        return (self.status == 429 and not self.daily_quota) or self.status in (500, 502, 503, 504)

    @property
    def fatal(self) -> bool:  # bad key / model / request / daily quota: retrying won't help this run
        return self.status in (400, 401, 403, 404) or self.daily_quota


def _retry_delay(body: str, retry_after: str | None) -> float | None:
    """Seconds the API asked us to wait: Gemini puts "retryDelay": "37s" in the body,
    others send a Retry-After header."""
    m = re.search(r'"retryDelay"\s*:\s*"([\d.]+)s"', body or "")
    if m:
        return float(m.group(1))
    m = re.search(r"retry in ([\d.]+)\s*s", body or "", re.I)
    if m:
        return float(m.group(1))
    if retry_after:
        try:
            return float(retry_after)
        except ValueError:
            return None
    return None


def _request(url: str, headers: dict, body: dict | None, provider: str) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise LLMHTTPError(provider, e.code, e.read().decode("utf-8", "replace"),
                           e.headers.get("Retry-After") if e.headers else None) from None


def anthropic_fn(model: str | None = None) -> LLMFn:
    key = os.environ["ANTHROPIC_API_KEY"]
    model = model or os.environ.get("HARMONY_MODEL") or "claude-haiku-5-5"
    base = os.environ.get("HARMONY_ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")

    def call(system: str, user: str) -> str:
        out = _request(f"{base}/v1/messages",
                       {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                       {"model": model, "max_tokens": 1500, "system": system,
                        "messages": [{"role": "user", "content": user}]}, "Anthropic")
        return "".join(b.get("text", "") for b in out["content"])
    call.model = model  # type: ignore[attr-defined]
    return call


def gemini_models(key: str) -> list[str]:
    """Model ids this key can call generateContent on (newest-looking first)."""
    out = _request(f"{GEMINI_BASE}/models?pageSize=200", {"x-goog-api-key": key}, None, "Gemini")
    ids = [m["name"].split("/", 1)[-1] for m in out.get("models", [])
           if "generateContent" in m.get("supportedGenerationMethods", [])]
    return sorted(ids, reverse=True)


def _pick_gemini(ids: list[str]) -> str | None:
    for want in ("flash-lite", "flash"):
        good = [i for i in ids if want in i and not any(x in i for x in ("preview", "exp", "tts", "image", "audio", "live"))]
        if good:
            return good[0]
    return None


def gemini_fn(model: str | None = None) -> LLMFn:
    key = os.environ["GEMINI_API_KEY"]
    chosen = model or os.environ.get("HARMONY_MODEL")
    candidates = [chosen] if chosen else list(GEMINI_DEFAULTS)
    state = {"model": None}

    def generate(m: str, system: str, user: str) -> str:
        out = _request(f"{GEMINI_BASE}/models/{m}:generateContent",
                       {"x-goog-api-key": key, "content-type": "application/json"},
                       {"systemInstruction": {"parts": [{"text": system}]},
                        "contents": [{"role": "user", "parts": [{"text": user}]}],
                        "generationConfig": {"responseMimeType": "application/json", "temperature": 0}}, "Gemini")
        return out["candidates"][0]["content"]["parts"][0]["text"]

    def call(system: str, user: str) -> str:
        if state["model"]:
            return generate(state["model"], system, user)
        last = None
        for m in candidates:
            try:
                text = generate(m, system, user)
                state["model"] = m
                call.model = m  # type: ignore[attr-defined]
                return text
            except LLMHTTPError as e:
                if e.status != 404:
                    raise
                last = e
        if chosen:  # the user named a model and it doesn't exist: say so, list real ones
            ids = gemini_models(key)
            raise LLMHTTPError("Gemini", 404, f"model '{chosen}' not found. Available: {', '.join(ids[:12])}")
        m = _pick_gemini(gemini_models(key))
        if not m:
            raise last or LLMHTTPError("Gemini", 404, "no usable Flash model for this key")
        state["model"] = m
        call.model = m  # type: ignore[attr-defined]
        return generate(m, system, user)
    call.model = chosen or GEMINI_DEFAULTS[0]  # type: ignore[attr-defined]
    return call


def default_fn(model: str | None = None) -> LLMFn | None:
    if os.environ.get("GEMINI_API_KEY"):
        return gemini_fn(model)
    if os.environ.get("ANTHROPIC_API_KEY"):
        return anthropic_fn(model)
    return None


VALID_CATEGORIES = {"preference", "profile", "person", "project", "event", "health",
                    "money", "religion", "other"}
CATEGORY_ALIASES = {"finance": "money", "finances": "money", "financial": "money", "medical": "health",
                    "family": "person", "people": "person", "work": "project", "goal": "project",
                    "location": "profile", "style": "preference", "faith": "religion"}
_BOOL_FIELDS = ("sensitive", "always_on", "explicit_consent", "about_child", "about_user")


class ExtractionError(ValueError):
    pass


def _parse(raw: str) -> dict:
    """Pull the JSON object out of a model reply: strips ```json fences and prose,
    and accepts a bare list of ops."""
    raw = re.sub(r"```(?:json)?", "", raw).strip()
    patterns = [r"\{.*\}", r"\[.*\]"]
    if "[" in raw and ("{" not in raw or raw.index("[") < raw.index("{")):
        patterns.reverse()  # a bare list of ops
    for pattern in patterns:
        m = re.search(pattern, raw, re.S)
        if not m:
            continue
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            # common slip: trailing commas
            try:
                data = json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
            except json.JSONDecodeError:
                continue
        return {"ops": data} if isinstance(data, list) else data
    raise ExtractionError(f"no valid JSON in model output: {raw[:200]!r}")


def _as_bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in {"true", "yes", "1"}
    return bool(v)


def _slug(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_")[:48]


def normalise_op(o: dict, existing_keys: set[str]) -> MemoryOp | None:
    """Validate one op from the model; return None if it is unusable."""
    if not isinstance(o, dict):
        return None
    op = str(o.get("op", "")).lower().strip()
    key = _slug(o.get("key", ""))
    if op not in ("add", "update", "delete") or not key:
        return None
    text = str(o.get("text") or "").strip()[:300]
    if op != "delete" and not text:
        return None
    if op == "add" and key in existing_keys:
        op = "update"
    if op == "update" and key not in existing_keys:
        op = "add"
    cat = str(o.get("category") or "other").lower().strip()
    cat = CATEGORY_ALIASES.get(cat, cat)
    if cat not in VALID_CATEGORIES:
        cat = "other"
    kws = o.get("keywords") or []
    if isinstance(kws, str):
        kws = re.split(r"[,;]\s*|\s+", kws)
    kws = [str(k).lower().strip() for k in kws if str(k).strip()][:15]
    exp = o.get("expires_at")
    try:
        exp = date.fromisoformat(str(exp)[:10]).isoformat() if exp else None
    except ValueError:
        exp = None
    bools = {f: _as_bool(o[f]) for f in _BOOL_FIELDS if f in o and o[f] is not None}
    bools.setdefault("about_user", True)
    return MemoryOp(op=op, key=key, text=text, category=cat, keywords=kws, expires_at=exp,
                    reason=str(o.get("reason") or "")[:200], **bools)


class LLMExtractor:
    """One model call per finished chat, hardened:
    - retries once with a "fix your JSON" nudge if the reply can't be parsed,
    - validates and normalises every op (keys, categories, booleans, dates),
    - maps deletes that name a key we don't have onto the closest stored memory,
    - adds code-side opt-out / other-speaker checks so the model can't miss them,
    - falls back to the offline rule extractor if the model fails completely.
    """
    name = "llm"

    def __init__(self, fn: LLMFn, fallback=None, retries: int = 1, rate_retries: int = 5,
                 sleep: float = 0.0, max_wait: float = 90.0, sleeper: Callable[[float], None] = time.sleep):
        self.fn = fn
        self.retries = retries  # extra tries when the reply isn't valid JSON
        self.rate_retries = rate_retries  # extra tries on 429 / 5xx
        self.sleep = sleep  # minimum seconds between API calls (pacing for free tiers)
        self.max_wait = max_wait
        self._sleeper = sleeper
        self._last_call = 0.0
        self.waited = 0.0  # total seconds spent waiting (reported by the CLI)
        self.fallbacks = 0  # chats handled by the rule extractor instead
        if fallback is None:
            from .rules import RuleExtractor
            fallback = RuleExtractor()
        self.fallback = fallback
        self.last_error: str | None = None
        self.disabled = False  # set after a fatal API error (bad key/model): stop calling the API

    def build_prompt(self, conv: Conversation, existing: list[Memory]) -> str:
        mems = [{"key": m.key, "text": m.text, "category": m.category} for m in existing]
        lines = [f"{m.role.upper()}: {m.content}" for m in conv.messages]
        return (f"Conversation date: {conv.started_at}\n"
                f"CURRENT MEMORIES: {json.dumps(mems, ensure_ascii=False)}\n\n"
                "CONVERSATION:\n" + "\n".join(lines))

    def _call(self, conv: Conversation, existing: list[Memory]) -> dict:
        prompt = self.build_prompt(conv, existing)
        err = None
        for attempt in range(self.retries + 1):
            if attempt:
                prompt += f"\n\nYour previous reply was not valid JSON ({err}). Reply with ONLY the JSON object."
            try:
                return _parse(self._paced_call(SYSTEM, prompt))
            except ExtractionError as e:
                err = str(e)[:120]
        raise ExtractionError(err or "unknown")

    def _wait(self, seconds: float) -> None:
        if seconds > 0:
            self.waited += seconds
            self._sleeper(seconds)

    def _paced_call(self, system: str, prompt: str) -> str:
        """Call the model, keeping --sleep spacing and retrying rate limits / server errors.
        Waits as long as the API asks (capped), else backs off 2, 4, 8, 16, 32 s."""
        for attempt in range(self.rate_retries + 1):
            gap = self.sleep - (time.monotonic() - self._last_call)
            self._wait(gap if self._last_call else 0)
            self._last_call = time.monotonic()
            try:
                return self.fn(system, prompt)
            except LLMHTTPError as e:
                if not e.retryable or attempt == self.rate_retries:
                    raise
                delay = min(e.retry_delay if e.retry_delay is not None else 2 ** (attempt + 1), self.max_wait)
                print(f"[memory] {e} -> waiting {delay:.0f}s, retry {attempt + 1}/{self.rate_retries}",
                      file=sys.stderr)
                self._wait(delay + 0.5)
        raise RuntimeError("unreachable")

    def extract(self, conv: Conversation, existing: list[Memory]) -> ExtractionResult:
        if self.disabled:
            self.fallbacks += 1
            return self.fallback.extract(conv, existing)
        try:
            data = self._call(conv, existing)
        except Exception as e:  # API error, network error, bad JSON twice, ...
            self.last_error = str(e) if isinstance(e, LLMHTTPError) else f"{type(e).__name__}: {e}"
            if isinstance(e, LLMHTTPError) and e.fatal:
                self.disabled = True
            hint = " (daily quota used up; LLM off for this run)" if getattr(e, "daily_quota", False) else ""
            print(f"[memory] LLM extraction failed, using offline rules instead. {self.last_error}{hint}",
                  file=sys.stderr)
            self.fallbacks += 1
            return self.fallback.extract(conv, existing)
        self.last_error = None
        return self.interpret(data, conv, existing)

    def interpret(self, data: dict, conv: Conversation, existing: list[Memory]) -> ExtractionResult:
        """Validate a parsed model reply and add the code-side checks."""
        from ..forget import match
        from .rules import NOT_OWNER, OPT_OUT
        keys = {m.key for m in existing}
        ops: list[MemoryOp] = []
        for raw in data.get("ops", []) or []:
            op = normalise_op(raw, keys)
            if not op:
                continue
            if op.op == "delete" and op.key not in keys:
                ck = canonical_key(op.key)
                if ck in keys:
                    op.key = ck
                else:
                    # Map by the key's words and the op's text only. Not the model's free-text
                    # "reason": its words ("user", "work", "wants") matched unrelated memories.
                    hits = match(existing, f"{op.key.replace('_', ' ')} {op.text}")
                    ops.extend(MemoryOp("delete", h.key, reason=op.reason) for h in hits if len(hits) <= 2)
                    continue
            ops.append(op)
        user_text = "\n".join(m.content for m in conv.messages if m.role == "user")
        # Backstop for the fact models most often fold into another memory: a move.
        # If the user said they moved/live somewhere and the model wrote no home_city, use the rules' one.
        if not any(canonical_key(o.key) == "home_city" for o in ops):
            ops.extend(o for o in self.fallback.extract(conv, existing).ops
                       if o.key == "home_city" and o.op != "delete")
        return ExtractionResult(
            ops=ops,
            opt_out=_as_bool(data.get("opt_out", False)) or bool(OPT_OUT.search(user_text)),
            speaker_is_owner=_as_bool(data.get("speaker_is_owner", True)) and not NOT_OWNER.search(user_text),
        )
