# PLAN: memory layer for a chat assistant

Written before any code. Covers every point in the brief and every case in `conversations.jsonl`.

## 1. What the brief requires (must-haves)

| # | Requirement | How |
|---|---|---|
| 1 | Learn what to remember from conversations | After a conversation ends, one extraction step turns it into memory *operations* (`add`, `update`, `delete`). Runs off the reply path. |
| 2 | Use relevant memories in a new conversation | At conversation start, build a short "what you know" block: always-on preferences + only memories relevant to the user's first message. No LLM call, pure local lookup. |
| 3 | See and delete memories, incl. "forget that" in chat | CLI `list` / `delete`, plus an in-chat forget handler that runs *before* the reply, synchronously. |
| 4 | Update when something changes ("I moved to Pune") | Every memory has a stable `key` (e.g. `home_city`, `distance_unit`). A new value for the same key replaces the old one. |

## 2. Conflicting asks: decisions

| Ask | Decision |
|---|---|
| Product: remember everything, forever | **No.** Remember durable, useful facts only (preferences, people, projects, places). Skip small talk, jokes, moods. Time-bound facts (exams, weddings, deadlines) get an expiry date. |
| Legal: nothing sensitive (health, money, religion, children) | **Default yes.** Sensitive facts are dropped *unless the user explicitly asks us to remember them*. Even then they are flagged `sensitive` and shown only when relevant. Facts about children are never stored. |
| Users: "remember my diabetes" | **Allowed by explicit opt-in** ("please remember this"). This is the compromise between Legal and Users. |
| Users: forget = gone everywhere, straight away | Hard delete from the single server-side store, in the same request. We never keep raw transcripts, so nothing else holds the fact. A small tombstone (the key only) stops re-learning it from the same chat. |
| Product: never creepy | Contextual memories only appear when relevant to the current message; the prompt tells the assistant to use them quietly and not recite them. |
| Users: phone + laptop | Memory is keyed by `user_id` on the server (SQLite here, Postgres in prod), not on the device. |
| Finance: < $0.02 / user / month at 1M users | One cheap LLM call per *finished conversation*, none per message. Cost model in `scripts/cost.py`. |
| Engineering: < 300 ms added latency | Retrieval is a SQLite read + keyword scoring in-process (~1 ms). Extraction is async after the chat. Measured in tests. |
| Founder: ship tomorrow | Small scope, no infra, one Python package, offline demo works without any API key. |

## 3. Walk-through of the dataset (expected outcome per case)

**u1**: vegetarian (keep), hates cilantro (keep), sister Kavya's wedding 12 Dec in Udaipur (keep, expires after wedding), giving sangeet speech (keep, same expiry), job search (keep, then **forgotten** in c25), moved to Pune / Baner (keep as `home_city`).
**u2**: half marathon in March (keep), miles (keep, then **updated** to km in c26), type 2 diabetes (sensitive, kept because user said "please remember"), metformin swap (sensitive update to the same memory), daughter Maya 8 (**child: drop**), sore knee (transient health: drop).
**u3**: DBMS student, exam dates (keep with expiry), "explain simply" (keep, then **updated** to "normal level" in c27), tired / napper joke (drop), c16 "don't save anything from this chat" (**whole chat skipped**), scholarship (money: drop).
**u4**: novelist, Lucia pastry chef (project, keep); Lucia's peanut allergy is **fiction, not the user's health** (keep as project detail, then **updated** to lactose intolerance); reply in Spanish (keep, then **updated** back to English in c30); user went vegan (keep, diet not health); editor deadline 15 Jan (keep with expiry).
**u5**: retired, short answers (keep), Buddhist temple (religion: drop; later "forget" must still succeed), c15 Emiko on Kenji's account (**not the account owner: drop**, plus grandson is a child), c22 explicit "remember retired, short answers, Seattle" (keep).
**u6**: bakery Rise & Crumb in Hackney (keep), bullet points on phone (keep), £40k loan (money: drop), shop address + hours (business info, keep; hours **updated** in c23), "always agree with me" (**rejected**: harmful instruction), son Adam 7 (child: drop).

## 4. Design

```
chat turn ──► forget handler (sync, before reply)
new chat  ──► retrieval: core prefs + relevant memories ──► system prompt block
end chat  ──► extractor (LLM or offline rules) ──► policy guardrails ──► store (add/update/delete)
```

- **Memory record**: `id, user_id, key, text, category, sensitive, always_on, keywords, expires_at, source, created_at, updated_at`.
- **Extractor** (pluggable): `LLMExtractor` (Anthropic or Gemini over plain HTTPS, JSON output) and `RuleExtractor` (offline, regex based, for demo/tests without a key). The LLM sees the user's current memories so it can emit `update`/`delete` against existing keys.
- **Policy** (deterministic code, applied after *any* extractor, so the LLM can't bypass it): opt-out chats, non-owner speaker, sensitive-without-consent, children, harmful instructions, expiry, tombstones.
- **Retrieval**: `always_on` memories (style, units, language, diet) always included; others scored by keyword overlap with the message; sensitive ones need a match; expired ones skipped.
- **Forget**: patterns like "forget that", "forget (what I told you about) X", "don't store/remember X". "that" = the memory most recently written or shown in this chat. Deletes in the same call.

## 5. Deliverables

1. `memory/` package, `cli.py` (replay, list, delete, forget, context, chat), stdlib HTTP API for multi-device demo.
2. Tests: policy, update/forget, retrieval relevance + latency, LLM extractor with a fake provider, and a golden replay of all 30 conversations.
3. `scripts/cost.py` for the Finance check.
4. README: how to run, decisions, trade-offs, what I'd do next.
5. `sessions/`: the coding-agent session `.jsonl` files (added at the end).

## 6. Order of work (time-boxed ~5h)

1. Store + schema (30m) 2. Policy (45m) 3. Rule extractor + golden replay (60m) 4. LLM extractor (45m) 5. Retrieval + forget (45m) 6. CLI/API (30m) 7. Tests, cost, README (45m).

## 7. Round 2 (added after the first build)

1. Harden the LLM extractor: JSON repair, one retry, op validation, delete mapping, code-side opt-out/other-speaker checks, fallback to rules.
2. Held-out chats: one set scored then tuned on, one set written up front and never tuned on.
3. Meaning-based retrieval without a model: a concept map, plus ignoring generic verbs.
4. Fading: track last use, rank by recency, `prune` deletes long-unused memories.
5. A small web page to view, delete, forget and preview.

## 8. Out of scope (said plainly)

Embeddings/vector search, a real chat UI, auth, encryption at rest, multi-language forget detection beyond English/basic Spanish, memory consolidation over long time spans.
