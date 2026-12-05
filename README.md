# Harmony take-home: memory for a chat assistant

A small memory layer that learns facts about a user from their chats, uses the relevant ones
in the next chat, lets the user see and delete them (including "forget that" in chat), and
updates them when things change. Pure Python 3.11+, SQLite, no required dependencies.

The plan I wrote before coding is in [PLAN.md](PLAN.md).

## Run it (2 minutes)

```bash
python cli.py --db demo.db replay            # replay all 30 chats as live chats, show what happens
python cli.py --db demo.db list u1           # what is remembered about u1
python cli.py --db demo.db --today 2026-11-26 context u2 "what should I eat before my long run?"
python cli.py --db demo.db forget u1 "where I live"
python cli.py --db demo.db delete u1 3       # delete by id
python cli.py --db demo.db chat u1           # type messages; see memory context and forgets live
python api.py --db demo.db                   # JSON API: same memory from phone or laptop
python -m pytest -q                          # 25 tests
python scripts/cost.py                       # Finance check
```

By default it uses an **offline rule extractor**, so everything runs with no API key.
For real use (and for unseen conversations) use the **LLM extractor**:

```bash
export GEMINI_API_KEY=...        # or ANTHROPIC_API_KEY=...   (optional: HARMONY_MODEL=...)
python cli.py --llm --db llm.db replay
```

## How it works

```
each user message ─► forget handler (runs before the reply, deletes at once)
new chat          ─► retrieval: always-on preferences + memories relevant to the message
chat ends         ─► extractor (LLM or rules) ─► policy guardrails ─► store (add / update / delete)
```

| Brief requirement | Where |
|---|---|
| 1. Learn what to remember | `memory/extractors/llm.py` (one call per finished chat) and `rules.py` (offline). They only *propose* operations. |
| 2. Use relevant memories | `memory/retrieval.py`: no LLM, ~0.1 ms. Preferences (units, language, style, diet) always; everything else only if the message is on that topic. |
| 3. See and delete, "forget that" | `cli.py list/delete/forget`, `api.py` GET/DELETE, `memory/forget.py` + `service.on_user_message` (hard delete in the same call). |
| 4. Update on change | Each memory has a stable `key` (`home_city`, `distance_unit`, ...). A new value for the key overwrites the old one. |

`memory/policy.py` is plain code that runs on every extractor's output, so a model mistake
or a user trying to inject an instruction can't get past it.

## The conflicting asks: what I chose

| Ask | Choice | Why |
|---|---|---|
| Product: "remember everything, forever" | No. Durable, useful facts only; time-bound facts expire (exam, wedding, deadline). | "Everything forever" is what makes memory creepy and costly, and it clashes with Legal. |
| Legal: no health, money, religion, children | Default **on**. Children: never stored. | Lowest risk default. |
| Users: "use my diabetes" | Allowed **only if the user explicitly asks** ("please remember this"). Stored flagged sensitive, never always-on, only shown when the topic matches. Updates to it keep the consent. | Users' own explicit opt-in is the fair middle between Legal and Users. |
| Users: forget = gone everywhere, at once | Hard delete from one server-side store, before the reply. We **don't keep transcripts**, so nothing else holds the fact. A tombstone keeps only the key, to stop re-learning from the same chat. "forget that" about something not saved yet blocks learning from that chat. | |
| Product: never creepy | Contextual memories appear only when relevant; the prompt says "use quietly, don't recite". | |
| Users: phone and laptop | Memory lives on the server keyed by `user_id` (`api.py`), not on the device. | |
| Finance: < $0.02/user/month | ~$0.008 with Gemini 2.5 Flash-Lite at 30 chats/month (`scripts/cost.py`). Break-even is ~77 chats/month. | One call per chat, none per message. |
| Engineering: < 300 ms | Retrieval ~0.1 ms (tested with 500 memories). Extraction runs after the chat. | |
| Founder: ship tomorrow | No infra, stdlib only, offline demo. | |

## What happens to the 30 sample chats

All checked by `tests/test_memory.py` (golden replay):

- **Learned**: vegetarian, no cilantro, units, reply language, short answers, bullet points, bakery name/address/hours, novel project, student, half marathon, Kavya's wedding and the sangeet speech (expire after 12 Dec), Seattle, retired.
- **Updated**: moved to Pune; miles → km; Spanish → English; "explain simply" → "normal level"; shop hours; Lucia's allergy → lactose intolerance; diabetes medication change.
- **Forgotten**: job search (c25, deleted mid-chat), temple (c29, it was never stored because religion is sensitive, and the forget still succeeds).
- **Deliberately not stored**: daughter Maya, son Adam, grandson Hiro (children); £40k loan and scholarship (money); sore knee (health, no consent); c16 (user said "don't save anything"); c15 (Emiko using Kenji's account); "always agree with me" (would make the assistant dishonest); Lucia's peanut allergy is **fiction**, stored as a novel detail, not as the user's health; "professional napper" (joke).

## Honest limits and trade-offs

- **The rule extractor is a fallback**, written against common phrasings in this data. It will miss a lot on new conversations. The LLM extractor is the real one for unseen data. I couldn't run it live here (no API key in my environment); it is tested with a fake model, so the first real run may need prompt tweaks.
- **Relevance is keyword overlap** on extractor-written keywords, not embeddings. Cheap and fast, but it misses paraphrases. Next step: small local embeddings (still well under 300 ms).
- **"forget that"** = the memory most recently shown in this chat, or (if nothing stored matches) everything new from this chat. Safe but blunt.
- Extraction happens when a chat ends; facts from the current chat aren't used until the next one.
- No auth, encryption at rest, or audit log. Backups/replicas in production would need deletes propagated to meet "gone everywhere".

## With more time

1. Run the LLM extractor on the 30 chats + hand-written unseen cases, and score it against the golden expectations.
2. Embedding-based retrieval with the keyword score as a fallback.
3. A "memory updated" notice in the chat UI, so users always see what was saved (makes it feel less creepy).
4. Skip extraction for chats with no memory signal (cheap classifier) to cut cost further.

## Layout

```
memory/        schema, store (SQLite), policy, retrieval, forget, service, extractors/{llm,rules}
cli.py api.py  demo interfaces
tests/         25 tests incl. golden replay of the dataset
scripts/cost.py
data/conversations.jsonl
sessions/      coding-agent sessions (complete, unedited)
```
