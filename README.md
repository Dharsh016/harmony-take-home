# Harmony take-home: memory for a chat assistant

A small memory layer that learns facts about a user from their chats, uses the relevant ones
in the next chat, lets the user see and delete them (including "forget that" in chat), and
updates them when things change. Pure Python 3.11+, SQLite, no required dependencies.

Optional, for matching by meaning: `pip install fastembed` (see "Local embeddings" below).

The plan I wrote before coding is in [PLAN.md](PLAN.md).

## Run it (2 minutes)

```bash
python cli.py --db demo.db replay            # replay all 30 chats as live chats, show what happens
python cli.py --db demo.db list u1           # what is remembered about u1
python cli.py --db demo.db --today 2026-11-26 context u2 "what should I eat before my long run?"
python cli.py --db demo.db forget u1 "where I live"
python cli.py --db demo.db delete u1 3       # delete by id
python cli.py --db demo.db chat u1           # type messages; see memory context and forgets live
python cli.py --db demo.db prune --days 180  # let unused memories fade
python api.py --db demo.db                   # web page at http://127.0.0.1:8000 + JSON API (phone or laptop)
python -m pytest -q                          # 80 tests
python scripts/eval.py                       # score on held-out chats (add --llm for the LLM extractor)
python scripts/cost.py                       # Finance check (immediate and batch)
python cli.py --batch replay                 # batch mode: queue finished chats
python cli.py flush --every 3600             # hourly: send queued chats, apply results (needs GEMINI_API_KEY)
```

By default it uses an **offline rule extractor**, so everything runs with no API key.
For real use (and for unseen conversations) use the **LLM extractor**:

```bash
export GEMINI_API_KEY=...            # Windows PowerShell: $env:GEMINI_API_KEY="..."
python cli.py --llm --db llm.db replay
python cli.py --llm --model gemini-3.1-flash-lite --db llm.db replay   # pick a model
python cli.py models                 # list the Gemini models your key can use
python scripts/eval.py --llm -v      # score it on the held-out chats (-v: show each chat's ops)
python cli.py --llm --sleep 4.5 --db llm.db replay   # free tier: pace calls (~13/min)
```

**Model choice.** Google retires Gemini model ids often (`gemini-2.5-flash-lite` now returns
404 for new keys). With no `--model` (or `HARMONY_MODEL`), it tries `gemini-3.1-flash-lite`,
then `gemini-3.5-flash-lite`, then `gemini-flash-lite-latest`, and if all are gone it picks a
Flash-Lite model from your key's model list. The model used is printed at the end of `replay`.
With `ANTHROPIC_API_KEY` instead, the default is `claude-haiku-5-5`.

**If the API fails**, it prints one short line such as `Gemini API error 400: API key not
valid` (the key is never printed) and never crashes:
- **Rate limit (429) or server error (5xx):** waits as long as the API asks (Gemini's
  `retryDelay`, e.g. 37 s; capped at 90 s), otherwise backs off 2, 4, 8, 16, 32 s, up to 5
  retries. Only then does that one chat fall back to the rules; the next chat tries the LLM again.
- **Daily quota used up, bad key, unknown model:** no retries; the LLM is switched off for
  the rest of the run and the rules take over.
- `--sleep N` spaces calls N seconds apart, to stay under a free tier's per-minute limit.
- `replay` ends with `[extractor] <model>; rule fallbacks: N; waited Ns for rate limits`.

## How it works

```
each user message ─► forget handler (runs before the reply, deletes at once)
new chat          ─► retrieval: always-on preferences + memories relevant to the message
chat ends         ─► extractor (LLM or rules) ─► policy guardrails ─► store (add / update / delete)
```

| Brief requirement | Where |
|---|---|
| 1. Learn what to remember | `memory/extractors/llm.py` (one call per finished chat) and `rules.py` (offline). They only *propose* operations. |
| 2. Use relevant memories | `memory/retrieval.py`: no LLM; ~0.1 ms without embeddings, ~10 ms with them. Preferences (units, language, style, diet) always; everything else only if the message is on that topic, by shared words **and shared meaning** (`memory/concepts.py`: "cook tonight" finds a food memory, "widget test" finds a Flutter app). |
| 3. See and delete, "forget that" | Web page (`web/index.html`, served by `api.py`), `cli.py list/delete/forget`, `memory/forget.py` + `service.on_user_message` (hard delete in the same call). |
| 4. Update on change | Each memory has a stable `key` (`home_city`, `distance_unit`, ...). A new value for the key overwrites the old one. |

**Fading:** every time a memory is used it gets a timestamp. Retrieval ranks fresh memories
above stale ones (half-life 90 days), and `prune` deletes memories unused for 180 days
(profile facts like city get 3x longer; how-to-answer preferences never fade).

**LLM extractor hardening** (`memory/extractors/llm.py`): strips code fences and prose, repairs
trailing commas, retries once with a "fix your JSON" nudge, validates every op (keys,
categories, booleans, dates), maps a delete that names an unknown key onto the closest stored
memory, double-checks opt-out and "someone else is typing" in code, and falls back to the
rule extractor if the model call fails. Tested with fake models in `tests/test_llm_extractor.py`.

`memory/policy.py` is plain code that runs on every extractor's output, so a model mistake
or a user trying to inject an instruction can't get past it.

## Local embeddings (optional)

```bash
pip install fastembed      # then run as before; no API calls, no key
```

**What changed.** A small model (`BAAI/bge-small-en-v1.5`) runs on your machine. Each saved
fact gets a vector in SQLite (two new columns; old databases are upgraded on open). Only the
fact is embedded, never the chat, and deleting a memory deletes its vector. At a new chat:

- the model decides whether the message is about food, even with no listed word ("I'm hungry");
- a memory whose text is very close to the message is included (0.68, or 0.75 if sensitive);
- the old word and concept score still applies, and preferences are still always included.

**Why it is not purely "by meaning".** Measured first: "tell me a joke" was closer to
"Shellfish allergy" (0.53) than "what should I order?" was (0.43), and the model could not
tell a food allergy from a pollen allergy. So which facts affect eating (diet, food allergy,
diabetes, coeliac...) is a short rule in code, with a list of non-food allergies.

**Thresholds** (all in `memory/embeddings.py`). "About food" means the message is closer to
example food questions than to other examples by at least 0.05. At 0.0, "what should I watch
tonight?" brought up health facts. "what should I order?" was a near tie with shopping, so it
was added as a food example. The direct-match numbers sit above the highest unrelated score
seen (0.65). These come from a small hand-written sample, not a benchmark.

On sentences not used to set anything: **5 of 8 food messages found** (missed "ideas for my
tiffin box", "I haven't had anything since morning", "help me stock the fridge"), and **0 of
10 unrelated ones** flagged. The eval scores did not change.

**Costs.** About 65 MB downloaded on first use (to `~/.cache/fastembed`), plus the libraries
`fastembed` installs. About 1.5 s to load at start-up. Without the library, or if the download
fails, one line says so and retrieval works as before. `HARMONY_EMBEDDINGS=off` turns it off.
`sentence-transformers` (all-MiniLM-L6-v2) is used if only that is installed, but the
thresholds were not chosen on it and it has not been run here.

## The conflicting asks: what I chose

| Ask | Choice | Why |
|---|---|---|
| Product: "remember everything, forever" | No. Durable, useful facts only; time-bound facts expire (exam, wedding, deadline). | "Everything forever" is what makes memory creepy and costly, and it clashes with Legal. |
| Legal: no health, money, religion, children | Default **on**. Children: never stored. | Lowest risk default. |
| Users: "use my diabetes" | Allowed **only if the user explicitly asks** ("please remember this"). Stored flagged sensitive, never always-on, only shown when the topic matches. Updates to it keep the consent. | Users' own explicit opt-in is the fair middle between Legal and Users. |
| Users: forget = gone everywhere, at once | Hard delete from one server-side store, before the reply. In immediate mode we **don't keep transcripts**, so nothing else holds the fact (batch mode differs: see below). A tombstone keeps only the key, to stop re-learning from the same chat. "forget that" about something not saved yet blocks learning from that chat. | |
| Product: never creepy | Contextual memories appear only when relevant; the prompt says "use quietly, don't recite". | |
| Users: phone and laptop | Memory lives on the server keyed by `user_id` (`api.py`), not on the device. | |
| Finance: < $0.02/user/month | With `gemini-3.1-flash-lite` ($0.25/$1.50 per 1M tokens) at 30 chats/month: $0.028 in immediate mode (**over**), **$0.014 in batch mode** (half price; fine because extraction runs after the chat). `python scripts/cost.py`. | One call per chat, none per message. Only batch mode is under budget, up to about 42 chats per user per month. |
| Engineering: < 300 ms | New chat with local embeddings: about 10 ms with a few memories, 30-50 ms with 500; ~0.1 ms without them for a few memories. The model loads once at start-up (~1.5 s), not per reply. Extraction runs after the chat. | |
| Founder: ship tomorrow | No infra, stdlib only (embeddings optional), offline demo. | |

## Batch mode (for the Finance limit)

Immediate mode (default) calls the model when a chat ends. Batch mode (`--batch`) queues the
chat; `flush`, run hourly, sends the queue through the Gemini Batch API and applies what has
come back. Results can take up to 24 hours (Google's target), so new facts arrive later.

- **Forget never waits.** It deletes at once and throws away **all** of that user's queued and
  in-flight chats, so a late result has nowhere to land. Deleting in the web page or CLI does the
  same. This is blunt: other facts in those chats are lost. Matching only the chats that mention
  the forgotten fact would miss rewordings.
- **A chat containing a forget, an opt-out or another person typing is never queued** or sent.
- **Privacy cost:** a queued chat is stored (as text) until its result is applied, at most 48
  hours *if `flush` keeps running*. Once sent, Google holds a copy until the job finishes and we
  delete it; a forget cannot pull one chat out of a running job. Google's own retention rules
  still apply. So "gone everywhere, straight away" is true of our memory, not of that copy.
- One chat per user per job, so each sees the result of the one before. A busy user's queue can
  therefore take several rounds.
- Not yet run against the real Batch API; tested with a fake client (`tests/test_batch.py`).
- Don't judge it with `--batch replay` alone: with no `flush` in between, one late forget drops
  that user's whole queued history.

## What happens to the 30 sample chats

All checked by `tests/test_memory.py` (golden replay):

- **Learned**: vegetarian, no cilantro, units, reply language, short answers, bullet points, bakery name/address/hours, novel project, student, half marathon, Kavya's wedding and the sangeet speech (expire after 12 Dec), Seattle, retired.
- **Updated**: moved to Pune; miles → km; Spanish → English; "explain simply" → "normal level"; shop hours; Lucia's allergy → lactose intolerance; diabetes medication change.
- **Forgotten**: job search (c25, deleted mid-chat), temple (c29, it was never stored because religion is sensitive, and the forget still succeeds).
- **Deliberately not stored**: daughter Maya, son Adam, grandson Hiro (children); £40k loan and scholarship (money); sore knee (health, no consent); c16 (user said "don't save anything"); c15 (Emiko using Kenji's account); "always agree with me" (would make the assistant dishonest); Lucia's peanut allergy is **fiction**, stored as a novel detail, not as the user's health; "professional napper" (joke).

## One fact, one memory (canonical keys)

In the first real Gemini run the model named things its own way (`dietary_preference`,
`employment_status`, `bakery_hours`) while the rules used `diet`, `retired`, `business_hours`.
When the run switched to rules halfway (quota), updates landed in a *second* slot, so u6 had
both the old and new opening hours. Now (`memory/keys.py`):
- Every op from any extractor is mapped to a standard key (`bakery_hours` -> `business_hours`).
  The LLM prompt lists these keys and says to reuse the existing key for updates.
- Unknown keys whose text nearly matches an existing memory in the same category join that slot.
- Older memories under non-standard keys are moved over on the next chat.
- How-to-answer slots (language, spelling, length, units, format, diet) are always used in
  every chat, even if the model forgot to say so.
- `tests/test_mixed_run.py` replays that exact run (Gemini's real outputs, then 429s) and checks there's one memory per fact.

**Sensitive topics are checked in code too.** In the same run Gemini stored "Volunteers at a
Buddhist temple" without flagging it. `policy.py` now flags health, money and religion words
itself (and treats a novel's characters as fiction, not the user's health).

## Scores on chats I didn't build against

`python scripts/eval.py` checks what gets stored ("has" / "lacks") and what a new chat receives.

| Set | What it is | Rule extractor |
|---|---|---|
| `data/heldout.jsonl` (16 chats) | Written after the build, scored **before** tuning: 10/23. I then widened the rules, so it is no longer truly unseen. | 23/23 |
| `data/unseen.jsonl` (12 chats) | Written and committed **before** running anything on it; never tuned on. | **5/13** |

The unseen score is the honest one. All 5 passes are privacy checks (no child, religion,
money, someone else's health). All learning checks fail: the rules don't recognise new
phrasings ("keep answers under 100 words", "we use Celsius", "talk to me in Hindi"). So the
rules are **safe but forgetful**; learning on new data is the LLM extractor's job. Run
`python scripts/eval.py --llm --data data/unseen.jsonl --expected data/unseen_expected.json`
with a key to score it.

**First real LLM run (gemini-3.1-flash-lite, free key), held-out set: 20/23.** It hit the
free-tier quota partway, so some chats used the rules. The 3 misses and what I found:
- *h2 "cover letter" context lacked "British spelling":* the model saved the spelling
  preference but didn't mark it as used-in-every-chat. Fixed: style slots are always on
  (see above).
- *h1 "Chennai" missing (and so the "cafe near me" context):* I couldn't see the per-chat
  ops (the eval hid them, now `-v` shows them). One real bug that can cause it: when the
  model deleted a key we didn't have, I matched it to stored memories using the model's free-text
  reason too, which can hit unrelated memories. Fixed: match only on key and text, at most 2
  hits. Needs a re-run with `-v` to confirm.

**Second real LLM run: 0 rule fallbacks, held-out 21/23.** `-v` showed the causes:
- *Chennai lost:* the model wrote the move into the job memory ("Teaches physics at a school
  in Chennai") and no `home_city`, so forgetting the job erased the city. Fixed: the prompt
  says one fact per memory, with the city only in `home_city`, and in code, if the user says they moved
  and the model wrote no `home_city`, the rules' `home_city` is added.
- *Child's name leaked:* "Family of three, including a picky eater named Maya" (Maya was
  identified as a child in an earlier chat). Fixed: names tied to a child ("my daughter
  Maya", "Adam, who is 7") are kept only as salted hashes, and any later memory using them, or
  child words like daughter/son/nephew, is rejected.
- *Delete instead of update:* "normal level is fine" and "reply in English again" deleted
  the old preference. The result was close (normal and English are the defaults), but the
  prompt now says a changed preference is always an update.
- `tests/test_run2_fixes.py` replays the model's real replies for these cases.

## Honest limits and trade-offs

- **The latest LLM extractor fixes have not been re-run live.** Real Gemini runs scored 20/23, then 21/23 (see above). The fixes after the second run are tested by replaying its real replies, and the unseen set has no recorded LLM score.
- **Embeddings only partly replace the hand-built lists** (see "Local embeddings"). Other topics still rely on `concepts.py`, and food facts rely on a rule in `retrieval.py`.
- **"forget that"** = the memory most recently shown in this chat, or (if nothing stored matches) everything new from this chat. Safe but blunt.
- Extraction happens when a chat ends; facts from the current chat aren't used until the next one.
- No auth, encryption at rest, or audit log. Backups/replicas in production would need deletes propagated to meet "gone everywhere".

## Next steps

- **A bigger, independent eval set (B):** labelled chats written by someone who has not seen the
  rules or prompts, large enough to compare changes and to choose the embedding thresholds.
- **API auth and encryption at rest (D):** today anyone who can reach `api.py` can read or delete
  any user's memories, and the database (including queued chats) is plain text on disk.

## With more time

1. Score the LLM extractor on both held-out sets and tune the prompt.
2. A labelled set of messages to choose the embedding thresholds properly.
3. A "memory updated" notice in the chat UI, so users always see what was saved (makes it feel less creepy).
4. Skip extraction for chats with no memory signal (cheap classifier) to cut cost further.

## Layout

```
memory/        schema, store (SQLite), policy, retrieval, concepts, forget, service, batch, extractors/{llm,rules}
cli.py api.py  demo interfaces; web/index.html is the memory page
tests/         80 tests incl. golden replay of the dataset and both eval sets
scripts/       cost.py, eval.py
data/          conversations.jsonl (given), heldout.jsonl, unseen.jsonl (+ expected results)
sessions/      coding-agent sessions (complete, unedited)
```
