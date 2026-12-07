# Interview guide: Harmony memory layer

This guide uses simple words and short sentences. Read it once tonight. Then do the demo
(part 5) two or three times so it feels easy.

---

## 1. The problem, in plain words

Harmony has a chat assistant. When a chat ends, the assistant forgets everything.
So users repeat themselves every time ("I'm vegetarian", "use miles", "I moved to Pune").

**The task:** build a *memory layer*. It is a piece that sits next to the chat assistant and:

1. **Learns** what to remember about a user from their chats.
2. **Uses** the right memories when the same user starts a new chat.
3. **Lets the user see and delete** memories, also by saying "forget that" in chat.
4. **Updates** a memory when something changes ("I moved to Pune").

They gave us `conversations.jsonl`: 30 chats from 6 made-up users, in time order.
They will also test it on chats we have not seen.

### The conflicting asks, and what I chose

Different people asked for different things. Some clash. I had to choose.

| Who asked | What they wanted | What I did | Why |
|---|---|---|---|
| Product | Remember everything, forever | **No.** Only useful, lasting facts. Dated facts (exam, wedding) expire. Unused memories fade. | "Everything forever" is creepy, costs more, and clashes with Legal. |
| Legal | Never store health, money, religion, children | **Yes by default.** Children: never. | Safest default. |
| Users | "Remember my diabetes" | Allowed **only if the user clearly asks** ("please remember this"). Marked sensitive. Shown only when the topic fits. | A fair middle between Legal and Users. |
| Users | "Forget" means gone everywhere, now | Deleted from the one database **before** the reply. Immediate mode never saves raw chats. Batch mode holds waiting chats, and a forget throws them away. | In batch mode, Google may still hold a sent copy until the job ends. |
| Product | Never creepy | Memories show up only when the topic matches. The assistant is told not to recite them. | No "out of nowhere" moments. |
| Users | Works on phone and laptop | Memory lives on the server, by user id, not on the device. | Same memories on every device. |
| Finance | Under $0.02 per user per month | One cheap AI call per **finished chat**, not per message. Batch mode (built) brings it to ~$0.014. | `scripts/cost.py` shows the maths. |
| Engineering | Add under 300 ms | Picking memories uses no AI. It is a database read, a small local model and simple scoring: about 10 ms. Learning happens after the chat. | Well under the limit. |
| Founder | Ship tomorrow | Plain Python, SQLite. The local model is an optional install. Works offline with no API key. | Fast to run anywhere. |

**Be honest in the interview:** I built this with an AI coding assistant (Claude Code), as
the brief allowed. I made the choices above and checked the results. Real Gemini runs showed
problems, and we fixed them together.

---

## 2. How it works (the big picture)

```
   USER TYPES A MESSAGE
          |
          v
  [forget.py]  "forget ..."?  --yes-->  delete from database NOW (before the reply)
          |
          v
  NEW CHAT STARTS
          |
          v
  [retrieval.py + concepts.py]  pick memories:
        - always: how to answer (units, language, short answers, diet)
        - only if on-topic: everything else (city, job, health...)
          |
          v
  text block given to the assistant ("What you remember about this user...")

  CHAT ENDS
          |
          v
  [extractors/llm.py]  Gemini reads the chat and suggests: add / update / delete
      (or [extractors/rules.py] if there is no API key or Gemini fails)
          |
          v
  [keys.py]     put each fact in its one standard slot (no duplicates)
          |
          v
  [policy.py]   safety checks in code: children, sensitive, opt-out, other person typing
          |
          v
  [store.py]    save to SQLite database
```

**Key idea:** the AI only *suggests*. My code *decides*. So even if the AI makes a mistake,
the safety rules still hold.

---

## 3. Tour of every file and folder

### Top level

| File | What it is | Why it exists |
|---|---|---|
| `README.md` | Main document. How to run, design, results, limits. | First thing a reviewer reads. |
| `PLAN.md` | The plan I wrote **before** coding. Every case in the data, and what should happen. | Shows I planned first. |
| `INTERVIEW_GUIDE.md` | This file. | For you. |
| `cli.py` | Command line tool. Commands: `replay`, `list`, `delete`, `delete-all`, `forget`, `context`, `chat`, `prune`, `models`. | The main way to **demo** it. |
| `api.py` | A small web server (Python standard library only). Serves the web page and a JSON API. | Shows "works on phone and laptop": any device calls the same server. |
| `pytest.ini` | Tells pytest where the code is. | So `python -m pytest` works. |
| `.gitignore` | Files git should ignore (databases, caches, `.env`). | Keeps secrets and junk out of the repo. |

### `memory/` — the actual memory layer (the heart of the project)

| File | What it does | Connects to |
|---|---|---|
| `schema.py` | Defines the data shapes: `Conversation`, `Message`, `Memory` (one saved fact), `MemoryOp` (a suggested change), `ExtractionResult`. | Used by every other file. |
| `store.py` | The database (SQLite). Save, list, update, delete memories. Also: **tombstones** (stop re-learning a forgotten fact from the same chat), **blocked names** (children's names, stored only as scrambled hashes), and "last used" times for fading. | Called by `service.py`. |
| `service.py` | The **main entry point**. Three functions a chat app calls: `start_conversation` (get memories), `on_user_message` (handle "forget"), `end_conversation` (learn). Also `prune` (fading) and finding child names. | Ties everything together. |
| `extractors/llm.py` | Sends the finished chat to Gemini (or Claude) and gets back JSON: add/update/delete. Hardened: fixes broken JSON, retries, waits on rate limits (429), picks a working model, falls back to rules. | Used by `service.end_conversation`. |
| `extractors/rules.py` | Offline extractor using patterns (regex). No API key needed. Good for the demo and as a backup. Weak on new wording. | Backup for `llm.py`. |
| `policy.py` | **Safety rules in code.** Blocks: opt-out chats, someone else typing, children, harmful instructions ("always agree with me"), sensitive facts without permission. Also detects health/money/religion words itself. | Runs after any extractor. |
| `keys.py` | Standard slot names (`home_city`, `diet`, `reply_language`...). Maps the AI's names (`bakery_hours`) to the standard one (`business_hours`). One fact = one memory. | Runs before `policy.py`. |
| `retrieval.py` | Picks which memories go into a new chat. Always-on preferences, plus on-topic ones. Sensitive ones need a direct match. Expired ones skipped. Fresh ones ranked higher. | Called by `service.start_conversation`. |
| `embeddings.py` | Optional small model on your own machine (`pip install fastembed`). Spots food questions by meaning ("I'm hungry"). Thresholds live here. | Used by `store.py` and `retrieval.py`. |
| `batch.py` | Optional: queue finished chats and send them together at half price (`cli.py flush`). | Used by `cli.py`. |
| `concepts.py` | A small topic map ("cook", "dinner", "recipe" → food). Lets "what should I cook?" find a diet memory with no shared word. | Used by `retrieval.py`. |
| `forget.py` | Understands "forget that", "forget what I told you about X", "don't store that", and finds the matching memories. | Used by `service.on_user_message` and `rules.py`. |
| `text.py` | Small helpers: split text into words, simple stemming (lives → liv), read dates like "12 December". | Used everywhere. |

### `data/` — the data

| File | What it is |
|---|---|
| `conversations.jsonl` | The 30 chats Harmony gave us. |
| `heldout.jsonl` + `heldout_expected.json` | 16 new chats I wrote, plus what *should* be stored. I tuned the rules on these after seeing the results, so they are no longer "unseen". |
| `unseen.jsonl` + `unseen_expected.json` | 12 more chats written **before** running anything on them. Never tuned on. The honest test. |

### `scripts/`

| File | What it does |
|---|---|
| `eval.py` | Runs a set of chats and checks the expected results. Prints PASS/FAIL and a score. `--llm` uses Gemini. `-v` shows each chat. |
| `cost.py` | Works out cost per user per month from real prompt sizes. Shows both immediate and batch mode. |

### `tests/` — 80 automatic tests (`python -m pytest -q`)

| File | What it checks |
|---|---|
| `test_memory.py` | The 30 given chats give the right final memory. Updates, forgets, privacy, relevance, speed (<300 ms), fading. |
| `test_llm_extractor.py` | The Gemini part with **fake** models: broken JSON, retries, 429 waits, daily quota, model not found, key never printed. |
| `test_mixed_run.py` | Replays the first real Gemini run (real answers, then quota errors). Checks one memory per fact. |
| `test_run2_fixes.py` | Replays the second real Gemini run's mistakes (city inside job, child name). |
| `test_embeddings.py` | The local-model wiring with a **fake** model: food paraphrases, pollen, fallback, old databases, speed. |
| `test_batch.py` | Batch mode with a **fake** batch service, including forget before the batch finishes. |
| `test_eval_sets.py` | Held-out set must pass fully. Unseen set: privacy checks must always pass. |

### Other folders

| Folder | What it is |
|---|---|
| `web/index.html` | The memory page: see memories, delete one, delete all, forget by typing, preview what a new chat gets. |
| `sessions/` | The brief requires the AI coding sessions here. **You must add them** before submitting. |

---

## 4. Design choices, trade-offs and honest limits

**Choices**
- **AI suggests, code decides.** Safety never depends on the model being right.
- **No AI service when picking memories.** A small local model only: about 10 ms, free, nothing sent out.
- **Model for the question, rule for the risk.** The model spots food questions. A code rule says
  which facts matter for food, because the model could not tell shellfish from pollen allergy.
- **One AI call per finished chat.** Cheap, and it doesn't slow the reply.
- **Standard slots** (`home_city`, `diet`...). Updates replace old facts.
- **No raw chats saved in immediate mode.** Batch mode holds them only until processed.
- **Hard delete.** Not "hidden", really deleted.

**Honest limits (say these yourself, it looks good)**
- The offline rules are weak on new wording: **5/13** on the unseen set. All privacy checks pass, but they learn little. The Gemini version is the real one.
- Gemini runs scored **20/23**, then **21/23**. The last fixes are tested with Gemini's real
  answers, but not re-run live yet.
- The local model helps only partly. On new sentences it found 5 of 8 food questions and flagged
  0 of 10 others. Other topics still use the hand-made word map.
- Thresholds come from a small hand-written sample. "what should I order?" was added as an example.
- Cost of the model: about 65 MB download, about 1.5 s to load once.
- A non-food allergy not on the list (for example "perfume") would still show on food questions.
- "forget that" with no object means the last memory shown in this chat. It's simple but can be blunt.
- There's no login or encryption. A real product would add both.
- On cost, the newer Gemini model is $0.028 per user per month on the normal API, which is over budget. Batch mode brings it to $0.014. The price of that: chats wait on disk until
  processed, facts arrive later, and a forget throws away all of that user's waiting chats.
  Not yet run against the real Batch API.

**What I'd do next**
1. Choose the model thresholds on a larger labelled set, or try a better model.
2. Show a "Memory updated" note in the chat, so the user always sees what was saved.
3. Skip the AI call for chats with nothing to learn, to save cost.
4. Make a bigger unseen test set and track the score over time.

---

## 5. Live demo script (5–8 minutes, PowerShell)

**Before the interview (do this tonight):**
```powershell
cd "C:\Users\Dharsh\harmony-memory\harmony-memory"
python --version                      # needs 3.11 or newer
pip install pytest                    # only needed for the tests
pip install fastembed                 # optional: local model, ~65 MB on first run
python -m pytest -q                   # expect: 80 passed
Remove-Item demo.db -ErrorAction SilentlyContinue
python cli.py --db demo.db replay -q  # build the demo database (offline, 1 second)
```
Keep two PowerShell windows open in that folder. Keep `README.md` open in an editor.

### Step 1 — The problem (30 s)
**Say:** "The assistant forgets everything between chats. I built a memory layer that
learns, uses, forgets and updates facts, with safety rules in code."

### Step 2 — Replay the 30 chats (1–2 min)
```powershell
Remove-Item demo.db -ErrorAction SilentlyContinue
python cli.py --db demo.db replay
```
Scroll and point at these lines:
- **c01:** `+ add diet: Is vegetarian` → "It learned a preference."
- **c08:** `+ add health_diabetes ...` and `x add child: about a child (never stored)` →
  "Diabetes was saved because the user said 'please remember this'. The daughter was blocked."
- **c11:** `x add religion: sensitive without explicit consent` → "Religion was blocked by default."
- **c15:** `x ... speaker is not the account owner` → "His wife was typing, so nothing was saved."
- **c16:** `x ... user opted out` → "The user said don't save this chat."
- **c17:** `x ... less honest` → "We refuse 'always agree with me'."
- **c19:** `+ add home_city: Lives in Pune` → "Update when they move."
- **c25:** `forgot now: ['Looking for a new job...']` → "Deleted mid-chat, before the reply."
- **c26:** `+ update distance_unit: Uses kilometres` → "Miles became km. Same slot, not a duplicate."

### Step 3 — Relevant, not creepy (1 min)
```powershell
python cli.py --db demo.db --today 2026-11-26 context u2 "what should I eat before my long run?"
python cli.py --db demo.db --today 2026-11-26 context u2 "help me write a birthday card"
```
**Expect:** the first shows kilometres + diabetes + half marathon. The second shows **only**
kilometres.
**Say:** "Units are always used. Diabetes only appears when the topic is food or running.
This takes about 10 ms, with no call to any AI service."

### Step 4 — See and delete (1 min) — the web page
```powershell
python api.py --db demo.db
```
Open **http://127.0.0.1:8000** in the browser.
- Type `u1`, click **Show**. Point at the tags: "every chat", "when relevant", "until 2026-12-13".
- Click **Delete** on one memory. It disappears.
- In "Forget by saying it", type `where I live` and click **Forget**.
- In "Preview", type `any coworking spaces near me?` and click **Preview**.
**Say:** "Any phone or laptop calls this same server, so memories are the same everywhere."
Stop the server with **Ctrl+C**.

### Step 5 — "Forget that" in a live chat (1 min)
```powershell
python cli.py --db demo.db chat u9
```
Type:
```
I moved to Goa last month
forget that
```
then press **Enter** on an empty line.
**Expect:** `[learned] nothing`.
**Say:** "Because I said forget that, nothing from this chat is saved."
Run it again with only `I moved to Goa last month`, then an empty line.
**Expect:** `[learned] ['add home_city: Lives in Goa']`.

### Step 6 — The real AI version (1–2 min, optional)
```powershell
$env:GEMINI_API_KEY="YOUR-KEY"
Remove-Item llm.db -ErrorAction SilentlyContinue
python cli.py --llm --sleep 4.5 --db llm.db replay
```
**Say:** "Same flow, but Gemini does the learning. My code still makes the final decision.
Pacing keeps us inside the free tier."
It takes about 2–3 minutes. Start it, talk about part 4 while it runs, then show the final memory.

**If Gemini is rate-limited, slow, or offline:** don't panic. Say: "If the API fails it waits
and retries, then falls back to the offline rules. It never crashes." Press **Ctrl+C**, then
run the offline version (Step 2). You can also show the earlier Gemini output in the README.

### Step 7 — Tests and honesty (30 s)
```powershell
python -m pytest -q
python scripts/eval.py --data data/unseen.jsonl --expected data/unseen_expected.json
```
**Say:** "80 tests pass. On chats I never tuned on, the offline rules score 5 out of 13. Every
privacy check passes, but they don't learn new wording. That's why Gemini does the real
learning."

---

## 6. Likely questions and short answers

**Q: Why not just send all the old chats to the model every time?**
A: It's slow, it costs a lot, and it breaks "forget". Short saved facts are cheap and easy to delete.

**Q: Why not use the AI to pick memories at the start of a chat?**
A: It would add hundreds of milliseconds and cost money on every chat. A small local model plus scoring takes about 10 ms.

**Q: How do you stop the AI from storing sensitive things?**
A: The AI only suggests. `policy.py` checks every suggestion in code, and it looks for
health, money and religion words itself. In a real run Gemini forgot to flag a temple fact, and the code caught it.

**Q: How does "forget" work everywhere?**
A: There's one server-side database and no saved chat logs in immediate mode (batch mode throws away waiting chats on forget). The memory is deleted before the
reply. A tombstone stops the same chat re-adding it.

**Q: How do updates work?**
A: Every fact has a standard slot (`home_city`). A new value replaces the old one. `keys.py`
maps the AI's own names onto these slots.

**Q: What about children?**
A: Never stored. Words like daughter/son are blocked. Names seen as children are kept only as
scrambled hashes, so "picky eater named Maya" is blocked later too.

**Q: Biggest weakness?**
A: Matching by meaning is only partial: a small model, a word map and a food rule. And the offline rules don't generalise.

**Q: How would you scale to a million users?**
A: Swap SQLite for Postgres, keyed by user id. Run extraction from a queue after chats end,
using the Batch API. Retrieval stays in-process and cheap.

**Q: Did you use AI tools?**
A: Yes, Claude Code, as the brief allowed. I set the plan and the trade-offs, ran it with
real Gemini, found the problems, and directed the fixes. The sessions are in `sessions/`.

### Live-coding tasks they might ask (and where to change things)

| Task | Where | What to do |
|---|---|---|
| Add a new standard slot (e.g. `pronouns`) | `memory/keys.py` | Add `"pronouns": ["preferred_pronouns"]` to `CANONICAL`. Add it to `ALWAYS_ON` if it should be in every chat. |
| Add a new rule pattern (offline) | `memory/extractors/rules.py` | Copy a block such as "units" and add a `re.search(...)` + `add("key", "text", "preference", always_on=True)`. |
| New forget phrase (e.g. "erase X") | `memory/forget.py` | Add a regex to `_PATTERNS` with a `(?P<x>.+)` group. Add a case to `test_parse_forget` in `tests/test_memory.py`. |
| Change how long memories last | `memory/retrieval.py` (`HALF_LIFE_DAYS`) and `service.prune(max_idle_days=...)` | Change the numbers. |
| Change expiry of events | Where `expires_at` is set (`rules.py` `_expiry`, or the LLM prompt in `llm.py`) | e.g. keep 7 days after the date. |
| A new sensitive category (e.g. politics) | `memory/policy.py` `SENSITIVE_TEXT` | Add `"politics": r"vote|party|election"`. |
| Show more/fewer memories | `memory/retrieval.py` `MAX_CONTEXTUAL`, `MIN_SCORE` | Change the numbers. |
| New topic for matching | `memory/concepts.py` `CONCEPTS` | Add a list of words. |
| New API endpoint | `api.py` | Add a regex branch in `do_GET` / `do_POST`. |

After any change: `python -m pytest -q`.

---

## 7. If you get stuck (cheat sheet)

- **Where does it start?** `memory/service.py`: `start_conversation`, `on_user_message`, `end_conversation`.
- **Why was something not saved?** Run `replay` and read the `x` lines. They show the reason.
- **`python` not found?** Try `py` instead of `python`.
- **`No module named pytest`?** `pip install pytest`.
- **Web page won't open?** Is `python api.py` still running? Use http://127.0.0.1:8000. Port busy: `python api.py --port 8001`.
- **Old data shows up?** Delete the database: `Remove-Item demo.db`, then run `replay` again.
- **Gemini 429 / quota?** Add `--sleep 4.5`, or use offline mode (no `--llm`).
- **Gemini 404 (model gone)?** `python cli.py models`, then `--model <name>`.
- **Forgot a command?** `python cli.py -h`.
- **Lost?** Say: "AI suggests, code decides. Retrieval is fast and has no AI. Forget is a
  hard delete before the reply. Sensitive facts need consent, and children are never stored."
