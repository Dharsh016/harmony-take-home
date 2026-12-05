"""Finance check: memory cost per user per month.

Cost comes only from extraction (one LLM call per finished conversation). Retrieval and
forget run locally and cost ~nothing. Token counts are measured on the real prompt built
for conversations.jsonl (chars/4 estimate).

  python scripts/cost.py --convs-per-month 30 --in-price 0.10 --out-price 0.40

Default prices: gemini-3.1-flash-lite, $0.25 / $1.50 per 1M tokens (Dec 2026; check
https://ai.google.dev/pricing). --batch applies the ~50% Batch API discount: extraction
runs after the chat ends, so it doesn't need an instant answer.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from memory.extractors.llm import SYSTEM, LLMExtractor  # noqa: E402
from memory.schema import Conversation, Memory  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/conversations.jsonl")
p.add_argument("--convs-per-month", type=float, default=30)
p.add_argument("--memories", type=int, default=25, help="existing memories sent with each call")
p.add_argument("--out-tokens", type=int, default=300)
p.add_argument("--in-price", type=float, default=0.25, help="$ per 1M input tokens")
p.add_argument("--out-price", type=float, default=1.50, help="$ per 1M output tokens")
p.add_argument("--batch", action="store_true", help="use the Batch API (~50% off)")
p.add_argument("--long-chat-factor", type=float, default=3.0,
               help="real chats are longer than the sample ones; multiply chat tokens by this")
a = p.parse_args()

ex = LLMExtractor(lambda s, u: "")
fake_mems = [Memory("u", f"key_{i}", "A typical remembered fact of about ten words") for i in range(a.memories)]
convs = [Conversation.from_dict(json.loads(l)) for l in open(a.data, encoding="utf-8")]
chat_tokens = sum(len(ex.build_prompt(c, [])) for c in convs) / len(convs) / 4 * a.long_chat_factor
mem_tokens = (len(ex.build_prompt(convs[0], fake_mems)) - len(ex.build_prompt(convs[0], []))) / 4
in_tokens = len(SYSTEM) / 4 + chat_tokens + mem_tokens

per_call = (in_tokens * a.in_price / 1e6 + a.out_tokens * a.out_price / 1e6) * (0.5 if a.batch else 1)
per_user = per_call * a.convs_per_month
print(f"input tokens/call  ~{in_tokens:,.0f} (system {len(SYSTEM)/4:,.0f}, chat {chat_tokens:,.0f}, memories {mem_tokens:,.0f})")
print(f"output tokens/call ~{a.out_tokens}")
print(f"cost per call      ${per_call:.6f}")
print(f"per user / month   ${per_user:.4f}  ({a.convs_per_month:g} chats)  budget $0.02 -> "
      f"{'OK' if per_user < 0.02 else 'OVER'}")
print(f"1M users / month   ${per_user * 1e6:,.0f}")
print(f"break-even chats/user/month at this price: {0.02 / per_call:,.0f}")
