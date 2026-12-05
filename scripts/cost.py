"""Finance check: memory cost per user per month.

Cost comes only from extraction (one LLM call per finished conversation). Retrieval and
forget run locally and cost ~nothing. Token counts are measured on the real prompt built
for conversations.jsonl (chars/4 estimate).

  python scripts/cost.py --convs-per-month 30 --in-price 0.10 --out-price 0.40

Both modes are printed: immediate (one normal API call when a chat ends) and batch (queued,
sent through the Batch API, `python cli.py flush`). Default model: gemini-3.1-flash-lite.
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
p.add_argument("--batch-in-price", type=float, default=0.125, help="Batch API $ per 1M input tokens")
p.add_argument("--batch-out-price", type=float, default=0.75, help="Batch API $ per 1M output tokens")
p.add_argument("--long-chat-factor", type=float, default=3.0,
               help="real chats are longer than the sample ones; multiply chat tokens by this")
a = p.parse_args()

ex = LLMExtractor(lambda s, u: "")
fake_mems = [Memory("u", f"key_{i}", "A typical remembered fact of about ten words") for i in range(a.memories)]
convs = [Conversation.from_dict(json.loads(l)) for l in open(a.data, encoding="utf-8")]
chat_tokens = sum(len(ex.build_prompt(c, [])) for c in convs) / len(convs) / 4 * a.long_chat_factor
mem_tokens = (len(ex.build_prompt(convs[0], fake_mems)) - len(ex.build_prompt(convs[0], []))) / 4
in_tokens = len(SYSTEM) / 4 + chat_tokens + mem_tokens

print("Assumptions")
print(f"  chats per user per month  {a.convs_per_month:g}  (about one a day; our guess)")
print(f"  input tokens per chat     ~{in_tokens:,.0f}  = instructions {len(SYSTEM)/4:,.0f} + chat {chat_tokens:,.0f}"
      f" + {a.memories} existing memories {mem_tokens:,.0f}")
print(f"  output tokens per chat    ~{a.out_tokens}  (our guess)")
print(f"  tokens are estimated as characters / 4; chats are {a.long_chat_factor:g}x the sample length")
print("  not counted: retries, storage, servers. Retrieval and forget make no API calls.")
print("Prices, $ per 1M tokens (paid tier, checked Dec 2026)")
print("  https://ai.google.dev/gemini-api/docs/pricing")
print("  https://ai.google.dev/gemini-api/docs/batch-api  (batch is half price, up to 24 h)")
for mode, in_price, out_price in (("immediate", a.in_price, a.out_price),
                                  ("batch", a.batch_in_price, a.batch_out_price)):
    per_call = in_tokens * in_price / 1e6 + a.out_tokens * out_price / 1e6
    per_user = per_call * a.convs_per_month
    print(f"\n{mode.upper()} (input ${in_price:g}, output ${out_price:g})")
    print(f"  per chat            ${per_call:.6f}")
    print(f"  per user per month  ${per_user:.4f}   limit $0.02 -> {'OK' if per_user < 0.02 else 'OVER'}")
    print(f"  1M users per month  ${per_user * 1e6:,.0f}")
    print(f"  stays under $0.02 up to {int(0.02 / per_call)} chats per user per month")
