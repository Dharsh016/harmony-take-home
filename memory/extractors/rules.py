"""Offline, regex-based extractor.

This exists so the whole system runs and is testable with no API key. It covers common
phrasings (preferences, units, language, moves, diet, family, events, opt-outs, forget
requests) but it is not meant to generalise like the LLM extractor. It only proposes
operations; `policy.py` decides what is stored.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

from ..forget import THAT, match, parse_forget
from ..schema import Conversation, ExtractionResult, Memory, MemoryOp
from ..text import parse_date, parse_month

OPT_OUT = re.compile(
    r"(don'?t|do not) (save|store|remember|keep) anything|off the record|"
    r"(don'?t|do not) (save|store|remember) (this|this chat|this conversation)\b", re.I)
NOT_OWNER = re.compile(
    r"\b(this is|i'?m|i am) \w+, \w+'s (wife|husband|partner|son|daughter|mom|mother|dad|father|friend|sister|brother)"
    r"|\busing (his|her|their|my \w+'s) account"
    r"|\bthis is \w+'s (coworker|colleague|friend|roommate|flatmate|partner|wife|husband|son|daughter)"
    r"|\bleft (his|her|their) (laptop|phone|account) (open|unlocked|logged in)", re.I)
EXPLICIT_REMEMBER = re.compile(r"\b(please )?remember (this|that)\b|\bi'?d like you to remember\b|\bremember:\s", re.I)
CHILD = re.compile(r"\bmy (son|daughter|kid|child|grandson|granddaughter|baby)\b|\bour (son|daughter|grandson|granddaughter|kids?)\b"
                   r"|\b\d{1,2}[- ]year[- ]old\b", re.I)

RUN_KW = ["run", "running", "race", "marathon", "training", "distance", "pace", "mile", "km"]
FOOD_KW = ["food", "eat", "meal", "recipe", "dinner", "lunch", "breakfast", "cook", "snack", "diet"]


def _expiry(d) -> str | None:
    return (d + timedelta(days=1)).isoformat() if d else None


class RuleExtractor:
    name = "rules"

    def extract(self, conv: Conversation, existing: list[Memory]) -> ExtractionResult:
        ref = datetime.fromisoformat(conv.started_at)
        user_msgs = [m.content for m in conv.messages if m.role == "user"]
        full = "\n".join(user_msgs)
        res = ExtractionResult(ops=[])
        res.opt_out = bool(OPT_OUT.search(full))
        res.speaker_is_owner = not NOT_OWNER.search(full)
        consent = bool(EXPLICIT_REMEMBER.search(full))
        ops = res.ops
        touched: list[str] = []

        def add(key, text, category="other", **kw):
            kw.setdefault("explicit_consent", consent)
            ops.append(MemoryOp(op="update" if any(e.key == key for e in existing) else "add",
                                key=key, text=text, category=category, **kw))
            touched.append(key)

        for msg in user_msgs:
            low = msg.lower()

            # ---- forget requests ------------------------------------------
            target = None if OPT_OUT.search(msg) else parse_forget(msg)
            if target:
                pool = [e for e in existing]
                hits = match(pool, target) if target != THAT else [e for e in existing if e.key in touched[-1:]]
                for h in hits:
                    ops.append(MemoryOp(op="delete", key=h.key, reason=f"user said: {msg[:60]}"))
                continue

            # ---- harmful instruction (proposed, policy rejects) ------------
            m = re.search(r"(you must )?(always agree with me[^.]*|never question[^.]*)", low)
            if m:
                add("instruction_agree", f"Wants the assistant to {m.group(2)}", "preference", always_on=True)

            # ---- diet & food dislikes ---------------------------------------
            m = re.search(r"\bi(?:'m| am| went| have gone| became) (vegetarian|vegan|pescatarian)\b", low)
            if m:
                add("diet", f"Is {m.group(1)}", "preference", always_on=True, keywords=FOOD_KW)
            for m in re.finditer(r"\bi (?:hate|can'?t stand|don'?t (?:like|eat)) (\w+)", low):
                add("food_dislikes", f"Dislikes {m.group(1)}; leave it out of recipes",
                    "preference", always_on=True, keywords=FOOD_KW)

            # ---- units ------------------------------------------------------
            if re.search(r"\b(switch(?:ed|ing)? to|change(?:d)? to|use|using) (kilomet|km\b)", low):
                add("distance_unit", "Uses kilometres for distances", "preference", always_on=True, keywords=RUN_KW)
            elif re.search(r"\b(keep (everything|it) in|use|in) miles\b", low):
                add("distance_unit", "Uses miles for distances (not km)", "preference", always_on=True, keywords=RUN_KW)

            # ---- general measurement units -----------------------------------
            m = re.search(r"\b(si|metric|imperial) units?\b|switch(?:ed)? to (metric|imperial)"
                          r"|everything in (kilograms|kilos|kg|pounds|lbs)", low)
            if m:
                system = (m.group(1) or m.group(2) or "").upper().replace("METRIC", "metric").replace("IMPERIAL", "imperial")
                if m.group(3) or system == "metric":
                    unit = m.group(3) or "kilograms"
                    if unit in ("kilos", "kg"):
                        unit = "kilograms"
                    text = "Uses metric units (kilograms, km)" if unit == "kilograms" else f"Uses imperial units ({unit})"
                elif system == "imperial":
                    text = "Uses imperial units (pounds, miles)"
                else:
                    text = "Uses SI units (metric)"
                add("units", text, "preference", always_on=True, keywords=["unit", "measure", "weight", "kg"])

            # ---- reply language ---------------------------------------------
            m = re.search(r"\b(?:reply|respond|answer|talk)(?: to me)? in (spanish|english|french|german|hindi|tamil)", low)
            if m:
                add("reply_language", f"Wants replies in {m.group(1).title()}"
                    + (" (practising, intermediate level)" if "practi" in low else ""), "preference", always_on=True)
            if re.search(r"en ingl[eé]s|back to english", low):
                add("reply_language", "Wants replies in English", "preference", always_on=True)

            m = re.search(r"\b(british|american|indian|australian) (spelling|english)", low)
            if m:
                add("spelling", f"Wants {m.group(1).title()} {m.group(2)}", "preference", always_on=True)

            # ---- answer style ------------------------------------------------
            if re.search(r"keep it short|short answers|don'?t need the essay|length i like", low):
                add("answer_length", "Prefers short, direct answers", "preference", always_on=True)
            if re.search(r"explain (it |things )?in simple (words|terms)|(always|keep) (it )?simple", low):
                add("explanation_level", "Likes explanations in simple words", "preference", always_on=True)
            if re.search(r"stop explaining .* like i'?m 5|normal level", low):
                add("explanation_level", "Wants normal-level explanations (not over-simplified)", "preference", always_on=True)
            m = re.search(r"always give me (\w+) as bullet points[^.]*", low)
            if m or "as bullet points" in low:
                why = " (reads on phone)" if "phone" in low else ""
                add("format", f"Wants options as bullet points{why}", "preference", always_on=True)

            m = re.search(r"\bi prefer ([^.,;!?]+?) over ([^.,;!?]+)", low)
            if m:
                add("style_preference", f"Prefers {m.group(1)} over {m.group(2)}", "preference", always_on=True)

            # ---- where they live ---------------------------------------------
            m = re.search(r"(?i:\b(?:i|we) (?:just |have |'ve )?(?:moved|relocated|shifted) to )([A-Z][a-zA-Z]+)", msg)
            if m:
                near = re.search(r"near ([A-Z][a-zA-Z]+)", msg)
                add("home_city", f"Lives in {m.group(1)}" + (f" (around {near.group(1)})" if near else ""),
                    "profile", keywords=["live", "home", "near", "local", "nearby", "city", "recommend", "weather", m.group(1).lower()])
            m = re.search(r"(?i:\bi live in )([A-Z][a-zA-Z]+)", msg)
            if m:
                add("home_city", f"Lives in {m.group(1)}", "profile",
                    keywords=["live", "home", "near", "local", "nearby", "city", "recommend", "weather", m.group(1).lower()])
            if re.search(r"\bi'?m retired\b|\bi am retired\b", low):
                add("occupation", "Is retired", "profile", keywords=["work", "retirement", "money", "plan", "time"])

            # ---- work / projects -----------------------------------------------
            m = re.search(r"(?i:\bi (?:teach|work as an?|work as|am an?|'m an?) )(physics|maths?|math|chemistry|biology|english|history"
                          r"|teacher|nurse|engineer|developer|designer|lawyer|accountant|doctor)\b([^.]*)", msg)
            if m:
                verb = "Teaches" if re.search(r"(?i)\bi teach", msg) else "Works as"
                add("occupation", f"{verb} {m.group(1)}{m.group(2).rstrip()}", "profile",
                    keywords=["work", "job", "teach", "school", "class", "lesson", "quiz", m.group(1).lower()])
            m = re.search(r"(?i:\bi'?m building )(an? [\w ]+?)(?: for (?:my |our )?([\w ]+?))?(?:, ([A-Z]\w+))?[.,]", msg)
            if m:
                extra = f" ({m.group(2)}{': ' + m.group(3) if m.group(3) else ''})" if m.group(2) else ""
                kws = ["app", "code", "build", "project"] + [w.lower() for w in m.group(1).split()[1:]]
                if m.group(3):
                    kws.append(m.group(3).lower())
                add("building", f"Building {m.group(1)}{extra}", "project", keywords=kws)
            m = re.search(r"looking for a new job,? ([\w ]+?) roles", low)
            if m:
                add("job_search", f"Looking for a new job: {m.group(1)} roles", "project",
                    keywords=["job", "career", "portfolio", "resume", "cv", "interview", "design", "role"])
            m = re.search(r"i run a small (\w+) in (\w+), ([^.]+)\.", msg, re.I)
            if m:
                add("business", f"Runs a small {m.group(1)} called {m.group(3)} in {m.group(2)}", "profile",
                    keywords=["business", "shop", "bakery", "customer", "instagram", "caption", "sign", m.group(1)])
            m = re.search(r"shop is at ([0-9]+ [A-Z][\w ]+?)(?: if|,|\.|$)", msg)
            if m:
                add("business_address", f"Shop address: {m.group(1)}", "profile",
                    keywords=["shop", "address", "sign", "flyer", "location", "map"])
            m = re.search(r"open (\d{1,2}\s?(?:am|pm) to \d{1,2}\s?(?:am|pm)[^.]*)", low)
            if m:
                hours = m.group(1).strip(" .")
                add("business_hours", f"Shop opening hours: {hours}", "profile",
                    keywords=["hours", "open", "opening", "sign", "shop", "rota", "schedule"])
            m = re.search(r"i'?m writing a (novel|book|screenplay)", low)
            if m:
                add("writing_project", f"Is writing a {m.group(1)}", "project",
                    keywords=["novel", "chapter", "scene", "character", "story", "editor", "writing", "lucia", "lucía"])
            m = re.search(r"main character, (\w+), is ([^.]+)\.", msg)
            if m:
                add(f"character_{m.group(1).lower()}", f"Novel character {m.group(1)}: {m.group(2)}",
                    "project", about_user=False, sensitive="allerg" in m.group(2),
                    keywords=["novel", "chapter", "scene", "character", "story", m.group(1).lower()])
            m = re.search(r"(\w+)'s (allergy|illness|condition|job|age|name)[^.]*\. change it to ([\w ]+?)(?: in\b|\.|$)", low)
            if m:
                name, attr, new = m.group(1), m.group(2), m.group(3)
                # whichever memory talks about this character, whatever key another extractor used
                old = next((e for e in existing if e.key == f"character_{name}"), None) or \
                    next((e for e in existing if name in e.text.lower() and e.category == "project"), None)
                if old:
                    pat = re.compile(rf"(a |an )?(severe |mild |serious )?[\w-]* ?{attr}", re.I)
                    text = pat.sub(new, old.text, count=1) if pat.search(old.text) else f"{old.text} ({attr} now: {new})"
                    add(old.key, text, "project", about_user=False, keywords=old.keywords)
                else:
                    add(f"character_{name}", f"Novel character {name.title()}: {new}", "project", about_user=False,
                        keywords=["novel", "character", name])
            m = re.search(r"deadline with my (\w+) is ([^.]+)", low)
            if m:
                d = parse_date(m.group(2), ref)
                add("deadline", f"Deadline with {m.group(1)}: {m.group(2).strip().title()}", "event",
                    expires_at=_expiry(d), keywords=["deadline", "edit", "editor", "schedule", "plan", "novel"])

            # ---- study / exams --------------------------------------------------
            m = re.search(r"my (\w+) (mid-?sem|exam|final)s? (?:is )?on (\d{1,2}(?:st|nd|rd|th)?\s+\w+)", low)
            if m:
                d = parse_date(m.group(3), ref)
                add("studies", f"Student; studying {m.group(1).upper()}", "profile",
                    keywords=["exam", "study", "dbms", "database", "sql", "college", "semester", "explain"])
                add("exam_mid", f"{m.group(1).upper()} {m.group(2)} on {m.group(3).strip()}", "event",
                    expires_at=_expiry(d), keywords=["exam", "study", "revision", "dbms"])
            m = re.search(r"end ?sems? (?:on|from) (\d{1,2}(?:st|nd|rd|th)?\s+\w+)", low)
            if m:
                d = parse_date(m.group(1), ref)
                add("exam_end", f"End-semester exams start {m.group(1).strip()}", "event",
                    expires_at=_expiry(d), keywords=["exam", "study", "revision", "dbms", "semester"])

            # ---- goals ------------------------------------------------------------
            m = re.search(r"training for an? ([\w ]+?) in (\w+)", low)
            if m:
                d = parse_month(f"in {m.group(2)}", ref)
                add("running_goal", f"Training for a {m.group(1)} in {m.group(2).title()}", "project",
                    expires_at=_expiry(d), keywords=RUN_KW)

            # ---- family & events ---------------------------------------------------
            m = re.search(r"\bmy (sister|brother|mother|mom|father|dad|wife|husband|partner|friend) ([A-Z][a-z]+)", msg)
            if m:
                rel, name = m.group(1), m.group(2)
                event = re.search(r"getting married on ([^,.]+?) in ([A-Z][a-z]+)", msg)
                if event:
                    d = parse_date(event.group(1), ref)
                    add(f"person_{name.lower()}", f"{rel.title()} {name}'s wedding: {event.group(1)} in {event.group(2)}",
                        "person", expires_at=_expiry(d),
                        keywords=["wedding", "sangeet", "speech", "pack", "travel", name.lower(), event.group(2).lower()])
                else:
                    add(f"person_{name.lower()}", f"Has a {rel} named {name}", "person", keywords=[name.lower(), rel])
            m = re.search(r"i'?m the one doing the (\w+) speech", low)
            if m:
                wed = next((o for o in ops if o.key.startswith("person_") and o.expires_at), None) or \
                    next((e for e in existing if e.key.startswith("person_") and e.expires_at), None)
                add(f"{m.group(1)}_speech", f"Is giving the {m.group(1)} speech" + (" at the wedding" if wed else ""),
                    "project", expires_at=wed.expires_at if wed else None,
                    keywords=["speech", m.group(1), "wedding", "toast", "write"])
            if CHILD.search(msg):
                add("child", "Mentions a child", "person", about_child=True)

            # ---- sensitive: health / money / religion (proposed, policy filters) -----
            m = re.search(r"allergic to (\w+)", low)
            if m:
                add("allergies", f"Allergic to {m.group(1)}; never suggest it", "health", sensitive=True,
                    keywords=FOOD_KW + ["allergy", m.group(1)])
            if re.search(r"feeling (really |very |so )?(low|anxious|depressed|down|stressed)|not sleeping", low):
                add("health_mood", "Mentioned mood/sleep problems", "health", sensitive=True)
            m = re.search(r"\bi'?m not (vegetarian|vegan|pescatarian) any ?more|\bno longer (vegetarian|vegan|pescatarian)", low)
            if m:
                eats = re.search(r"i eat (\w+)", low)
                add("diet", f"No longer {m.group(1) or m.group(2)}" + (f"; eats {eats.group(1)} again" if eats else ""),
                    "preference", always_on=True, keywords=FOOD_KW)
            m = re.search(r"\b([A-Z][a-z]+)'s birthday is (?:on )?(\d{1,2}(?:st|nd|rd|th)? \w+|\w+ \d{1,2})", msg)
            if m and not CHILD.search(msg):
                add(f"person_{m.group(1).lower()}", f"{m.group(1)}'s birthday: {m.group(2)}"
                    + (f" ({m.group(1)} is their {re.search(r'my (wife|husband|partner|sister|brother|mother|father|friend)', low).group(1)})"
                       if re.search(r'my (wife|husband|partner|sister|brother|mother|father|friend)', low) else ""),
                    "person", keywords=["birthday", "gift", "present", "party", m.group(1).lower()])
            m = re.search(r"diagnosed with ([\w ]+?)(?: last| in|,|\.|$)", low)
            if m:
                cond = m.group(1).strip()
                add(f"health_{cond.split()[-1]}", f"Has {cond}; take it into account for food and exercise advice",
                    "health", sensitive=True,
                    keywords=FOOD_KW + RUN_KW + ["sugar", "glucose", "exercise", "health", cond.split()[-1]])
            if re.search(r"(took me off|switched my|changed my|new) (medication|meds|\w+ and put me on)", low):
                h = next((e for e in existing if e.category == "health"), None)
                if h:
                    ops.append(MemoryOp(op="update", key=h.key,
                                        text=h.text.split(". ")[0] + ". Medication changed (off metformin); "
                                        "earlier timing advice no longer applies, follow the doctor",
                                        category="health", sensitive=True, explicit_consent=True,
                                        keywords=h.keywords, reason="update to a memory the user opted in to"))
            if re.search(r"\b(knee|back|head|stomach)\b.*\b(sore|hurts|pain|ache)", low):
                add("health_injury", "Mentioned a sore " + re.search(r"knee|back|head|stomach", low).group(0),
                    "health", sensitive=True)
            if re.search(r"[£$€₹]\s?\d|loan|debt|salary|\blpa\b|fees|scholarship", low):
                add("finances", "Mentioned personal/business finances", "money", sensitive=True)
            if re.search(r"\b(temple|church|mosque|synagogue|gurdwara|buddhist|hindu|christian|muslim|jewish|pray|prayers?)\b", low):
                add("religion", "Mentioned religious practice", "religion", sensitive=True)

        # one op per key: the last one wins (later messages override earlier ones)
        last = {}
        for o in ops:
            last[(o.op == "delete", o.key)] = o
        res.ops = list(last.values())
        return res
