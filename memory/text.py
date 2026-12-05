"""Tiny text helpers: tokenising, stemming, date parsing. No external deps."""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

STOPWORDS = set(
    """a an the and or but if of to in on at for with from by about as is are was were be been
    i me my mine you your we our us it its this that these those what which who whom how when
    where why do does did done have has had can could would should will just so very really
    please also some any all not no yes ok okay hey hi thanks thank told tell said say anything
    something get got make made want need like im i'm it's that's don't dont""".split()
)

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def stem(w: str) -> str:
    """Very small stemmer: lives/live/living -> liv, runs/running -> run."""
    for suf in ("ing", "ed", "es", "s", "e"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if len(w) > 3 and w[-1] == w[-2]:  # running -> runn -> run
        w = w[:-1]
    return w


def tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9áéíóúñ]+", text.lower())
    return {stem(w) for w in words if w not in STOPWORDS and len(w) > 1}


def parse_date(text: str, ref: datetime) -> date | None:
    """Find a day+month mention ('12 December', '10th Oct', 'January 15') and pick
    the next occurrence on/after the reference date."""
    t = text.lower()
    mon = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{mon}", t)
    if m:
        day, month = int(m.group(1)), MONTHS[m.group(2)]
    else:
        m = re.search(rf"\b{mon}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", t)
        if not m:
            return None
        month, day = MONTHS[m.group(1)], int(m.group(2))
    year = ref.year
    try:
        d = date(year, month, day)
        if d < ref.date() - timedelta(days=1):
            d = date(year + 1, month, day)
        return d
    except ValueError:
        return None


def parse_month(text: str, ref: datetime) -> date | None:
    """'in March' -> last day of the next March."""
    m = re.search(r"\bin (january|february|march|april|may|june|july|august|september|october|november|december)\b",
                  text.lower())
    if not m:
        return None
    month = MONTHS[m.group(1)[:3]]
    year = ref.year if month >= ref.month else ref.year + 1
    nxt = date(year + (month == 12), (month % 12) + 1, 1)
    return nxt - timedelta(days=1)
