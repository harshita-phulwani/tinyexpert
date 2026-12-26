"""Synthetic support messages in two domains, with typos, distractions and unclear cases."""
from __future__ import annotations

import random

LABELS = ["billing", "access", "outage", "cancel", "upgrade", "praise"]
_CORE = {
    "bank": {
        "billing": ["i was charged twice", "there is a fee i do not recognise", "why did the interest go up", "wrong amount on my statement", "refund has not arrived"],
        "access": ["i cannot log in", "my card pin is blocked", "the app rejects my password", "locked out of online banking", "verification code never comes"],
        "outage": ["the app is down", "transfers have been stuck since morning", "cash machine out of service", "website shows an error page", "payments are failing for everyone"],
        "cancel": ["please close my account", "i want to end my credit card", "stop my standing order", "how do i leave this bank", "terminate the overdraft"],
        "upgrade": ["i want a higher credit limit", "can i move to a premium account", "add a second card", "interested in a savings plan", "raise my transfer limit"],
        "praise": ["great service today", "the new app is lovely", "your agent was so helpful", "thanks for the quick fix", "very happy with the branch"],
    },
    "telecom": {
        "billing": ["roaming cost me a fortune", "my invoice lists data i never used", "topped up but credit is missing", "charged for texts abroad", "bill jumped this month"],
        "access": ["sim is not recognised", "puk needed", "router admin page refuses my login", "esim will not activate", "voicemail wants a code"],
        "outage": ["no signal since noon", "broadband keeps dropping", "calls cut off across town", "fibre light is red", "zero bars at home"],
        "cancel": ["port my number away", "end the contract", "i am switching provider", "stop the tv bundle", "return the router and finish"],
        "upgrade": ["want unlimited data", "is 5g available for me", "faster fibre please", "add a line for my kid", "bigger bundle"],
        "praise": ["coverage is superb now", "engineer was brilliant", "speeds are amazing", "nice shop staff", "smooth switch, thank you"],
    },
}
_BEFORE = ["hi", "hello team", "sorry to bother you", "third time writing", "quick question", "urgent", "my wife says", "since the last update", ""]
_AFTER = ["please help", "thanks", "this is not acceptable", "let me know", "i have been a customer for years", "sent from my phone", "it was fine before", ""]


def _typo(text: str, rng: random.Random, rate: float) -> str:
    out = []
    for word in text.split():
        if len(word) > 3 and rng.random() < rate:
            i = rng.randrange(len(word) - 1)
            word = rng.choice([word[:i] + word[i + 1:], word[:i] + word[i + 1] + word[i] + word[i + 2:], word[:i] + rng.choice("aeinrst") + word[i + 1:]])
        out.append(word)
    return " ".join(out)


def make(rng: random.Random, count: int, domain: str = "bank", typos: float = 0.25) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    core = _CORE[domain]
    for _ in range(count):
        label = rng.choice(LABELS)
        words = rng.choice(core[label]).split()
        if len(words) > 3 and rng.random() < 0.5:
            words.pop(rng.randrange(len(words)))
        parts = [rng.choice(_BEFORE), " ".join(words)]
        if rng.random() < 0.3:  # mentions a second topic in passing; the first one is the label
            parts.append("also " + rng.choice(core[rng.choice(LABELS)]))
        parts.append(rng.choice(_AFTER))
        texts.append(_typo(" ".join(p for p in parts if p), rng, typos))
        labels.append(label)
    return texts, labels
