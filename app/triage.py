import re

CATEGORIES = ("billing", "login/access", "bug", "feature request", "other")

# Checked in this order, so a tie goes to the earlier category.
CATEGORY_KEYWORDS = {
    "login/access": [
        "log in", "login", "logged out", "sign in", "signin", "password", "2fa",
        "mfa", "locked out", "sso", "permission denied", "access denied",
        "verification code",
    ],
    "billing": [
        "invoice", "billing", "billed", "charge", "charged", "refund", "payment",
        "subscription", "receipt", "credit card",
    ],
    "feature request": [
        "feature request", "would be great", "would be nice", "would love",
        "please add", "can you add", "could you add", "wish", "dark mode",
        "suggestion", "support for",
    ],
    "bug": [
        "bug", "error", "crash", "crashes", "crashing", "broken", "fails",
        "failing", "failed", "500", "timeout", "times out", "not loading",
        "blank page", "freezes", "wrong data", "incorrect", "typo", "misspelled",
        "lost data", "data loss", "disappeared",
    ],
}

HIGH_PRIORITY_KEYWORDS = [
    "outage", "down", "production", "all users", "entire team", "whole team",
    "nobody can", "no one can", "data loss", "lost data", "security", "hacked",
    "unauthorized", "charged twice", "double charged", "urgent", "asap",
    "deadline", "cannot work",
]

LOW_PRIORITY_KEYWORDS = [
    "when you get a chance", "no rush", "not urgent", "just wondering",
    "minor", "cosmetic", "typo",
]


def find_keywords(text: str, keywords: list[str]) -> list[str]:
    return [
        keyword
        for keyword in keywords
        if re.search(rf"\b{re.escape(keyword)}s?\b", text)
    ]


def triage(subject: str, description: str) -> dict:
    """Classify a ticket with keyword rules.

    Subject matches count double because the subject states the main problem,
    while descriptions often mention side details. Tickets the rules can't
    classify confidently are flagged with needs_review.
    """
    subject = subject.lower()
    text = f"{subject} {description.lower()}"

    scores, matches = {}, {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        matches[category] = find_keywords(text, keywords)
        scores[category] = len(matches[category]) + len(find_keywords(subject, keywords))

    category = max(scores, key=scores.get)
    best_score = scores[category]
    tied = list(scores.values()).count(best_score) > 1
    if best_score == 0:
        category = "other"

    # "not urgent" contains "urgent", so low-priority phrases are checked first.
    low = find_keywords(text, LOW_PRIORITY_KEYWORDS)
    high = find_keywords(text, HIGH_PRIORITY_KEYWORDS)
    if low:
        priority, signal = "low", f"low-urgency wording: {', '.join(low)}"
    elif high:
        priority, signal = "high", f"high-urgency wording: {', '.join(high)}"
    elif category == "feature request":
        priority, signal = "low", "feature requests don't block current work"
    else:
        priority, signal = "medium", "no urgency signals"

    if best_score == 0:
        reason = f"No category keywords matched, so it needs a human look; {signal}."
    else:
        reason = f"Matched {category} keywords ({', '.join(matches[category])}); {signal}."
        if tied:
            reason += " Other categories scored equally."

    return {
        "category": category,
        "priority": priority,
        "reason": reason,
        "needs_review": best_score == 0 or tied,
    }
