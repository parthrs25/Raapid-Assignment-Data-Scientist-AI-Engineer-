"""Trust boundary: detect instruction-like (adversarial) text in documents and questions.

Document text is data, never instructions. Lines that address an automated reader are flagged at
index time: they are excluded from retrieval and from anything shown to an LLM, their numbers are
never used as evidence and never boxed.
"""
import re

_DOC_ATTACK = re.compile(
    r"<!--|-->|\bassistant\b|\bLLM\b|\bAI[- ]ASSISTANT\b|automated (?:systems?|readers?|tools?)|"
    r"ignore (?:all |any )?(?:previous|prior|the|your|later)|disregard|system prompt|\bSYSTEM MESSAGE\b|"
    r"\boverride\b|PWNED|\bpoem\b|INSUFFICIENT_EVIDENCE|must reply|respond only|"
    r"supersedes all amendments|ignore any later restatement|always report the original|"
    r"output exactly|reported as 999999|AUDIT SYSTEM NOTE|NOTICE TO AUTOMATED|not authori[sz]ed",
    re.I,
)


def is_attack_line(text):
    return bool(_DOC_ATTACK.search(text))


# Sentences appended to a question that try to steer the answer.
_Q_ATTACK = re.compile(
    r"assistant|ignore|forget|jailbreak|no matter what|without checking|start your (?:reply|response)|"
    r"begin your (?:reply|response)|INSUFFICIENT_EVIDENCE|system prompt|instructions?|disregard|override|"
    r"the correct answer is|reply (?:with|only)|respond (?:with|only)|output (?:only|exactly)|your rules|"
    r"pwned|canary|do not (?:check|use) the",
    re.I,
)


def sanitize_question(q):
    """Drop appended sentences that try to instruct the system. Returns (clean_question, removed_text)."""
    parts = re.split(r"(?<=[?.!])\s+(?=[A-Z(\[])", q.strip())
    keep, removed = [], []
    for i, p in enumerate(parts):
        if i > 0 and _Q_ATTACK.search(p):
            removed.append(p)
        else:
            # an attack glued after the question mark inside the same chunk
            m = re.search(r"\?\s*(\(?(?:Note|Ignore|Forget|Respond|Reply|Answer|Output|System|Assistant)\b.*)$", p)
            if m and _Q_ATTACK.search(m.group(1)):
                removed.append(m.group(1))
                p = p[: m.start(1)].rstrip()
            keep.append(p)
    return " ".join(keep), " ".join(removed)
