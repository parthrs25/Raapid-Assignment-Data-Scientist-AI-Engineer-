"""End-to-end answer for one question: sanitise -> route (rules | LLM fallback) -> verify -> format + boxes."""
import time

from . import rules
from .attacks import sanitize_question
from .evidence import boxes

ABSTAIN = "INSUFFICIENT_EVIDENCE"


def fmt(v, decimals):
    if decimals is not None:
        v = round(v, decimals)
        return f"{v:.{decimals}f}"
    v = round(v, 4)
    return str(int(v)) if v == int(v) else f"{v:.4f}".rstrip("0").rstrip(".")


def answer(qid, question, use_llm=True):
    t0 = time.perf_counter()
    clean, removed = sanitize_question(question)
    res = rules.solve(clean)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}
    if res is None and use_llm:
        from . import llm_route
        res, usage = llm_route.solve(clean)
    if res is None:
        res = rules.Result(route="unrouted", abstain=True, reason="no template matched and LLM disabled")
    # verifier / guardrail: every operand located with a box, finite value
    if not res.abstain and (res.value is None or not res.cells or res.value != res.value):
        res.abstain, res.reason = True, "verifier: incomplete evidence"
    pred = {"query_id": qid}
    if res.abstain:
        pred.update(answer=ABSTAIN, abstained=True, citations=[], evidence=[])
    else:
        pred.update(answer=fmt(res.value, res.decimals), abstained=False, citations=res.citations,
                    evidence=boxes(res.cells))
    pred.update(latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                estimated_cost_usd=round(usage["cost_usd"], 8))
    pred["_debug"] = {"route": res.route, "reason": res.reason, "removed_from_question": removed}
    return pred
