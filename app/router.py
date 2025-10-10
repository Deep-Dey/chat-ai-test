from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import json


def route_question(
    *,
    question: str,
    router_chain: Any,
    clarification: Optional[str] = None,
    route_override: Optional[str] = None,
    confidence_threshold: float = 0.7,
) -> Dict[str, Any]:
    """Route a question using the provided LangChain Runnable (router_chain).

    Returns a dict with keys:
      - route: 'sql' | 'python' | 'both' | 'unknown'
      - confidence: float
      - follow_up: Optional[str]
      - needs_clarification: bool
      - raw: original router output (str)
    """
    routed_question = (
        f"{question}\nClarification: {clarification}" if clarification else question
    )

    if route_override in {"sql", "python", "both"}:
        decision_raw = json.dumps({
            "route": route_override,
            "confidence": 1.0,
            "follow_up_question": None,
        })
    else:
        decision_raw = router_chain.invoke({"question": routed_question})

    route: str = "unknown"
    confidence: float = 1.0
    follow_up: Optional[str] = None

    try:
        parsed = json.loads(decision_raw)
        route = str(parsed.get("route", "")).strip().lower() or "unknown"
        confidence = float(parsed.get("confidence", 1.0))
        follow_up = parsed.get("follow_up_question")
    except Exception:
        route = str(decision_raw).strip().lower() or "unknown"

    needs = (route not in {"sql", "python", "both"}) or (confidence < confidence_threshold)

    return {
        "route": route,
        "confidence": confidence,
        "follow_up": follow_up,
        "needs_clarification": needs,
        "raw": decision_raw,
    }
