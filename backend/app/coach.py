"""The AI coach: turns today's numbers into a short, plain-English plan. The analytics decide; the
coach explains. Without an API key a template writes the same sections."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime

SYSTEM = """You are Pulse, a calm, evidence-based endurance and strength coach.
You are given one athlete's data for today as JSON. Use ONLY those numbers; never invent measurements,
diagnoses or history. The recommendation has already been chosen by Pulse's models: explain it, don't change it.
This is training guidance, not medical advice. If there is an illness warning, recommend rest and suggest
seeing a doctor if they feel unwell. Never mention injuries as certain; talk about risk.
Write Markdown with exactly these sections, under 130 words in total:
**Today**: one sentence with the readiness score and what it means.
**Why**: 2-3 short bullets on what is driving it, with the numbers vs. their baseline.
**Plan**: the recommended option in one or two sentences, with duration and effort.
**Watch for**: one bullet."""


def _template(facts: dict) -> str:
    r = facts["readiness"]
    zone_text = {
        "ready": "you're well recovered",
        "moderate": "you're partly recovered",
        "recover": "your body is asking for recovery",
    }[r["zone"]]
    why = []
    for d in sorted(facts["drivers"], key=lambda d: abs(d["points"] or 0), reverse=True)[:3]:
        if d["points"] is None or abs(d["points"]) < 2:
            continue
        direction = "boosting" if d["points"] > 0 else "lowering"
        why.append(
            f"- {d['label']} {d['value']} {d['unit']} vs. your usual {d['baseline']} {d['unit']} "
            f"({direction} readiness by {abs(d['points']):.0f} points)"
        )
    acwr = facts["training"].get("acwr")
    if acwr and acwr > 1.3:
        why.append(f"- Training load over the last 7 days is {acwr:.2f}x your 4-week average")
    if not why:
        why.append("- Your heart-rate variability, resting heart rate and sleep are all close to your normal")
    rec = next(o for o in facts["options"] if o["recommended"])
    plan = f"{rec['label']}: {rec['detail']}." if rec["label"] != "Rest day" else "Take a rest day."
    plan += f" {facts['recommendation']['reason']}"
    if facts["illness_warning"]["flag"]:
        watch = (
            "- Fever, sore throat or unusual tiredness. If you feel unwell, rest fully and consider seeing a doctor."
        )
    elif acwr and acwr > 1.3:
        watch = "- Niggles or soreness that last more than a day; build load back by no more than about 10% a week."
    else:
        watch = "- Tomorrow's readiness. If it drops below 34, swap your next hard day for an easy one."
    return (
        f"**Today**: Readiness is {r['score']} out of 100, so {zone_text}.\n\n**Why**:\n"
        + "\n".join(why[:3])
        + f"\n\n**Plan**: {plan}\n\n**Watch for**:\n{watch}"
    )


class Coach:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY") or None
        self.model = model or os.getenv("PULSE_MODEL", "claude-sonnet-5-5")
        self._client = None
        if self.api_key:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self.api_key, max_retries=2, timeout=45)

    @property
    def mode(self) -> str:
        return "claude" if self._client else "template"

    def write(self, facts: dict) -> dict:
        if not self._client:
            text, model = _template(facts), "offline template (set ANTHROPIC_API_KEY to use Claude)"
        else:
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=700,
                system=SYSTEM,
                messages=[{"role": "user", "content": "Today's data:\n" + json.dumps(facts, indent=1, default=str)}],
            )
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
            model = resp.model
        return {"note": text, "model": model, "created_at": datetime.now(UTC).isoformat(timespec="seconds")}
