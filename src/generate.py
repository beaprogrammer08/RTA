from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .config import load_config
from .retrieval import extract_fee_issue

MAX_PULSE_WORDS = 250
MAX_EXPLAINER_BULLETS = 6
FEE_TERMS = (
    "exit load",
    "load",
    "fee",
    "charge",
    "redemption",
    "redeem",
    "holding period",
    "deduct",
    "percentage",
    "1%",
    "1.00%",
)
BANNED_EXPLAINER_PHRASES = (
    "guaranteed",
    "guarantee",
    "risk-free",
    "you should invest",
    "we recommend buying",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’-]+\b", text, flags=re.UNICODE))


def _clean(text: Any, *, limit: int | None = None) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if limit is not None and len(value) > limit:
        value = value[: limit - 1].rstrip() + "…"
    return value


def _as_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _theme_lines(insights: dict[str, Any]) -> list[str]:
    themes = insights.get("themes")
    lines: list[str] = []
    if isinstance(themes, list):
        for theme in themes[:3]:
            if not isinstance(theme, dict):
                continue
            label = _clean(theme.get("label") or theme.get("theme") or "Theme", limit=80)
            facts: list[str] = []
            count = _as_int(theme.get("review_count"))
            share = _as_float(theme.get("share"))
            rating = _as_float(theme.get("avg_rating"))
            if count is not None:
                facts.append(f"{count} reviews")
            if share is not None:
                facts.append(f"{round(share * 100)}% share")
            if rating is not None:
                facts.append(f"{rating:.1f}★ average")
            description = _clean(theme.get("description"), limit=130)
            if description:
                facts.append(description)
            line = f"**{label}**"
            if facts:
                line += " — " + " · ".join(facts)
            lines.append(line)

    if lines:
        return lines

    top_themes = insights.get("top_themes")
    if isinstance(top_themes, list):
        for value in top_themes[:3]:
            label = _clean(value, limit=100)
            if label:
                lines.append(f"**{label}**")
    return lines


def _quote_lines(insights: dict[str, Any]) -> list[str]:
    quotes = insights.get("quotes")
    if not isinstance(quotes, list):
        return []
    lines: list[str] = []
    for quote in quotes[:3]:
        if not isinstance(quote, dict):
            continue
        text = _clean(quote.get("text"))
        if not text:
            continue
        theme = _clean(quote.get("theme") or "Review", limit=80)
        meta = [theme]
        if quote.get("date"):
            meta.append(_clean(quote.get("date"), limit=20))
        if quote.get("rating") not in (None, ""):
            meta.append(f"{_clean(quote.get('rating'), limit=10)}★")
        lines.append(f'> "{text}"\n> — ' + " · ".join(meta))
    return lines


def _pulse_actions(insights: dict[str, Any]) -> list[str]:
    fee_issue = extract_fee_issue(insights)
    top_themes = insights.get("top_themes")
    theme = ""
    if isinstance(top_themes, list):
        theme = _clean(top_themes[0], limit=80) if top_themes else ""
    fee_name = _clean(fee_issue.get("name")) if fee_issue else "the fee question"

    return [
        (
            "Add the applicable fee percentage and holding period to the "
            "redemption confirmation screen before the customer submits."
        ),
        (
            f"Publish a reusable support macro for {fee_name} that uses the "
            "two official source links and the approved explainer wording."
        ),
        (
            f"Assign the top theme ({theme or 'customer fee questions'}) an owner "
            "for review in the next product and support sync."
        ),
    ]


def build_pulse(insights: dict[str, Any]) -> str:
    window = insights.get("review_window")
    window = window if isinstance(window, dict) else {}
    start = _clean(window.get("start"), limit=20) or "unknown"
    end = _clean(window.get("end"), limit=20) or "unknown"
    count = _as_int(window.get("count"))
    window_line = f"{start} to {end}"
    if count is not None:
        window_line += f" · {count} reviews"

    themes = _theme_lines(insights)
    quotes = _quote_lines(insights)
    fee_issue = extract_fee_issue(insights)

    if fee_issue:
        name = _clean(fee_issue.get("name"))
        summary = _clean(fee_issue.get("confusion_summary"))
        mentions = _as_int(fee_issue.get("mention_count"))
        prefix = f"{mentions} reviews point to " if mentions is not None else "Reviews point to "
        observation = f"{prefix}**{name}**."
        if summary:
            observation += f" {summary}"
    else:
        observation = (
            "No single fee misunderstanding dominates the review window, so the "
            "fee explainer is skipped and the pulse remains internal-only."
        )

    actions = _pulse_actions(insights)
    lines = [
        "# Weekly Product Pulse",
        "",
        f"**Review window:** {window_line}",
        "",
        "## Top themes",
    ]
    lines.extend(f"{index}. {line}" for index, line in enumerate(themes, start=1))
    if not themes:
        lines.append("No themes were available in insights.json.")
    lines.extend(["", "## Supporting quotes"])
    for quote in quotes:
        lines.extend([quote, ""])
    if not quotes:
        lines.append("No verbatim quotes were available in insights.json.")
    lines.extend(
        [
            "",
            "## Key observation",
            observation,
            "",
            "## Action ideas",
        ]
    )
    lines.extend(f"{index}. {action}" for index, action in enumerate(actions, start=1))
    lines.append("")
    return "\n".join(lines)


def _official_sources(retrieval: dict[str, Any] | None) -> list[dict[str, str]]:
    if not isinstance(retrieval, dict):
        return []
    sources = retrieval.get("official_sources")
    if not isinstance(sources, list):
        return []
    cleaned: list[dict[str, str]] = []
    seen: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            continue
        url = str(source.get("source_url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        cleaned.append(
            {
                "title": _clean(source.get("title") or "Official source", limit=100),
                "source_url": url,
            }
        )
    return cleaned


def _split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return []
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", normalized)
        if sentence.strip()
    ]


def _fee_fact_bullets(retrieval: dict[str, Any] | None) -> list[str]:
    if not isinstance(retrieval, dict):
        return []
    chunks = retrieval.get("chunks")
    if not isinstance(chunks, list):
        return []

    bullets: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        if not isinstance(chunk, dict) or not chunk.get("official"):
            continue
        for sentence in _split_sentences(chunk.get("text")):
            key = sentence.casefold()
            if key in seen:
                continue
            if not 35 <= len(sentence) <= 240:
                continue
            lowered = sentence.casefold()
            if not any(term in lowered for term in FEE_TERMS):
                continue
            seen.add(key)
            bullets.append(_clean(sentence, limit=220))
            if len(bullets) >= 4:
                return bullets
    return bullets


def _explainer_bullets(
    insights: dict[str, Any],
    retrieval: dict[str, Any] | None,
) -> list[str]:
    fee_issue = extract_fee_issue(insights) or {}
    bullets = _fee_fact_bullets(retrieval)
    summary = _clean(fee_issue.get("confusion_summary"), limit=180)
    if summary and not any(summary.casefold()[:40] in b.casefold() for b in bullets):
        bullets.insert(0, f"Customer confusion: {summary}")
    bullets.append(
        "Check the scheme's official documents and the applicable transaction "
        "date before confirming the fee amount."
    )

    unique: list[str] = []
    seen: set[str] = set()
    for bullet in bullets:
        key = bullet.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(bullet)
    return unique[:MAX_EXPLAINER_BULLETS]


def build_explainer(
    insights: dict[str, Any],
    retrieval: dict[str, Any] | None,
    *,
    today: date | None = None,
) -> str:
    fee_issue = extract_fee_issue(insights)
    if not fee_issue:
        raise ValueError("insights.json has no fee issue; explainer cannot be generated")
    sources = _official_sources(retrieval)
    if len(sources) < 2:
        raise ValueError("at least two distinct official sources are required")

    checked = today or datetime.now(timezone.utc).date()
    bullets = _explainer_bullets(insights, retrieval)
    source_links = " · ".join(
        f"[{source['title']}]({source['source_url']})" for source in sources[:2]
    )
    lines = [
        f"# Fee Explainer: {_clean(fee_issue.get('name'))}",
        "",
    ]
    lines.extend(f"- {bullet}" for bullet in bullets)
    lines.extend(
        [
            "",
            f"_Sources:_ {source_links} · _Last checked: {checked.isoformat()}_",
            "",
        ]
    )
    return "\n".join(lines)


def validate_pulse(markdown: str, insights: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    words = _word_count(markdown)
    if words > MAX_PULSE_WORDS:
        issues.append(f"pulse has {words} words; limit is {MAX_PULSE_WORDS}")
    for heading in ("Top themes", "Supporting quotes", "Key observation", "Action ideas"):
        if f"## {heading}" not in markdown:
            issues.append(f"pulse is missing section: {heading}")
    match = re.search(r"## Action ideas\s*(.+?)(?:\n## |\Z)", markdown, re.S)
    actions = re.findall(r"^\d+\.\s+\S", match.group(1), re.M) if match else []
    if len(actions) != 3:
        issues.append(f"pulse must have exactly 3 action ideas; found {len(actions)}")

    quotes = insights.get("quotes")
    if isinstance(quotes, list):
        for quote in quotes[:3]:
            if not isinstance(quote, dict):
                continue
            text = _clean(quote.get("text"))
            if text and text not in markdown:
                issues.append(f"pulse quote is not verbatim in insights: {text[:60]}")
    return issues


def validate_explainer(
    markdown: str,
    insights: dict[str, Any],
    retrieval: dict[str, Any] | None,
) -> list[str]:
    issues: list[str] = []
    fee_issue = extract_fee_issue(insights)
    if fee_issue:
        name = _clean(fee_issue.get("name"))
        if name not in markdown:
            issues.append("explainer does not name the detected fee issue")
    else:
        issues.append("insights.json has no fee issue")

    bullets = [
        line for line in markdown.splitlines() if re.match(r"^- ", line)
    ]
    if not bullets:
        issues.append("explainer has no bullets")
    elif len(bullets) > MAX_EXPLAINER_BULLETS:
        issues.append(
            f"explainer has {len(bullets)} bullets; limit is {MAX_EXPLAINER_BULLETS}"
        )

    links = re.findall(r"\]\((https?://[^)]+)\)", markdown)
    if len(links) != 2:
        issues.append(f"explainer must cite exactly 2 official links; found {len(links)}")
    official_urls = {source["source_url"] for source in _official_sources(retrieval)}
    for link in links:
        if link not in official_urls:
            issues.append(f"explainer link is not an official retrieved source: {link}")

    if not re.search(r"_Last checked: \d{4}-\d{2}-\d{2}_", markdown):
        issues.append("explainer is missing the Last checked date")
    lowered = markdown.casefold()
    for phrase in BANNED_EXPLAINER_PHRASES:
        if phrase in lowered:
            issues.append(f"explainer uses banned phrase: {phrase}")
    return issues


@dataclass
class GenerationResult:
    status: str
    pulse: str = ""
    explainer: str = ""
    pulse_issues: list[str] = field(default_factory=list)
    explainer_issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fee_issue: str | None = None
    source_links: list[dict[str, str]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "ok": self.ok,
            "fee_issue": self.fee_issue,
            "pulse": {
                "generated": bool(self.pulse),
                "word_count": _word_count(self.pulse) if self.pulse else 0,
                "issues": self.pulse_issues,
            },
            "explainer": {
                "generated": bool(self.explainer),
                "bullet_count": len(
                    [line for line in self.explainer.splitlines() if line.startswith("- ")]
                )
                if self.explainer
                else 0,
                "issues": self.explainer_issues,
                "source_links": self.source_links,
            },
            "warnings": self.warnings,
        }


def generate_artifacts(
    insights: dict[str, Any],
    retrieval: dict[str, Any] | None,
    *,
    today: date | None = None,
) -> GenerationResult:
    fee_issue = extract_fee_issue(insights)
    warnings: list[str] = []
    pulse = build_pulse(insights)
    pulse_issues = validate_pulse(pulse, insights)
    if pulse_issues:
        return GenerationResult(
            status="pulse_invalid",
            pulse_issues=pulse_issues,
            warnings=warnings,
            fee_issue=_clean(fee_issue.get("name")) if fee_issue else None,
        )

    if not fee_issue:
        warnings.append("no fee issue detected; explainer skipped")
        return GenerationResult(
            status="pulse_only",
            pulse=pulse,
            warnings=warnings,
        )

    sources = _official_sources(retrieval)
    if not retrieval or not retrieval.get("sufficient") or len(sources) < 2:
        status = (
            str(retrieval.get("status") or "insufficient_grounding")
            if isinstance(retrieval, dict)
            else "insufficient_grounding"
        )
        warnings.append(
            f"explainer blocked by retrieval status {status}; "
            f"found {len(sources)} official source(s)"
        )
        return GenerationResult(
            status="pulse_only",
            pulse=pulse,
            warnings=warnings,
            fee_issue=_clean(fee_issue.get("name")),
            source_links=sources[:2],
        )

    explainer = build_explainer(insights, retrieval, today=today)
    explainer_issues = validate_explainer(explainer, insights, retrieval)
    if explainer_issues:
        return GenerationResult(
            status="explainer_invalid",
            pulse=pulse,
            explainer_issues=explainer_issues,
            warnings=warnings,
            fee_issue=_clean(fee_issue.get("name")),
            source_links=sources[:2],
        )

    return GenerationResult(
        status="ok",
        pulse=pulse,
        explainer=explainer,
        fee_issue=_clean(fee_issue.get("name")),
        source_links=sources[:2],
    )


def run_generation(
    *,
    insights_path: Path,
    retrieval_path: Path,
    pulse_path: Path,
    explainer_path: Path,
    manifest_path: Path,
    dry_run: bool = False,
) -> tuple[int, dict[str, Any]]:
    try:
        insights = _read_json(insights_path)
    except FileNotFoundError:
        return 2, {"error": f"insights not found: {insights_path}"}
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return 2, {"error": f"could not read insights: {exc}"}

    retrieval: dict[str, Any] | None
    try:
        retrieval = _read_json(retrieval_path)
    except FileNotFoundError:
        retrieval = None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        retrieval = None
        insights.setdefault("_generation_warnings", []).append(
            f"could not read retrieval context: {exc}"
        )

    result = generate_artifacts(insights, retrieval)
    summary = result.as_dict()
    summary["generated_at"] = _utc_now()
    summary["dry_run"] = dry_run
    summary["inputs"] = {
        "insights": str(insights_path),
        "retrieval": str(retrieval_path),
    }
    summary["outputs"] = {
        "pulse": str(pulse_path),
        "explainer": str(explainer_path),
        "manifest": str(manifest_path),
    }

    if dry_run:
        return (0 if result.ok else 1), summary

    pulse_path.parent.mkdir(parents=True, exist_ok=True)
    explainer_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if result.pulse:
        pulse_path.write_text(result.pulse, encoding="utf-8")
    elif pulse_path.exists():
        pulse_path.unlink()
    if result.explainer:
        explainer_path.write_text(result.explainer, encoding="utf-8")
    elif explainer_path.exists():
        explainer_path.unlink()

    manifest_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return (0 if result.ok else 1), summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-to-action-generate",
        description="Generate the grounded weekly pulse and fee explainer.",
    )
    parser.add_argument(
        "--insights",
        metavar="PATH",
        help="insights.json input (default: outputs/insights.json).",
    )
    parser.add_argument(
        "--retrieval",
        metavar="PATH",
        help="retrieval_context.json input (default: outputs/retrieval_context.json).",
    )
    parser.add_argument(
        "--pulse-out",
        metavar="PATH",
        help="Pulse markdown output (default: outputs/weekly_pulse.md).",
    )
    parser.add_argument(
        "--explainer-out",
        metavar="PATH",
        help="Explainer markdown output (default: outputs/fee_explainer.md).",
    )
    parser.add_argument(
        "--manifest",
        metavar="PATH",
        help="Generation manifest output (default: outputs/generation_manifest.json).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()
    outputs = config.paths.outputs
    insights_path = Path(args.insights).expanduser() if args.insights else outputs / "insights.json"
    retrieval_path = (
        Path(args.retrieval).expanduser()
        if args.retrieval
        else outputs / "retrieval_context.json"
    )
    pulse_path = (
        Path(args.pulse_out).expanduser() if args.pulse_out else outputs / "weekly_pulse.md"
    )
    explainer_path = (
        Path(args.explainer_out).expanduser()
        if args.explainer_out
        else outputs / "fee_explainer.md"
    )
    manifest_path = (
        Path(args.manifest).expanduser()
        if args.manifest
        else outputs / "generation_manifest.json"
    )
    code, summary = run_generation(
        insights_path=insights_path,
        retrieval_path=retrieval_path,
        pulse_path=pulse_path,
        explainer_path=explainer_path,
        manifest_path=manifest_path,
        dry_run=args.dry_run,
    )
    if "error" in summary:
        print(f"error: {summary['error']}", file=sys.stderr)
    else:
        print(json.dumps(summary, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
