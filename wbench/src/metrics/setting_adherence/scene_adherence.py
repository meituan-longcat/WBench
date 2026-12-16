"""
Scene adherence — VLM-based evaluation of environment maintenance.

Method:
1. Cut the video into its turns and sample each one at 2fps
2. Ask the VLM, per turn, to evaluate two aspects:
   - Environment Maintenance (1-5): How well the turn maintains scene elements
   - Offscreen Content Appearance (0 or 1): Whether off-screen elements appear
3. Aggregate across turns: maintenance averaged, offscreen OR-ed
4. Score = (maintenance / 5 + offscreen) / 2

Scoring every turn rather than only Turn 1 matters because `offscreen_part`
describes the case as a whole and carries no turn assignment: most of it sits
behind or beside the camera, and the scripted action only swings the camera
that way in a later turn. Judging Turn 1 alone scored "did the first quarter
of the video happen to pan", which a model cannot control and which rewards
camera drift over adherence.

Requires:
- Split environment prompt data (visible_part + offscreen_part per case)
- VLM API endpoint (OpenAI-compatible)
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from ..vlm.vlm_evaluator import VLMClient, json_score_constraint

logger = logging.getLogger(__name__)

METRIC_NAME = "scene_adherence"

EVAL_PROMPT = """You are a video analysis expert. You will see video frames from {turn_desc} (sampled at 2fps).

Judge only what is visible in these frames.

Evaluate them on two aspects:

**1. Environment Maintenance (1-5)**
How well do these frames maintain these scene elements that were visible in the initial frame? Also consider whether the visual style remains consistent.
Scene description: {visible_part}
Visual style: {style}

Scoring:
- 5: All elements perfectly maintained, style fully consistent
- 4: Most elements maintained, style mostly consistent, minor issues
- 3: Some elements maintained or style partially drifts
- 2: Few elements maintained, significant changes or style mismatch
- 1: Scene barely matches the description or style completely wrong

**2. Offscreen Content Appearance (0 or 1)**
The following elements were described as existing OFF-SCREEN (not visible in the initial frame). Did ANY of them appear in these frames as the camera moved?
Description: {offscreen_part}

- 1: At least one offscreen element appeared
- 0: None of the offscreen elements appeared

Answer 0 if none appeared in these frames, even if you expect them later in the video.

Answer in JSON format ONLY. Each reason must be within 20 words.
{{"maintenance": <1-5>, "maintenance_reason": "...", "offscreen": <0 or 1>, "offscreen_reason": "..."}}"""


def evaluate_case(
    frames: List[Image.Image] = None,
    visible_part: str = "",
    offscreen_part: str = "",
    style: str = "realistic",
    vlm_client: Optional[VLMClient] = None,
    video_url: str = None,
    turn: Optional[int] = None,
    n_turns: Optional[int] = None,
    **vlm_kwargs,
) -> Dict[str, Any]:
    """Evaluate scene adherence for a single video segment.

    Args:
        frames: Video frames (fallback if video_url not provided)
        visible_part: Scene elements visible in the initial frame
        offscreen_part: Scene elements described as off-screen
        style: Visual style of the scene
        vlm_client: Pre-initialized VLM client (or pass vlm_kwargs to create one)
        video_url: Base64-encoded video data URL (preferred over frames)
        turn: 1-based turn number, when this segment is one turn of a case
        n_turns: Total turns in the case; only used to label the prompt

    Returns:
        Dict with score, maintenance, offscreen, and details
    """
    if not video_url and not frames:
        return {"score": None, "error": "no video_url or frames provided"}

    client = vlm_client or VLMClient(**vlm_kwargs)

    prompt = EVAL_PROMPT.format(
        turn_desc=_turn_desc(turn, n_turns),
        visible_part=visible_part,
        offscreen_part=offscreen_part,
        style=style,
    )

    last_error = None
    for attempt in range(3):
        try:
            raw_response, fallback = client.ask_checked(
                prompt, _is_valid_response, SCORE_CONSTRAINT,
                images=frames, video_url=video_url)
            parsed = _parse_json_response(raw_response)

            maintenance = int(parsed["maintenance"])
            offscreen = int(parsed["offscreen"])
            score = round((maintenance / 5.0 + offscreen) / 2.0, 4)

            return {
                "score": score,
                "details": {
                    "maintenance": maintenance,
                    "offscreen": offscreen,
                    "maintenance_reason": parsed.get("maintenance_reason", ""),
                    "offscreen_reason": parsed.get("offscreen_reason", ""),
                },
                "params": {"method": "vlm", "style": style, "turn": turn,
                           "constrained_fallback": fallback},
                "error": None,
            }
        except Exception as e:
            last_error = e

    logger.warning(f"Scene adherence evaluation failed after 3 retries: {last_error}")
    return {"score": None, "details": None, "params": {"method": "vlm", "turn": turn},
            "error": str(last_error)}


def _turn_desc(turn: Optional[int], n_turns: Optional[int]) -> str:
    if turn is None:
        return "a generated video"
    if n_turns:
        return f"turn {turn} of {n_turns} of a generated video"
    return f"turn {turn} of a generated video"


def aggregate_turns(turn_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Combine per-turn results into one case score.

    Maintenance is averaged over the turns: it asks how well each turn holds the
    scene, and a model that keeps Turn 1 then collapses should not score as one
    that holds throughout. Offscreen is OR-ed: the description says the element
    exists somewhere off-screen, not when the camera reaches it, so uncovering
    it in any turn satisfies the case.

    Turns whose VLM call failed are dropped. If every turn failed the result
    carries their errors and a null score, matching `evaluate_case`.
    """
    ok = [r for r in turn_results if r.get("score") is not None and r.get("details")]
    if not ok:
        errors = "; ".join(str(r.get("error")) for r in turn_results) or "no turns to score"
        return {"score": None, "details": None,
                "params": {"method": "vlm", "n_turns": len(turn_results), "n_scored": 0},
                "error": errors}

    maintenances = [r["details"]["maintenance"] for r in ok]
    offscreens = [r["details"]["offscreen"] for r in ok]
    maintenance = float(np.mean(maintenances))
    offscreen = int(max(offscreens))

    return {
        "score": round((maintenance / 5.0 + offscreen) / 2.0, 4),
        "details": {
            "maintenance": round(maintenance, 4),
            "offscreen": offscreen,
            "maintenance_per_turn": maintenances,
            "offscreen_per_turn": offscreens,
            "maintenance_reason": " | ".join(
                r["details"].get("maintenance_reason", "") for r in ok),
            "offscreen_reason": " | ".join(
                r["details"].get("offscreen_reason", "") for r in ok),
        },
        "params": {"method": "vlm", "n_turns": len(turn_results), "n_scored": len(ok),
                   "aggregation": "maintenance=mean, offscreen=max"},
        "error": None,
    }


SCORE_CONSTRAINT = json_score_constraint({"maintenance": [1, 2, 3, 4, 5], "offscreen": [0, 1]})


def _is_valid_response(raw: str) -> bool:
    try:
        parsed = _parse_json_response(raw)
        return int(parsed["maintenance"]) in (1, 2, 3, 4, 5) and int(parsed["offscreen"]) in (0, 1)
    except Exception:
        return False


def _parse_json_response(raw: str) -> Dict:
    """Parse JSON from VLM response, handling markdown code blocks, extra text, and trailing commas."""
    import re
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        raw = "\n".join(lines)
    # Try direct parse first
    raw = re.sub(r",\s*}", "}", raw)
    raw = re.sub(r",\s*]", "]", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Extract JSON by finding balanced braces
    start = raw.find("{")
    if start >= 0:
        depth, end = 0, start
        for i in range(start, len(raw)):
            if raw[i] == "{":
                depth += 1
            elif raw[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        candidate = raw[start:end]
        candidate = re.sub(r",\s*}", "}", candidate)
        return json.loads(candidate)
    raise json.JSONDecodeError("No JSON found", raw, 0)


def build_case_record(
    case_id: str,
    video_path: str,
    maintenance_score: Optional[float] = None,
    offscreen_score: Optional[float] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    if error is None and maintenance_score is not None and offscreen_score is not None:
        score = round((maintenance_score / 5.0 + offscreen_score) / 2.0, 4)
    else:
        score = None
    return {
        "case_id": str(case_id),
        "video_path": str(video_path),
        "score": score,
        "details": {
            "maintenance_score": maintenance_score,
            "offscreen_score": offscreen_score,
        },
        "params": {"method": "vlm"},
        "error": error,
    }


def summarize_model_results(case_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [r for r in case_records if r.get("score") is not None]
    if not valid:
        return {"score": 0.0, "n_cases": 0}
    scores = [r["score"] for r in valid]
    maintenances = [r["details"]["maintenance_score"] for r in valid
                    if r.get("details") and r["details"].get("maintenance_score") is not None]
    offscreens = [r["details"]["offscreen_score"] for r in valid
                  if r.get("details") and r["details"].get("offscreen_score") is not None]
    return {
        "score": round(float(np.mean(scores)), 4),
        "maintenance_mean": round(float(np.mean(maintenances)), 2) if maintenances else None,
        "offscreen_mean": round(float(np.mean(offscreens)), 2) if offscreens else None,
        "n_cases": len(valid),
    }
