"""Natural-language video queries with timestamped evidence and optional VLM inspection."""

import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import cv2
from pydantic import BaseModel, ConfigDict, Field

CLASS_ALIASES: dict[str, set[str]] = {
    "person": {
        "person",
        "people",
        "pedestrian",
        "pedestrians",
        "walker",
        "walkers",
        "human",
        "humans",
    },
    "bicycle": {"bicycle", "bicycles", "bike", "bikes", "cyclist", "cyclists"},
    "car": {"car", "cars", "auto", "autos", "sedan", "sedans"},
    "motorcycle": {"motorcycle", "motorcycles", "motorbike", "motorbikes", "scooter", "scooters"},
    "bus": {"bus", "buses", "coach"},
    "truck": {"truck", "trucks", "lorry", "lorries", "van", "vans"},
}
VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle", "bicycle"}
VISUAL_HINTS = (
    "color",
    "colour",
    "wearing",
    "clothes",
    "jacket",
    "weather",
    "street",
    "scene",
    "describe",
    "look like",
    "looks like",
    "background",
    "lighting",
    "bright",
    "dark",
    "what is in",
    "what's in",
    "visual",
    "appear",
)


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(..., min_length=1, max_length=400)
    use_vlm: bool = True


def format_stamp(seconds: float) -> str:
    hundredths = max(0, round(seconds * 100))
    minutes = hundredths // 6000
    secs = (hundredths // 100) % 60
    rem = hundredths % 100
    return f"{minutes:02d}:{secs:02d}.{rem:02d}"


def _parse_time_token(token: str) -> float:
    token = token.strip().lower().rstrip("s")
    if ":" in token:
        parts = token.split(":")
        return float(parts[0]) * 60.0 + float(parts[1])
    return float(token)


def _extract_time_window(text: str, duration: float) -> tuple[float | None, float | None]:
    tpat = r"(?:\d+:\d{1,2}(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds)?)"
    m = re.search(rf"\b(?:between|from)\s+({tpat})\s+(?:and|to|-)\s+({tpat})\b", text)
    if m:
        lo, hi = _parse_time_token(m.group(1)), _parse_time_token(m.group(2))
        return (min(lo, hi), max(lo, hi))
    m = re.search(r"\bfirst\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", text)
    if m:
        return (0.0, float(m.group(1)))
    m = re.search(r"\blast\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", text)
    if m and duration > 0:
        return (max(0.0, duration - float(m.group(1))), duration)
    m = re.search(rf"\b(?:after|since)\s+({tpat})\b", text)
    if m:
        return (_parse_time_token(m.group(1)), None)
    m = re.search(rf"\b(?:before|until)\s+({tpat})\b", text)
    if m:
        return (None, _parse_time_token(m.group(1)))
    m = re.search(rf"\b(?:around|near|at)\s+({tpat})\b", text)
    if m:
        center = _parse_time_token(m.group(1))
        return (max(0.0, center - 1.5), center + 1.5)
    return (None, None)


def parse_intent(question: str, duration: float) -> dict[str, Any]:
    lower = question.lower().strip()
    words = set(re.findall(r"[a-z0-9_]+", lower))

    selected_classes: set[str] = set()
    for label, aliases in CLASS_ALIASES.items():
        if words & aliases:
            selected_classes.add(label)
    if words & {"vehicle", "vehicles", "traffic"}:
        selected_classes |= VEHICLE_CLASSES

    direction = None
    if re.search(
        r"\bleft[\s\-]+to[\s\-]+right\b|\brightbound\b|\bmoving right\b|\bgoing right\b|\bltr\b",
        lower,
    ):
        direction = "left_to_right"
    elif re.search(
        r"\bright[\s\-]+to[\s\-]+left\b|\bleftbound\b|\bmoving left\b|\bgoing left\b|\brtl\b", lower
    ):
        direction = "right_to_left"

    track_id = None
    m_track = re.search(r"(?:track\s*#?|id\s*#?|#)(\d+)\b", lower)
    if m_track:
        track_id = int(m_track.group(1))

    min_conf = max_conf = None
    m_above = re.search(r"\b(?:above|over|>=?)\s*(\d+(?:\.\d+)?)\s*(%)?", lower)
    if m_above:
        val = float(m_above.group(1))
        min_conf = val / 100.0 if m_above.group(2) or val > 1.0 else val
    elif "high confidence" in lower:
        min_conf = 0.75
    m_below = re.search(r"\b(?:below|under|<=?)\s*(\d+(?:\.\d+)?)\s*(%)?", lower)
    if m_below:
        val = float(m_below.group(1))
        max_conf = val / 100.0 if m_below.group(2) or val > 1.0 else val
    elif "low confidence" in lower:
        max_conf = 0.50

    t_start, t_end = _extract_time_window(lower, duration)

    if any(k in lower for k in VISUAL_HINTS):
        intent = "visual"
    elif any(k in lower for k in ("busiest", "peak", "most active", "heaviest")):
        intent = "peak"
    elif any(k in lower for k in ("first", "earliest")):
        intent = "first"
    elif any(k in lower for k in ("last", "latest", "final")):
        intent = "last"
    elif any(k in lower for k in ("summary", "summarize", "overview", "what happened")):
        intent = "summary"
    elif any(k in lower for k in ("how many", "count", "total", "number of")):
        intent = "count"
    elif any(k in lower for k in ("when", "what time", "timestamp")):
        intent = "when"
    else:
        intent = "list"

    return {
        "intent": intent,
        "classes": sorted(selected_classes),
        "direction": direction,
        "track_id": track_id,
        "t_start": t_start,
        "t_end": t_end,
        "min_conf": min_conf,
        "max_conf": max_conf,
    }


def _event_citation(event: dict[str, Any]) -> dict[str, Any]:
    dir_text = "left to right" if event["direction"] == "left_to_right" else "right to left"
    return {
        "frame": int(event["frame"]),
        "time_s": float(event["time_s"]),
        "timestamp": format_stamp(float(event["time_s"])),
        "label": event["class"],
        "direction": event["direction"],
        "track_id": int(event["track_id"]),
        "confidence": float(event["confidence"]),
        "reason": f"{event['class']} #{event['track_id']} crossed {dir_text} ({event['confidence'] * 100:.0f}%)",
    }


def _keyframe_citations(metrics: dict[str, Any], count: int = 3) -> list[dict[str, Any]]:
    frames = max(1, int(metrics.get("frames_processed", 1)))
    fps = float(
        metrics.get("source", {}).get("fps")
        or metrics.get("source", {}).get("sampling_fps")
        or 15.0
    )
    if frames <= count:
        indices = list(range(frames))
    else:
        indices = sorted({round(i * (frames - 1) / (count - 1)) for i in range(count)})
    return [
        {
            "frame": idx,
            "time_s": round(idx / fps, 6),
            "timestamp": format_stamp(idx / fps),
            "label": "keyframe",
            "direction": None,
            "track_id": None,
            "confidence": None,
            "reason": f"Sampled scene keyframe F{idx}",
        }
        for idx in indices
    ]


def answer_structured(
    question: str, events: list[dict[str, Any]], metrics: dict[str, Any]
) -> dict[str, Any]:
    frames = int(metrics.get("frames_processed", 0))
    fps = float(
        metrics.get("source", {}).get("fps")
        or metrics.get("source", {}).get("sampling_fps")
        or 15.0
    )
    duration = frames / fps if frames and fps else 0.0
    parsed = parse_intent(question, duration)

    filtered = list(events)
    if parsed["classes"]:
        allowed = set(parsed["classes"])
        filtered = [e for e in filtered if e["class"] in allowed]
    if parsed["direction"]:
        filtered = [e for e in filtered if e["direction"] == parsed["direction"]]
    if parsed["track_id"] is not None:
        filtered = [e for e in filtered if int(e["track_id"]) == parsed["track_id"]]
    if parsed["t_start"] is not None:
        filtered = [e for e in filtered if float(e["time_s"]) >= parsed["t_start"]]
    if parsed["t_end"] is not None:
        filtered = [e for e in filtered if float(e["time_s"]) <= parsed["t_end"]]
    if parsed["min_conf"] is not None:
        filtered = [e for e in filtered if float(e["confidence"]) >= parsed["min_conf"]]
    if parsed["max_conf"] is not None:
        filtered = [e for e in filtered if float(e["confidence"]) <= parsed["max_conf"]]

    intent = parsed["intent"]
    scope_bits = []
    if parsed["classes"]:
        scope_bits.append("/".join(parsed["classes"]))
    if parsed["direction"]:
        scope_bits.append(parsed["direction"].replace("_", " "))
    if parsed["track_id"] is not None:
        scope_bits.append(f"track #{parsed['track_id']}")
    if parsed["t_start"] is not None or parsed["t_end"] is not None:
        lo = format_stamp(parsed["t_start"] or 0.0)
        hi = format_stamp(parsed["t_end"] if parsed["t_end"] is not None else duration)
        scope_bits.append(f"{lo}–{hi}")
    scope = f" ({', '.join(scope_bits)})" if scope_bits else ""

    if intent == "first":
        chosen = filtered[:1]
        if chosen:
            e = chosen[0]
            answer = (
                f"First matching crossing{scope}: {e['class']} #{e['track_id']} "
                f"{e['direction'].replace('_', ' ')} at {format_stamp(e['time_s'])} (frame {e['frame']})."
            )
        else:
            answer = f"No crossings matched{scope} in {frames} frames ({duration:.1f} s)."
    elif intent == "last":
        chosen = filtered[-1:]
        if chosen:
            e = chosen[0]
            answer = (
                f"Last matching crossing{scope}: {e['class']} #{e['track_id']} "
                f"{e['direction'].replace('_', ' ')} at {format_stamp(e['time_s'])} (frame {e['frame']})."
            )
        else:
            answer = f"No crossings matched{scope} in {frames} frames ({duration:.1f} s)."
    elif intent == "peak":
        if not filtered:
            chosen = []
            answer = f"No crossings matched{scope} to identify a busiest window."
        else:
            buckets: dict[int, list[dict[str, Any]]] = {}
            for e in filtered:
                b = int(float(e["time_s"]) // 2.0)
                buckets.setdefault(b, []).append(e)
            best_b, best_events = max(buckets.items(), key=lambda kv: (len(kv[1]), -kv[0]))
            chosen = best_events[:8]
            answer = (
                f"Busiest 2-second window{scope}: {format_stamp(best_b * 2.0)}–{format_stamp((best_b + 1) * 2.0)} "
                f"with {len(best_events)} crossing{'s' if len(best_events) != 1 else ''}."
            )
    elif intent == "summary":
        chosen = filtered[:10]
        by_class: dict[str, int] = {}
        for e in filtered:
            by_class[e["class"]] = by_class.get(e["class"], 0) + 1
        breakdown = ", ".join(
            f"{n} {cls}" for cls, n in sorted(by_class.items(), key=lambda x: -x[1])
        )
        l2r = sum(e["direction"] == "left_to_right" for e in filtered)
        r2l = len(filtered) - l2r
        if filtered:
            answer = (
                f"{len(filtered)} crossing{'s' if len(filtered) != 1 else ''}{scope} across {frames} frames "
                f"({duration:.1f} s): {breakdown} ({l2r} left to right, {r2l} right to left; "
                f"{metrics.get('track_ids', 0)} tracks total)."
            )
        else:
            answer = f"0 crossings{scope} across {frames} frames ({duration:.1f} s)."
    elif intent == "visual":
        chosen = filtered[:4]
        if chosen:
            stamps = ", ".join(f"{format_stamp(e['time_s'])} (F{e['frame']})" for e in chosen)
            answer = (
                f"Visual appearance requires a vision-language model (configure VISIONFLOW_VLM_URL). "
                f"Structured log found {len(filtered)} matching crossing{'s' if len(filtered) != 1 else ''}{scope} at {stamps}."
            )
        else:
            answer = (
                "Visual appearance requires a vision-language model (configure VISIONFLOW_VLM_URL). "
                f"Sampled keyframes from the {duration:.1f} s clip are linked below for inspection."
            )
    else:
        chosen = filtered[:10]
        if filtered:
            stamps = ", ".join(f"{format_stamp(e['time_s'])} (F{e['frame']})" for e in chosen[:5])
            extra = f" (+{len(filtered) - 5} more)" if len(filtered) > 5 else ""
            answer = f"Found {len(filtered)} crossing{'s' if len(filtered) != 1 else ''}{scope}: {stamps}{extra}."
        else:
            answer = f"No crossings matched{scope} across {frames} frames ({duration:.1f} s)."

    evidence = [_event_citation(e) for e in chosen]
    if not evidence and frames > 0 and intent == "visual":
        evidence = _keyframe_citations(metrics, count=3)

    return {
        "question": question.strip(),
        "mode": "structured",
        "model": None,
        "intent": intent,
        "answer": answer,
        "matched_events": len(filtered),
        "evidence": evidence,
        "vlm_available": bool(vlm_config()),
    }


def vlm_config() -> dict[str, Any] | None:
    url = os.getenv("VISIONFLOW_VLM_URL", "").strip()
    if not url:
        return None
    return {
        "url": url,
        "model": os.getenv("VISIONFLOW_VLM_MODEL", "qwen3.5:9b").strip() or "qwen3.5:9b",
        "api_key": os.getenv("VISIONFLOW_VLM_API_KEY", "").strip() or None,
        "timeout": float(os.getenv("VISIONFLOW_VLM_TIMEOUT", "45")),
    }


def extract_frames_b64(
    video_path: Path, frame_indices: list[int], max_width: int = 640
) -> list[tuple[int, str]]:
    cap = cv2.VideoCapture(str(video_path))
    encoded: list[tuple[int, str]] = []
    try:
        for idx in sorted(set(frame_indices))[:4]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, image = cap.read()
            if not ok or image is None:
                continue
            h, w = image.shape[:2]
            if w > max_width:
                scale = max_width / w
                image = cv2.resize(image, (max_width, max(1, round(h * scale))))
            ok_enc, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok_enc:
                encoded.append((idx, base64.b64encode(buf.tobytes()).decode("ascii")))
    finally:
        cap.release()
    return encoded


def query_run(
    question: str,
    events: list[dict[str, Any]],
    metrics: dict[str, Any],
    video_path: Path | None = None,
    *,
    use_vlm: bool = True,
) -> dict[str, Any]:
    base = answer_structured(question, events, metrics)
    cfg = vlm_config() if use_vlm else None
    if not cfg or not video_path or not video_path.is_file():
        return base

    # Select up to 4 timestamped keyframes (event frames first, else evenly spaced).
    evidence = base["evidence"][:4] if base["evidence"] else _keyframe_citations(metrics, count=4)
    frames_b64 = extract_frames_b64(video_path, [c["frame"] for c in evidence])
    if not frames_b64:
        return base

    fps = float(
        metrics.get("source", {}).get("fps")
        or metrics.get("source", {}).get("sampling_fps")
        or 15.0
    )
    frame_notes = "\n".join(
        f"- Image {i + 1}: frame F{idx} at {format_stamp(idx / fps)}"
        for i, (idx, _) in enumerate(frames_b64)
    )
    event_notes = (
        "\n".join(
            f"- F{e['frame']} ({format_stamp(e['time_s'])}): {e['class']} #{e['track_id']} "
            f"{e['direction'].replace('_', ' ')}, conf={e['confidence']:.2f}"
            for e in events[:25]
        )
        or "None"
    )
    prompt = (
        "You are VisionFlow's video evidence assistant. Answer the user's question in 2-3 concise sentences "
        "using ONLY the provided video frames and crossing log. Cite timestamps (MM:SS.ss) and frame IDs (e.g. F22). "
        "Do not invent objects or crossings not shown.\n\n"
        f"Clip: {metrics.get('frames_processed', 0)} frames at {fps:.1f} fps, "
        f"{metrics.get('crossings', len(events))} crossings ({metrics.get('left_to_right', 0)} L->R, "
        f"{metrics.get('right_to_left', 0)} R->L).\n"
        f"Attached frames:\n{frame_notes}\n\n"
        f"Crossing log:\n{event_notes}\n\n"
        f"Question: {question.strip()}"
    )

    try:
        headers = {"Content-Type": "application/json"}
        if cfg["api_key"]:
            headers["Authorization"] = f"Bearer {cfg['api_key']}"
        if cfg["url"].rstrip("/").endswith("/api/chat"):
            payload = {
                "model": cfg["model"],
                "stream": False,
                "think": False,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [b64 for _, b64 in frames_b64],
                    }
                ],
            }
        else:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for _, b64 in frames_b64:
                content_parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                )
            payload = {
                "model": cfg["model"],
                "messages": [{"role": "user", "content": content_parts}],
                "max_tokens": 256,
            }
        req = urllib.request.Request(
            cfg["url"], data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=cfg["timeout"]) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "message" in data and isinstance(data["message"], dict):
            text = str(data["message"].get("content", "")).strip()
        elif "choices" in data and data["choices"]:
            text = str(data["choices"][0]["message"]["content"]).strip()
        else:
            text = ""
        if not text:
            return {**base, "vlm_fallback": True}
        return {
            **base,
            "mode": "vlm",
            "model": cfg["model"],
            "answer": text,
            "evidence": evidence,
            "vlm_available": True,
        }
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, OSError):
        return {**base, "vlm_fallback": True}
