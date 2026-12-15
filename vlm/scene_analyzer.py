"""Structured Filming Scene Analyzer adapted from Microsoft GPT4Vision-Robot-Manipulation-Prompts
for the 309 Studio Embodied Filming Robot (Schema v1.1.0).

Upgrades Microsoft's generic GRABBABLE / spatial_relations dictionary into a measurable
cinematography & telemetry scene representation that separates observed visual cues from
verified postconditions.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional


SCENE_PROMPT_TEMPLATE = """This is a camera frame from an embodied product-filming robot tasked with: "[ACTION]".
Active hardware route: "[ROUTE]". Product box ID: "[PRODUCT_BOX_ID]". Task ID: "[TASK_ID]".

Understand the visual scene and return ONLY a valid JSON object fenced in ```json ... ``` following this exact schema:
```json
{
    "task_id": "[TASK_ID]",
    "route": "[ROUTE]",
    "capture_source": "smartphone_camera",
    "compute_device": "qualcomm_mobile",
    "product_box_id": "[PRODUCT_BOX_ID]",
    "objects": ["<product_box>", "<front_logo_face>", "<right_texture_face>", "<stage_surface>"],
    "camera_state": {
        "connected": true,
        "permission_granted": true,
        "recording": false,
        "current_viewpoint": "front_A",
        "front_normal_angle_deg": 8.5,
        "azimuth_delta_deg": 0.0,
        "digital_zoom_ratio": 1.0,
        "comm_status": "ok"
    },
    "target_state": {
        "visible": true,
        "in_center_60x60": true,
        "center_hit_rate": 0.90,
        "sharpness_laplacian": 72.0,
        "confidence": 0.88,
        "track_id": "box_01",
        "occluded": false,
        "front_logo_readable_sec": 0.0,
        "right_texture_readable_sec": 0.0
    },
    "scene_risks": {
        "occlusion_risk": "low",
        "reflection_glare_risk": "low",
        "truncation_risk": "low"
    },
    "verified_clips": [],
    "your_explanation": "Brief justification of detected product box orientation, framing quality, and omitted background clutter."
}
```
Rules:
1. Omit unrelated background items and explain inclusions/omissions in `your_explanation`.
2. Estimate `in_center_60x60` strictly against `x in [0.20W, 0.80W], y in [0.20H, 0.80H]`.
3. Never claim clips are already verified (`verified_clips` starts empty unless explicitly reported).
4. Return ONLY valid JSON fenced with ```json and ``` (double-quoted keys, no trailing commas).
"""


def extract_json_block(text: str) -> str:
    """Robustly extract JSON from ```json, ```python, or raw brace-delimited LLM output."""
    if not text:
        raise ValueError("Empty response text")
    fence_match = re.search(r"```(?:json|python)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()
    raise ValueError("No JSON object found in model output")


def _build_client(use_azure: bool):
    from openai import AzureOpenAI, OpenAI

    if use_azure:
        return AzureOpenAI(
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01"),
            azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
            api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
        )
    base_url = os.environ.get("OPENAI_BASE_URL") or None
    return OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=base_url,
    )


def scene_understanding(
    frame: Optional[str],
    instruction: str,
    use_azure: bool = False,
    route: str = "desktop_B",
    task_id: str = "20261228_B_PLAN001",
    product_box_id: str = "PUBLIC-SAMPLE-A",
    capture_source: str = "smartphone_camera",
    mock: bool = False,
    inject_fault: str = "none",
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a structured filming scene description for downstream symbolic task planning."""
    if mock:
        comm_status = "serial_timeout" if inject_fault == "timeout" else "ok"
        in_center = route == "desktop_B" and inject_fault != "timeout"
        verified_clips = ["clip_front_01"] if inject_fault == "verify_fail" else []
        scene: Dict[str, Any] = {
            "task_id": task_id,
            "route": route,
            "capture_source": capture_source,
            "compute_device": "qualcomm_mobile",
            "actuator_type": (
                "desktop_2dof_gimbal" if route == "desktop_B" else "mobile_chassis_arm"
            ),
            "product_box_id": product_box_id,
            "objects": [
                "<product_box>",
                "<front_logo_face>",
                "<right_texture_face>",
                "<stage_surface>",
            ],
            "camera_state": {
                "connected": True,
                "permission_granted": True,
                "recording": False,
                "current_viewpoint": "front_A" if route == "desktop_B" else "home",
                "front_normal_angle_deg": 9.2 if route == "desktop_B" else 42.0,
                "azimuth_delta_deg": 0.0,
                "digital_zoom_ratio": 1.0,
                "comm_status": comm_status,
            },
            "target_state": {
                "visible": True,
                "in_center_60x60": in_center,
                "center_hit_rate": 0.91 if in_center else 0.48,
                "sharpness_laplacian": 76.5 if inject_fault != "verify_fail" else 51.0,
                "confidence": 0.91,
                "track_id": "box_01",
                "occluded": False,
                "front_logo_readable_sec": 4.2 if inject_fault == "verify_fail" else 0.0,
                "right_texture_readable_sec": 1.1 if inject_fault == "verify_fail" else 0.0,
            },
            "scene_risks": {
                "occlusion_risk": "low",
                "reflection_glare_risk": "medium" if inject_fault == "verify_fail" else "low",
                "truncation_risk": "low" if in_center else "high",
            },
            "verified_clips": verified_clips,
            "your_explanation": (
                f"Structured filming scene on {route} for {product_box_id}. "
                "Background lab clutter omitted; only product faces, framing geometry, and telemetry retained."
            ),
        }
        if inject_fault == "verify_fail":
            scene["last_verification"] = {
                "view_role": "right_texture",
                "state": "verified_fail",
                "reason": "right_texture continuous readable duration 1.1s < 2.0s due to motion blur",
            }
        return scene

    prompt_message = (
        SCENE_PROMPT_TEMPLATE.replace("[ACTION]", instruction)
        .replace("[ROUTE]", route)
        .replace("[PRODUCT_BOX_ID]", product_box_id)
        .replace("[TASK_ID]", task_id)
    )
    content = [{"type": "text", "text": prompt_message}]
    if frame:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{frame}", "detail": "high"},
            }
        )

    client = _build_client(use_azure=use_azure)
    resolved_model = (
        model
        or (
            os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME")
            if use_azure
            else os.environ.get("OPENAI_MODEL", "gpt-4o")
        )
    )
    result = client.chat.completions.create(
        model=resolved_model,
        messages=[{"role": "user", "content": content}],
        max_tokens=900,
        temperature=0.1,
    )
    raw = result.choices[0].message.content or ""
    return json.loads(extract_json_block(raw), strict=False)
