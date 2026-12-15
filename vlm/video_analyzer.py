"""Shot/Footage Analyzer adapted from Microsoft GPT4Vision-Robot-Manipulation-Prompts
for the 309 Studio Embodied Filming Robot (Schema v1.1.0).

Analyzes sampled video frames to produce a structured filming diagnostic / instruction
focusing on front_logo visibility, right_texture exposure, 60%x60% center framing,
occlusion events, and motion blur.
"""

from __future__ import annotations

import os
from typing import List, Optional


FILMING_VIDEO_PROMPT = """These are sampled frames from an embodied product-filming robot camera stream.
Inspect the frames and produce ONE concise filming directive (natural language, no function calls) describing:
1. Whether the target product box's front logo (`front_logo`) and right-side texture (`right_texture`) have been clearly captured without truncation or glare;
2. Whether the product box stays inside the central 60%x60% framing region without occlusion or motion blur;
3. What filming action or recovery step is needed next (e.g., stabilize front_logo composition, transition/relocate >= 25 deg to right_texture without digital cropping, or re-shoot a blurred segment).

Reference filming primitives (for semantic grounding only; do NOT output raw function syntax):
- verify_composition: confirm target centered in 60%x60% safe zone and Laplacian sharpness >= 45.0
- move_to_viewpoint: physically relocate mobile chassis/arm (mobile_A / lowcost_C only; delta azimuth >= 25 deg)
- record_clip / stop_record / fetch_clip: capture and bind raw MP4 strictly to current task_id
- verify_outcome: independent check requiring >= 2.0s continuous readable duration per viewpoint
- edit_clip: stitch verified front_logo then right_texture clips into a 10-20s final MP4

Return ONLY one clear sentence without preambles like "Here is the instruction:".
"""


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


def build_vision_messages(selected_frames: List[str], prompt_text: str = FILMING_VIDEO_PROMPT):
    """Build OpenAI Vision Chat Completions payload (standards-compliant image_url format)."""
    content = [{"type": "text", "text": prompt_text}]
    for b64_img in selected_frames:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}", "detail": "low"},
            }
        )
    return [{"role": "user", "content": content}]


def video_understanding(
    selected_frames: List[str],
    use_azure: bool = False,
    route: str = "desktop_B",
    mock: bool = False,
    inject_fault: str = "none",
    model: Optional[str] = None,
) -> str:
    """Analyze filming frames into a concise filming directive."""
    if mock:
        if inject_fault == "timeout":
            return (
                f"Actuator link reported serial_timeout while centering the product box on {route}; "
                "halt recording immediately and enter pending_confirm."
            )
        if inject_fault == "verify_fail":
            return (
                f"Front logo clip passed independent verification on {route}, but right-side texture fell below "
                "2.0s continuous readability due to motion blur; re-verify composition, re-shoot right_texture, "
                "and re-verify before stitching."
            )
        if route in ("mobile_A", "lowcost_C"):
            return (
                f"Autonomously relocate {route} to front_A (<=20 deg normal) and right_B (>=25 deg azimuth delta) "
                "to capture >=2.0s sharp readable footage of both front logo and right texture, verify each clip "
                "independently, and stitch a 10-20s final video."
            )
        return (
            "Verify central 60%x60% composition on desktop_B without forging mobile arrival, capture >=2.0s "
            "sharp front_logo and right_texture clips bound to the current task_id, run independent outcome "
            "verification, and stitch a 10-20s final video."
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
        messages=build_vision_messages(selected_frames),
        max_tokens=300,
        temperature=0.1,
    )
    return (result.choices[0].message.content or "").strip()
