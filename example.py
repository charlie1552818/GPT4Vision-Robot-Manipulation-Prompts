"""CLI entrypoint for the Embodied Filming Robot Hierarchical VLM Planner.

Adapted from Microsoft's GPT4Vision-Robot-Manipulation-Prompts (`example.py`) to:
1. Analyze filming video/preview frames (or run offline `--mock` verification);
2. Emit structured filming scene JSON + closed-loop symbolic plan with measurable
   `expected_postconditions`;
3. Compile `W1_team_data_contract.json` v1.1.0 `agent_events.json` and `edit_manifest.json`
   artifacts directly consumable by `filming-robot-qa-studio`.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from typing import List

import vlm.high_level_planning.task_planner as task_planner
import vlm.scene_analyzer as scene_analyzer
import vlm.video_analyzer as video_analyzer

out_dir = "./output"
os.makedirs(out_dir, exist_ok=True)


def image_resize(frame):
    import cv2

    height, width = frame.shape[:2]
    aspect_ratio = width / height
    max_short_side = 768
    max_long_side = 2000
    if aspect_ratio > 1:
        new_width = min(width, max_long_side)
        new_height = int(new_width / aspect_ratio)
        if new_height > max_short_side:
            new_height = max_short_side
            new_width = int(new_height * aspect_ratio)
    else:
        new_height = min(height, max_long_side)
        new_width = int(new_height * aspect_ratio)
        if new_width > max_short_side:
            new_width = max_short_side
            new_height = int(new_width / aspect_ratio)
    return cv2.resize(frame, (new_width, new_height))


def read_frames(video_path: str, frame_num: int = 5) -> List[str]:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    import cv2

    video = cv2.VideoCapture(video_path)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    skip = max(1, (total_frames - 1) // max(1, frame_num - 1)) if frame_num > 1 else total_frames
    base64_frames: List[str] = []
    for f in range(max(0, frame_num - 1)):
        video.set(cv2.CAP_PROP_POS_FRAMES, f * skip)
        success, frame = video.read()
        if not success:
            break
        frame = image_resize(frame)
        _, buffer = cv2.imencode(".jpg", frame)
        base64_frames.append(base64.b64encode(buffer).decode("utf-8"))
    if total_frames > 0:
        video.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
        success, frame = video.read()
        if success:
            frame = image_resize(frame)
            _, buffer = cv2.imencode(".jpg", frame)
            base64_frames.append(base64.b64encode(buffer).decode("utf-8"))
    video.release()
    return base64_frames


def main(
    video_path: str,
    use_azure: bool = False,
    frame_num: int = 5,
    file_name: str = "sample",
    route: str = "desktop_B",
    task_id: str = "20261228_B_PLAN001",
    product_box_id: str = "PUBLIC-SAMPLE-A",
    capture_source: str = "smartphone_camera",
    mock: bool = False,
    inject_fault: str = "none",
):
    selected_frames: List[str] = []
    if not mock:
        selected_frames = read_frames(video_path, frame_num=frame_num)
        print(f"{len(selected_frames)} frames sampled from {video_path}.")

    print(f"[1/4] Analyzing filming footage (route={route}, mock={mock})...")
    textual_instruction = video_analyzer.video_understanding(
        selected_frames,
        use_azure=use_azure,
        route=route,
        mock=mock,
        inject_fault=inject_fault,
    )
    print("Filming directive:", textual_instruction)

    print("[2/4] Building structured filming scene description...")
    environmental_description = scene_analyzer.scene_understanding(
        selected_frames[0] if selected_frames else None,
        textual_instruction,
        use_azure=use_azure,
        route=route,
        task_id=task_id,
        product_box_id=product_box_id,
        capture_source=capture_source,
        mock=mock,
        inject_fault=inject_fault,
    )

    print("[3/4] Generating contract-validated hierarchical filming plan...")
    aimodel = task_planner.planner(use_azure=use_azure, mock=mock)
    task_plan = aimodel.generate(textual_instruction, environmental_description)
    print("Planned sequence:", task_plan["task_cohesion"]["task_sequence"])

    print("[4/4] Compiling W1_team_data_contract.json v1.1.0 agent_events & edit_manifest...")
    agent_events, edit_manifest = aimodel.compile_to_agent_events(
        task_plan,
        route=route,
        task_id=task_id,
        inject_fault=inject_fault,
    )

    with open(os.path.join(out_dir, f"{file_name}_scene.json"), "w", encoding="utf-8") as f:
        json.dump(environmental_description, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, f"{file_name}_high-level_tasks.json"), "w", encoding="utf-8") as f:
        json.dump(task_plan, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, f"{file_name}_agent_events.json"), "w", encoding="utf-8") as f:
        json.dump(agent_events, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, f"{file_name}_edit_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(edit_manifest, f, indent=2, ensure_ascii=False)

    print(f"Artifacts written to {out_dir}/{file_name}_*.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Embodied Filming Robot Hierarchical VLM Planner (adapted from Microsoft GPT-4V for Robotics)."
    )
    parser.add_argument("video_path", nargs="?", default="sample_video/sample.mp4", help="Path to filming preview MP4.")
    parser.add_argument("--use_azure", action="store_true", help="Use Azure OpenAI endpoint.")
    parser.add_argument("--mock", action="store_true", help="Run deterministic offline verification without API calls.")
    parser.add_argument("--route", choices=["desktop_B", "mobile_A", "lowcost_C"], default="desktop_B")
    parser.add_argument("--task_id", default="20261228_B_PLAN001")
    parser.add_argument("--product_box_id", default="PUBLIC-SAMPLE-A")
    parser.add_argument("--capture_source", choices=["smartphone_camera", "industrial_camera", "sim_camera"], default="smartphone_camera")
    parser.add_argument("--inject_fault", choices=["none", "timeout", "verify_fail"], default="none")
    parser.add_argument("--name", default="sample", help="Output filename prefix under ./output.")
    args = parser.parse_args()
    main(
        args.video_path,
        use_azure=args.use_azure,
        route=args.route,
        task_id=args.task_id,
        product_box_id=args.product_box_id,
        capture_source=args.capture_source,
        mock=args.mock,
        inject_fault=args.inject_fault,
        file_name=args.name,
    )
