# GPT4Vision-Robot-Manipulation-Prompts → Embodied Filming Robot Edition

> Forked from [`microsoft/GPT4Vision-Robot-Manipulation-Prompts`](https://github.com/microsoft/GPT4Vision-Robot-Manipulation-Prompts) (Wake et al., IEEE RA-L 2024) and adapted for the **309 Studio Embodied Filming Robot (`desktop_B` / `mobile_A` / `lowcost_C`)** and [**Filming Robot QA Studio**](https://charlie1552818.github.io/filming-robot-qa-studio/?view=planner).

## What Changed vs. Microsoft Upstream

| Upstream Module | Original Household Manipulation Design | Adapted Embodied Filming Robot Design (`v1.1.0`) |
| :--- | :--- | :--- |
| **`vlm/video_analyzer.py`** | Recognizes human hand `Grab/PickUp/Put` demos; deprecated `gpt-4-vision-preview` + legacy `{"image": ...}` payload | Diagnoses `front_logo` / `right_texture` readability, `60%×60%` framing drift, occlusion & blur; modern `image_url` Vision API + `OPENAI_BASE_URL` + `--mock` |
| **`vlm/scene_analyzer.py`** | Generic `GRABBABLE` / `on()` / `inside()` dictionary (`max_tokens=200`) | Structured filming telemetry JSON (`route`, `camera_state`, `target_state`, `front_normal_angle_deg`, `azimuth_delta_deg`, `digital_zoom_ratio`, `scene_risks`) |
| **`vlm/high_level_planning/prompt/*`** | `Grab`, `MoveHand`, `Release`, `PickUp`, `Put`, `SlideOpen`, `RotateOpen` | 8 contract-locked actions matching `W1_team_data_contract.json`: `move_to_viewpoint`, `verify_composition`, `record_clip`, `stop_record`, `fetch_clip`, `verify_outcome`, `edit_clip`, `abort_run` |
| **`vlm/high_level_planning/task_planner.py`** | Open-loop: blindly sets `self.environment = json_dict["environment_after"]`; `temperature=2.0`; broken `reset_history` indentation | **Planning / Verification / Completion Separation**: validates route & fault gates, outputs measurable `expected_postconditions`, reconciles via `reconcile_with_verification()` to block False-Positive Completions (`FLT-09`), and compiles `agent_events.json` + `edit_manifest.json` |
| **`example.py` + `tests/`** | Single open-loop script | Route-aware CLI (`--route desktop_B|mobile_A|lowcost_C`, `--inject_fault none|timeout|verify_fail`, `--mock`) + automated `unittest` suite |

## Quick Start

```bash
# 1. Run automated verification suite (offline, zero API tokens required)
python -m unittest discover -s tests -v

# 2. Generate desktop_B closed-loop plan + QA Studio contract artifacts offline
python example.py --mock --route desktop_B --task_id 20261228_B_PLAN001 --name sample

# 3. Generate mobile_A autonomous relocation plan
python example.py --mock --route mobile_A --task_id 20261228_A_PLAN001 --name mobile_demo

# 4. Simulate FLT-10 serial_timeout blocking and FLT-09 verified_fail recovery
python example.py --mock --route desktop_B --inject_fault timeout --name fault_timeout
python example.py --mock --route desktop_B --inject_fault verify_fail --name fault_verify_recover

# 5. Live VLM inference (OpenAI, Azure OpenAI, or Alterdo / OpenAI-compatible gateway)
# Set OPENAI_API_KEY, optional OPENAI_BASE_URL, OPENAI_MODEL=gpt-4o
python example.py sample_video/sample.mp4 --route desktop_B --task_id 20261228_B_LIVE001
```

## Live Reading & Audit Integration

All modified prompts, code diffs, and compiled plans can be inspected and audited online in [**Filming Robot QA Studio (`?view=planner`)**](https://charlie1552818.github.io/filming-robot-qa-studio/?view=planner).

## Upstream Attribution

Based on Microsoft Research Applied Robotics Research Group's work:
```bibtex
@article{wake2024gpt,
  author={Wake, Naoki and Kanehira, Atsushi and Sasabuchi, Kazuhiro and Takamatsu, Jun and Ikeuchi, Katsushi},
  journal={IEEE Robotics and Automation Letters},
  title={GPT-4V(ision) for Robotics: Multimodal Task Planning From Human Demonstration},
  year={2024},
  volume={9},
  number={11},
  pages={10567--10574},
  doi={10.1109/LRA.2024.3477090}
}
```
