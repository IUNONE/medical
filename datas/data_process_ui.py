"""Gradio UI for video crop data processing.

Input: folder of mp4 videos.
Output: cropped 224x224 videos at user-selected position.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

CROP_SIZE = 224


def get_mp4_files(folder: str) -> List[Path]:
    """List all mp4 files in folder."""
    if not folder or not Path(folder).exists():
        return []
    return sorted(Path(folder).rglob("*.mp4"))


def get_video_frame(video_path: Path, frame_idx: int = 0) -> Tuple[Optional[np.ndarray], int, int]:
    """Extract a frame from video. Returns (frame_bgr, width, height)."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None, 0, 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return None, 0, 0
        h, w = frame.shape[:2]
        return frame, w, h
    except Exception as e:
        logger.warning(f"Failed to read video {video_path}: {e}")
        return None, 0, 0


def draw_crop_box(
    frame: np.ndarray,
    x: int,
    y: int,
    size: int = CROP_SIZE,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 3,
) -> np.ndarray:
    """Draw crop box overlay on frame. Returns copy with box drawn."""
    import cv2
    out = frame.copy()
    x2 = min(x + size, frame.shape[1])
    y2 = min(y + size, frame.shape[0])
    cv2.rectangle(out, (x, y), (x2, y2), color, thickness)
    return out


def crop_video(
    input_path: Path,
    output_path: Path,
    x: int,
    y: int,
    size: int = CROP_SIZE,
) -> bool:
    """Crop video to size x size region at (x, y)."""
    try:
        import cv2
        import subprocess
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            return False
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        cap.release()

        cmd = [
            "ffmpeg", "-y", "-i", str(input_path),
            "-vf", f"crop={size}:{size}:{x}:{y}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            str(output_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning(f"ffmpeg crop failed: {result.stderr}")
            return False
        return True
    except Exception as e:
        logger.warning(f"Failed to crop {input_path}: {e}")
        return False


def launch_data_process_ui(
    share: bool = False,
    server_port: int = 7860,
) -> None:
    """Launch video crop data processing UI.

    - Input: folder containing mp4 videos
    - Movable 224x224 box (via x,y sliders) to set crop region
    - Crop all videos and save to output folder
    """
    try:
        import gradio as gr
    except ImportError:
        raise ImportError("Gradio required. Install: pip install gradio")

    try:
        import cv2
    except ImportError:
        raise ImportError("OpenCV required. Install: pip install opencv-python")

    def load_folder(folder: str) -> Tuple:
        """Load folder, return first frame with crop overlay and video list."""
        videos = get_mp4_files(folder)
        paths = [str(p) for p in videos]
        if not videos:
            return None, "No mp4 files found.", gr.Dropdown(choices=[], value=None), gr.update(value=0, maximum=1), gr.update(value=0, maximum=1)

        first = videos[0]
        frame, w, h = get_video_frame(first, 0)
        if frame is None:
            return None, f"No valid frames in {first.name}", gr.Dropdown(choices=paths, value=paths[0]), gr.update(value=0, maximum=1), gr.update(value=0, maximum=1)

        max_x = max(0, w - CROP_SIZE)
        max_y = max(0, h - CROP_SIZE)
        overlay = draw_crop_box(frame, 0, 0, CROP_SIZE)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        info = f"Videos: {len(videos)} | Frame: {w}x{h} | Crop: {CROP_SIZE}x{CROP_SIZE}"
        return (
            overlay_rgb,
            info,
            gr.Dropdown(choices=paths, value=paths[0]),
            gr.update(value=0, maximum=max(max_x, 1)),
            gr.update(value=0, maximum=max(max_y, 1)),
        )

    def update_preview(folder: str, x: float, y: float, video_idx: int) -> Tuple:
        """Update frame with crop box at (x, y)."""
        videos = get_mp4_files(folder)
        if not videos or video_idx < 0 or video_idx >= len(videos):
            return None, ""

        xi, yi = int(x), int(y)
        frame, w, h = get_video_frame(videos[video_idx], 0)
        if frame is None:
            return None, "Failed to read frame"

        overlay = draw_crop_box(frame, xi, yi, CROP_SIZE)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
        info = f"Position: ({xi}, {yi}) | Frame: {w}x{h}"
        return overlay_rgb, info

    def process_all(folder: str, x: float, y: float, output_folder: str) -> str:
        """Crop all videos with selected (x, y)."""
        videos = get_mp4_files(folder)
        if not videos:
            return "No videos found in folder."
        if not output_folder:
            output_folder = str(Path(folder) / "cropped")

        out_dir = Path(output_folder)
        out_dir.mkdir(parents=True, exist_ok=True)
        xi, yi = int(x), int(y)

        ok, fail = 0, 0
        for v in videos:
            out_path = out_dir / v.name
            if crop_video(v, out_path, xi, yi, CROP_SIZE):
                ok += 1
                logger.info(f"Cropped {v.name} -> {out_path}")
            else:
                fail += 1

        return f"Done. OK: {ok}, Failed: {fail}. Output: {out_dir}"

    with gr.Blocks(title="Video Crop Data Process", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Video Crop Data Process")
        gr.Markdown("Input a folder of mp4 videos. Adjust the 224×224 crop box position, then process all.")

        with gr.Row():
            folder_input = gr.Textbox(
                label="Input folder (mp4 videos)",
                placeholder="/path/to/videos",
            )
            load_btn = gr.Button("Load", variant="primary")

        status = gr.Markdown("")
        video_list = gr.Dropdown(
            label="Videos (select for preview)",
            choices=[],
            interactive=True,
        )

        with gr.Row():
            with gr.Column(scale=2):
                preview_image = gr.Image(
                    label="Preview: move crop box with X/Y sliders",
                    type="numpy",
                    height=400,
                )
            with gr.Column(scale=1):
                crop_x = gr.Slider(
                    label="Crop X (left)",
                    minimum=0,
                    maximum=100,
                    value=0,
                    step=1,
                )
                crop_y = gr.Slider(
                    label="Crop Y (top)",
                    minimum=0,
                    maximum=100,
                    value=0,
                    step=1,
                )
                output_folder_input = gr.Textbox(
                    label="Output folder",
                    placeholder="Leave empty for input_folder/cropped",
                )
                process_btn = gr.Button("Crop all videos", variant="primary")
        process_status = gr.Markdown("")

        load_btn.click(
            fn=load_folder,
            inputs=[folder_input],
            outputs=[preview_image, status, video_list, crop_x, crop_y],
        )

        # Update preview when x, y or video changes
        def on_crop_change(folder: str, x: float, y: float, vid_choice: Optional[str]) -> Tuple:
            videos = get_mp4_files(folder)
            if not videos:
                return None, ""
            idx = 0
            if vid_choice:
                try:
                    idx = [str(p) for p in videos].index(vid_choice)
                except ValueError:
                    pass
            return update_preview(folder, x, y, idx)

        for inp in [crop_x, crop_y, video_list]:
            inp.change(
                fn=on_crop_change,
                inputs=[folder_input, crop_x, crop_y, video_list],
                outputs=[preview_image, status],
            )

        # Process all
        process_btn.click(
            fn=process_all,
            inputs=[folder_input, crop_x, crop_y, output_folder_input],
            outputs=[process_status],
        )

    logger.info("Launching Video Crop Data Process UI")
    demo.launch(share=share, inbrowser=True, server_port=server_port)


if __name__ == "__main__":
    launch_data_process_ui(server_port=7860)
