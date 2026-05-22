#!/usr/bin/env python3
"""Video analysis by sending actual frames to Gemma 4 vision model.

Extracts frames from video, encodes as base64, and sends to the llama.cpp
server for visual understanding (objects, actions, scene description).

Usage:
    python3 scripts/video_analyze_vision.py <video.mp4> [--frames N] [--model MODEL]
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_URL = os.environ.get("LLAMA_SERVER", "http://localhost:8080")
MODEL = "gemma-4-26B-A4B-it-UD-Q4_K_M"


def run(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


def extract_frames(video_path: str, num_frames: int, workdir: str, max_width: int = 768) -> list[str]:
    """Extract evenly-spaced frames from video as JPEG files. Returns file paths."""
    probe = run([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", video_path
    ])
    duration = float(json.loads(probe.stdout)["format"]["duration"])

    target_fps = num_frames / duration
    scale = f"scale='min({max_width},iw)':'-2':flags=lanczos"
    out_pattern = os.path.join(workdir, "frame_%04d.jpg")

    result = run([
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"fps={target_fps},{scale}",
        "-q:v", "3",
        out_pattern
    ], timeout=30)

    paths = sorted(
        os.path.join(workdir, f)
        for f in os.listdir(workdir)
        if f.endswith(".jpg") and os.path.getsize(os.path.join(workdir, f)) > 100
    )
    return paths


def send_vision_request(
    frame_paths: list[str],
    prompt: str,
    model: str,
    server: str,
    max_tokens: int = 1024,
) -> dict:
    """Send frames + text prompt to the vision model."""
    content = []

    for fp in frame_paths:
        with open(fp, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })

    content.append({"type": "text", "text": prompt})

    # Recommended sampling params per model family
    if "gemma-4" in model.lower():
        sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    elif "qwen" in model.lower():
        sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
    else:
        sampling = {"temperature": 0.3, "top_p": 0.9}

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "stream": False,
        **sampling,
    }

    req = urllib.request.Request(
        f"{server}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=1800) as resp:
            return json.loads(resp.read())
    except Exception as e:
        return {"error": str(e)}


def format_result(result: dict, raw: bool = False) -> str:
    """Extract text from LLM response."""
    if raw:
        return json.dumps(result, indent=2)
    if "error" in result:
        return f"Error: {result['error']}"
    try:
        msg = result["choices"][0]["message"]
        content = msg.get("content", "") or ""
        reasoning = msg.get("reasoning_content", "") or ""
        # For Gemma 4 thinking: return final content if available, else reasoning
        output = content.strip() or reasoning
        if not output:
            return "(empty response)"
        # If the output looks like raw reasoning (has thinking markers), clean it
        if "<channel>" in output or "<|channel" in output:
            # Try to extract final answer after thinking
            import re
            parts = re.split(r'<channel\|>|<\|channel\|>', output)
            if len(parts) > 1:
                return parts[-1].strip()
        return output
    except (KeyError, IndexError):
        return json.dumps(result, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze video by sending frames to Gemma 4 vision model"
    )
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("--frames", type=int, default=100,
                        help="Number of frames to extract (default: 100 = 5fps for 20s)")
    parser.add_argument("--model", default=MODEL, help="Model name")
    parser.add_argument("--server", default=SERVER_URL, help="Server URL")
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="Max tokens for response (default: 2048)")
    parser.add_argument("--width", type=int, default=768,
                        help="Max frame width in pixels (default: 768)")
    parser.add_argument("--raw", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"Error: video not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    # Get video metadata
    meta = run([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", args.video
    ])
    if meta.returncode != 0:
        print(f"ffprobe error: {meta.stderr}", file=sys.stderr)
        sys.exit(1)
    info = json.loads(meta.stdout)
    fmt = info["format"]
    v_stream = next(
        (s for s in info.get("streams", []) if s.get("codec_type") == "video"), {}
    )

    duration = float(fmt.get("duration", 0))
    print(f"Video: {fmt.get('filename', args.video)}")
    print(f"  Duration: {duration:.1f}s | "
          f"Resolution: {v_stream.get('width','?')}x{v_stream.get('height','?')} | "
          f"FPS: {eval(v_stream.get('r_frame_rate','0')):.0f}")

    with tempfile.TemporaryDirectory() as workdir:
        print(f"\n[1/2] Extracting {args.frames} frames at {args.width}px...")
        t0 = time.time()
        frame_paths = extract_frames(args.video, args.frames, workdir, args.width)
        print(f"      Got {len(frame_paths)} frames in {time.time()-t0:.1f}s")
        if not frame_paths:
            print("Error: failed to extract frames", file=sys.stderr)
            sys.exit(1)

        print(f"[2/2] Sending to {args.model} for visual analysis...")
        prompt = (
            f"You are analyzing a {duration:.0f}-second video at "
            f"{v_stream.get('width','?')}x{v_stream.get('height','?')} resolution, "
            f"{eval(v_stream.get('r_frame_rate','0')):.0f} FPS. "
            f"{len(frame_paths)} equally-spaced frames are provided above.\n\n"
            f"Provide:\n"
            f"1. What objects, people, or scenes are visible\n"
            f"2. What appears to be happening (action, motion, events)\n"
            f"3. Any notable visual patterns, colors, or mood\n"
            f"4. A 2-3 sentence summary of this video clip"
        )
        t0 = time.time()
        result = send_vision_request(frame_paths, prompt, args.model, args.server, args.max_tokens)
        elapsed = time.time() - t0

        output = format_result(result, args.raw)
        print(f"\n{'=' * 60}")
        print(output)
        print(f"{'=' * 60}")
        print(f"Analysis: {elapsed:.1f}s total | "
              f"{len(frame_paths)} frames processed")


if __name__ == "__main__":
    main()
