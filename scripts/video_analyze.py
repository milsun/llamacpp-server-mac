#!/usr/bin/env python3
"""Video analysis pipeline using ffmpeg + llama.cpp server (text-only models).

Extracts video metadata, scene changes, and frame statistics, then sends
a structured text prompt to the llama.cpp server for analysis.

Usage:
    python3 scripts/video_analyze.py <video_file> [--model MODEL] [--server URL]
    python3 scripts/video_analyze.py video.mp4 --model gemma-4-26B-A4B-it-UD-Q4_K_M
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

SERVER_URL = os.environ.get("LLAMA_SERVER", "http://localhost:8080")
MODEL = os.environ.get("LLAMA_MODEL", "")


def run(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


def get_video_metadata(video_path: str) -> dict:
    """Extract video metadata using ffprobe."""
    result = run([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", video_path
    ])
    if result.returncode != 0:
        print(f"ffprobe error: {result.stderr}", file=sys.stderr)
        sys.exit(1)
    return json.loads(result.stdout)


def detect_scenes(video_path: str, threshold: float = 0.3) -> list[dict]:
    """Detect scene changes using ffmpeg scene detection filter."""
    result = run([
        "ffmpeg", "-i", video_path,
        "-vf", f"select='gt(scene,{threshold})',showinfo",
        "-vsync", "vfr", "-f", "null", "-"
    ])
    scenes = []
    for line in result.stderr.splitlines():
        if "pts_time:" in line:
            parts = line.split()
            info = {}
            for i, p in enumerate(parts):
                if "pts_time:" in p:
                    info["time"] = float(p.split(":")[1])
                if "scene_score" in p:
                    info["score"] = float(parts[i + 1]) if i + 1 < len(parts) else 0
            if "time" in info:
                scenes.append(info)
    return scenes


def extract_frame_stats(video_path: str, times: list[float]) -> list[dict]:
    """Extract per-frame statistics at given timestamps using ffprobe."""
    stats = []
    for t in times:
        result = run([
            "ffprobe", "-v", "quiet",
            "-read_intervals", f"{t}%+#1",
            "-show_entries", "frame=pkt_pts_time,pkt_size,pict_type,width,height",
            "-of", "json", video_path
        ])
        frame_info = {"time": t}
        if result.returncode == 0 and result.stdout.strip():
            try:
                data = json.loads(result.stdout)
                if "frames" in data and data["frames"]:
                    frame_info.update(data["frames"][0])
            except json.JSONDecodeError:
                pass
        stats.append(frame_info)
    return stats


def build_analysis_prompt(metadata: dict, scenes: list[dict], frame_stats: list[dict]) -> str:
    """Build a structured text prompt for the LLM."""
    fmt = metadata.get("format", {})
    streams = metadata.get("streams", [])
    video_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), {})

    prompt = f"""Analyze this video based on the following extracted data:

## Video Metadata
- Duration: {fmt.get('duration', 'unknown')}s
- Resolution: {video_stream.get('width', '?')}x{video_stream.get('height', '?')}
- FPS: {eval(video_stream.get('r_frame_rate', '0/1')):.1f}
- Video codec: {video_stream.get('codec_name', 'unknown')}
- Audio codec: {audio_stream.get('codec_name', 'none')}
- Bitrate: {int(fmt.get('bit_rate', 0)) // 1000} kbps
- File size: {int(fmt.get('size', 0)) // 1024 // 1024} MB

## Scene Analysis
- Total detected scene changes: {len(scenes)}
- Scene timestamps: {', '.join(f'{s["time"]:.1f}s' for s in scenes[:20])}{'...' if len(scenes) > 20 else ''}
- Average scene duration: {float(fmt.get('duration', 1)) / max(len(scenes), 1):.1f}s
- Scene change frequency: {len(scenes) / max(float(fmt.get('duration', 1)), 1):.2f} scenes/sec

## Frame Analysis
- Key frames analyzed: {len(frame_stats)}
- Frame types found: {', '.join(set(str(f.get('pict_type', '?')) for f in frame_stats))}

Provide:
1. Summary of video structure (pacing, scene frequency)
2. Technical assessment (quality, encoding decisions)
3. Content structure analysis based on scene patterns
4. Any notable patterns or anomalies in the metadata
"""
    return prompt


def wait_for_server(server: str, timeout: int = 120) -> bool:
    """Wait until the llama.cpp server has a model loaded and ready."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            req = urllib.request.Request(f"{server}/v1/models")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
                if data.get("data") and len(data["data"]) > 0:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def call_llm(prompt: str, model: str = "", server: str = "", max_tokens: int = 2048) -> dict:
    """Send prompt to llama.cpp OpenAI-compatible endpoint."""
    url = f"{server}/v1/chat/completions"
    sampling = {"temperature": 0.3, "top_p": 0.9}
    if "gemma-4" in model.lower():
        sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    elif "qwen" in model.lower():
        sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
    payload = {
        "model": model or "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
        **sampling,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read())
    except Exception as e:
        return {"error": str(e)}


def format_result(result: dict) -> str:
    """Extract text from LLM response, handling reasoning templates."""
    if "error" in result:
        return f"Error: {result['error']}"
    try:
        msg = result["choices"][0]["message"]
        # Some models (Qwen3.5, etc.) put output in reasoning_content
        content = msg.get("content", "") or ""
        reasoning = msg.get("reasoning_content", "") or ""
        if reasoning and not content.strip():
            return reasoning
        if content.strip():
            return content
        return reasoning or json.dumps(result, indent=2)
    except (KeyError, IndexError):
        return json.dumps(result, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Analyze video using llama.cpp server")
    parser.add_argument("video", help="Path to video file")
    parser.add_argument("--model", default=MODEL, help="Model name (default: from LLAMA_MODEL env)")
    parser.add_argument("--server", default=SERVER_URL, help="Server URL (default: http://localhost:8080)")
    parser.add_argument("--scene-threshold", type=float, default=0.3,
                        help="Scene detection threshold (default: 0.3)")
    parser.add_argument("--max-scenes", type=int, default=100,
                        help="Maximum scene changes to report (default: 100)")
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="Max tokens for LLM response (default: 2048)")
    parser.add_argument("--raw", action="store_true", help="Output raw JSON from LLM")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"Error: video not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    print(f"[1/4] Extracting video metadata...")
    metadata = get_video_metadata(args.video)

    duration = float(metadata["format"].get("duration", 0))
    print(f"      Duration: {duration:.1f}s | "
          f"Size: {int(metadata['format'].get('size', 0)) // 1024 // 1024}MB")

    print(f"[2/4] Detecting scene changes (threshold={args.scene_threshold})...")
    scenes = detect_scenes(args.video, args.scene_threshold)
    scenes = scenes[:args.max_scenes]
    print(f"      Found {len(scenes)} scene changes")

    print(f"[3/4] Extracting frame statistics...")
    sample_times = [s["time"] for s in scenes[:20]]
    if not sample_times:
        sample_times = [0, duration / 3, duration * 2 / 3]
    frame_stats = extract_frame_stats(args.video, sample_times)

    print(f"[4/4] Waiting for server to be ready...")
    if not wait_for_server(args.server):
        print("Error: server did not become ready in time", file=sys.stderr)
        sys.exit(1)
    print(f"      Server ready, sending analysis request...")
    prompt = build_analysis_prompt(metadata, scenes, frame_stats)
    t0 = time.time()
    result = call_llm(prompt, args.model, args.server, args.max_tokens)
    elapsed = time.time() - t0

    if args.raw:
        print(json.dumps(result, indent=2))
    else:
        print(f"\n{'=' * 60}")
        print(format_result(result))
        print(f"{'=' * 60}")
        print(f"Analysis completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
