"""Video metadata utilities for detecting slow-motion and other properties."""

import json
import subprocess
from pathlib import Path
from typing import Optional, Tuple


def detect_slowmo_factor(video_path: str | Path) -> Tuple[float, Optional[str]]:
    """Detect slow-motion factor from video metadata.

    For slow-motion videos (especially from iPhones), the video stream
    contains frames at the recording rate (e.g., 240fps) but the container
    specifies playback at a slower rate (e.g., 30fps).

    Args:
        video_path: Path to video file

    Returns:
        (slowmo_factor, detection_method) where:
        - slowmo_factor: recording_fps / playback_fps (1.0 if not slow-mo)
        - detection_method: Description of how it was detected, or None if failed
    """
    video_path = Path(video_path)

    # Try ffprobe first (most reliable)
    result = _detect_with_ffprobe(video_path)
    if result is not None:
        return result

    # Fallback: try to detect from OpenCV frame timing
    result = _detect_with_opencv(video_path)
    if result is not None:
        return result

    return 1.0, None


def _detect_with_ffprobe(video_path: Path) -> Optional[Tuple[float, str]]:
    """Detect slow-mo using ffprobe."""
    try:
        # Get detailed stream info
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            "-show_format",
            str(video_path),
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10,
        )

        if result.returncode != 0:
            return None

        data = json.loads(result.stdout)

        # Find video stream
        video_stream = None
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "video":
                video_stream = stream
                break

        if video_stream is None:
            return None

        # Method 1: Compare avg_frame_rate with r_frame_rate
        # avg_frame_rate is often the actual recording rate
        # r_frame_rate is the container/playback rate
        avg_fps = _parse_frame_rate(video_stream.get("avg_frame_rate", "0/1"))
        r_fps = _parse_frame_rate(video_stream.get("r_frame_rate", "0/1"))

        if avg_fps > 0 and r_fps > 0 and avg_fps > r_fps * 1.5:
            factor = avg_fps / r_fps
            return factor, f"ffprobe: avg_frame_rate={avg_fps:.1f}, r_frame_rate={r_fps:.1f}"

        # Method 2: Check nb_frames vs duration
        # For slow-mo, frame count suggests high fps but duration suggests low fps
        nb_frames = int(video_stream.get("nb_frames", 0))
        duration = float(video_stream.get("duration", 0))

        if nb_frames > 0 and duration > 0:
            actual_fps = nb_frames / duration

            # Compare with reported playback fps
            if r_fps > 0 and actual_fps > r_fps * 1.5:
                factor = actual_fps / r_fps
                return factor, f"ffprobe: {nb_frames} frames / {duration:.2f}s = {actual_fps:.1f}fps, playback={r_fps:.1f}fps"

        # Method 3: Look for Apple-specific metadata
        # iPhone slow-mo videos have specific metadata
        format_tags = data.get("format", {}).get("tags", {})
        if "com.apple.quicktime.creationdate" in format_tags:
            # This is an Apple video, check for high frame rate
            if avg_fps >= 120:
                # Assume standard 30fps playback for iPhone
                playback_fps = 30.0
                if r_fps > 0 and r_fps < 60:
                    playback_fps = r_fps
                factor = avg_fps / playback_fps
                if factor > 1.5:
                    return factor, f"Apple video: {avg_fps:.0f}fps recording, assuming {playback_fps:.0f}fps playback"

        # Method 4: Just use avg vs r if significantly different
        if avg_fps > 0 and r_fps > 0:
            # Sometimes avg is recording rate and r is playback
            if abs(avg_fps - r_fps) > 10 and avg_fps > r_fps:
                factor = avg_fps / r_fps
                if factor > 1.2:
                    return factor, f"ffprobe: detected {avg_fps:.1f}fps / {r_fps:.1f}fps"

        return None

    except (subprocess.TimeoutExpired, FileNotFoundError, json.JSONDecodeError):
        return None
    except Exception:
        return None


def _detect_with_opencv(video_path: Path) -> Optional[Tuple[float, str]]:
    """Detect slow-mo using OpenCV frame timing analysis."""
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None

        # Get basic properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Try to get actual frame timestamps
        # Read first few frames and measure actual timing
        timestamps = []
        for i in range(min(100, frame_count)):
            ret = cap.grab()
            if not ret:
                break
            # Get timestamp in milliseconds
            ts = cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamps.append(ts)

        cap.release()

        if len(timestamps) < 10:
            return None

        # Calculate actual frame intervals
        intervals = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
        avg_interval_ms = sum(intervals) / len(intervals)

        if avg_interval_ms <= 0:
            return None

        # Actual FPS based on frame timestamps
        actual_fps = 1000.0 / avg_interval_ms

        # Compare with reported FPS
        if fps > 0 and actual_fps > fps * 1.5:
            factor = actual_fps / fps
            return factor, f"OpenCV: actual interval suggests {actual_fps:.1f}fps, reported {fps:.1f}fps"

        return None

    except Exception:
        return None


def _parse_frame_rate(rate_str: str) -> float:
    """Parse frame rate string like '30/1' or '30000/1001' to float."""
    try:
        if "/" in rate_str:
            num, den = rate_str.split("/")
            num, den = float(num), float(den)
            if den > 0:
                return num / den
        return float(rate_str)
    except (ValueError, ZeroDivisionError):
        return 0.0


def get_video_info(video_path: str | Path) -> dict:
    """Get comprehensive video information.

    Args:
        video_path: Path to video file

    Returns:
        Dictionary with video properties
    """
    import cv2

    video_path = Path(video_path)
    info = {
        "path": str(video_path),
        "exists": video_path.exists(),
    }

    if not video_path.exists():
        return info

    # OpenCV info
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        info["opencv"] = {
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "duration_s": cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
            if cap.get(cv2.CAP_PROP_FPS) > 0
            else 0,
        }
        cap.release()

    # Slow-mo detection
    slowmo_factor, detection_method = detect_slowmo_factor(video_path)
    info["slowmo"] = {
        "factor": slowmo_factor,
        "detection_method": detection_method,
        "is_slowmo": slowmo_factor > 1.1,
    }

    return info
