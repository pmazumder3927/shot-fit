#!/usr/bin/env python3
"""Ball trajectory tracking CLI.

Track a yellow ball through slow-motion video using AprilTags for 3D
reconstruction, then fit a parabolic trajectory for ballistic analysis.
"""

import argparse
import sys
from pathlib import Path

import cv2

from calibration.camera import CameraCalibration
from config import Config, DEFAULT_CONFIG
from output.json_export import TrajectoryExporter
from physics.parabola import ParabolaFitter
from physics.trajectory import TrajectoryAnalyzer
from tracking.tracker import BallTracker


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Track ball trajectory through video using AprilTags",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--video",
        "-v",
        type=str,
        required=True,
        help="Path to input video file",
    )

    parser.add_argument(
        "--calibration",
        "-c",
        type=str,
        required=True,
        help="Path to camera calibration file (OpenCV YAML/XML)",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="trajectory.json",
        help="Path to output JSON file",
    )

    parser.add_argument(
        "--tag-size",
        type=float,
        default=0.1651,
        help="AprilTag body size in meters (default: 6.5 inches)",
    )

    parser.add_argument(
        "--ball-diameter",
        type=float,
        default=0.14986,
        help="Ball diameter in meters (default: 5.9 inches)",
    )

    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Show visualization window during processing",
    )

    parser.add_argument(
        "--save-video",
        type=str,
        default=None,
        help="Path to save annotated video (optional)",
    )

    parser.add_argument(
        "--fix-gravity",
        action="store_true",
        default=True,
        help="Fix gravity at 9.81 m/s² during fitting",
    )

    parser.add_argument(
        "--float-gravity",
        action="store_true",
        help="Let gravity float during fitting (for validation)",
    )

    parser.add_argument(
        "--hsv-lower",
        type=int,
        nargs=3,
        default=[20, 100, 100],
        metavar=("H", "S", "V"),
        help="Lower HSV threshold for yellow ball detection",
    )

    parser.add_argument(
        "--hsv-upper",
        type=int,
        nargs=3,
        default=[40, 255, 255],
        metavar=("H", "S", "V"),
        help="Upper HSV threshold for yellow ball detection",
    )

    parser.add_argument(
        "--landing-height",
        type=float,
        default=0.0,
        help="Z coordinate of landing plane in meters",
    )

    return parser.parse_args()


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Validate inputs
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}", file=sys.stderr)
        return 1

    calibration_path = Path(args.calibration)
    if not calibration_path.exists():
        print(
            f"Error: Calibration file not found: {calibration_path}",
            file=sys.stderr,
        )
        return 1

    # Load camera calibration
    print(f"Loading calibration from {calibration_path}...")
    try:
        calibration = CameraCalibration.from_opencv_file(calibration_path)
        print(f"  Focal length: {calibration.focal_length:.1f} px")
        print(f"  Principal point: ({calibration.cx:.1f}, {calibration.cy:.1f})")
    except Exception as e:
        print(f"Error loading calibration: {e}", file=sys.stderr)
        return 1

    # Configure settings
    config = Config()
    config.apriltag.tag_size_m = args.tag_size
    config.ball.diameter_m = args.ball_diameter
    config.ball.hsv_lower = tuple(args.hsv_lower)
    config.ball.hsv_upper = tuple(args.hsv_upper)
    config.physics.fix_gravity = args.fix_gravity and not args.float_gravity

    # Initialize tracker
    print(f"\nProcessing video: {video_path}")
    tracker = BallTracker(calibration, config)

    # Setup video writer if saving
    video_writer = None
    if args.save_video:
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            args.save_video, fourcc, fps, (width, height)
        )

    # Progress callback
    def progress_callback(current: int, total: int) -> None:
        if current % 30 == 0 or current == total - 1:
            pct = 100.0 * current / total
            print(f"\r  Processing: {current}/{total} frames ({pct:.1f}%)", end="")

    # Process video
    try:
        # Open video for visualization
        cap = None
        if args.visualize or video_writer:
            cap = cv2.VideoCapture(str(video_path))

        session = tracker.process_video(
            video_path,
            args.ball_diameter,
            progress_callback=progress_callback,
        )
        print()  # Newline after progress

        # Visualization loop (if enabled)
        if args.visualize or video_writer:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for result in session.results:
                ret, frame = cap.read()
                if not ret:
                    break

                vis_frame = tracker.visualize_frame(frame, result)

                if video_writer:
                    video_writer.write(vis_frame)

                if args.visualize:
                    cv2.imshow("Ball Tracking", vis_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break

            if cap:
                cap.release()
            if args.visualize:
                cv2.destroyAllWindows()

    finally:
        if video_writer:
            video_writer.release()

    # Report tracking results
    valid_count = len(session.valid_positions)
    total_count = len(session.results)
    print(f"\nTracking complete:")
    print(f"  Total frames: {total_count}")
    print(f"  Valid 3D positions: {valid_count}")
    print(f"  Detection rate: {100.0 * valid_count / total_count:.1f}%")

    if valid_count < 5:
        print("\nError: Not enough valid positions for trajectory fitting")
        print("  Need at least 5 points, got", valid_count)
        return 1

    # Fit trajectory
    print("\nFitting trajectory...")
    fitter = ParabolaFitter(config.physics)
    trajectory = fitter.fit_with_outlier_rejection(
        session.times,
        session.positions,
        session.confidences,
    )

    if trajectory is None:
        print("Error: Trajectory fitting failed", file=sys.stderr)
        return 1

    print(f"  Initial position: ({trajectory.initial_position[0]:.3f}, "
          f"{trajectory.initial_position[1]:.3f}, "
          f"{trajectory.initial_position[2]:.3f}) m")
    print(f"  Initial velocity: ({trajectory.initial_velocity[0]:.3f}, "
          f"{trajectory.initial_velocity[1]:.3f}, "
          f"{trajectory.initial_velocity[2]:.3f}) m/s")
    print(f"  Fitted gravity: {trajectory.gravity:.3f} m/s²")
    print(f"  R²: {trajectory.r_squared:.6f}")
    print(f"  RMS residual: {trajectory.residual_rms * 1000:.2f} mm")

    # Analyze trajectory
    print("\nAnalyzing trajectory...")
    analyzer = TrajectoryAnalyzer(landing_height_m=args.landing_height)
    analysis = analyzer.analyze(trajectory)

    print(f"  Launch speed: {analysis.launch_speed_mps:.2f} m/s")
    print(f"  Launch angle: {analysis.launch_angle_deg:.1f}°")
    print(f"  Apex height: {analysis.apex_position_m[2]:.3f} m")
    print(f"  Time to apex: {analysis.apex_time_s:.3f} s")

    if analysis.flight_time_s is not None:
        print(f"  Flight time: {analysis.flight_time_s:.3f} s")
    if analysis.horizontal_range_m is not None:
        print(f"  Horizontal range: {analysis.horizontal_range_m:.3f} m")

    # Export to JSON
    print(f"\nExporting to {args.output}...")
    exporter = TrajectoryExporter()
    exporter.export(
        args.output,
        session,
        trajectory,
        analysis,
        ball_diameter_m=args.ball_diameter,
        tag_size_m=args.tag_size,
    )
    print("Done!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
