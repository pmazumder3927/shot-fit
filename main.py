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
from physics.aerodynamics import AeroParams, AeroFitter
from physics.calibration import CalibrationManager, CalibrationState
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
        default=None,
        help="Path to input video file (required unless using --calibrate)",
    )

    parser.add_argument(
        "--calibration",
        "-c",
        type=str,
        default=None,
        help="Path to camera calibration file (OpenCV YAML/XML, required unless using --calibrate)",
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

    # Aerodynamic fitting options
    parser.add_argument(
        "--fit-aero",
        action="store_true",
        help="Enable aerodynamic fitting (drag + Magnus effects)",
    )

    parser.add_argument(
        "--ball-mass",
        type=float,
        default=0.21,
        help="Ball mass in kg (default: 0.21 kg for FRC game piece)",
    )

    # Launcher settings (for calibration)
    parser.add_argument(
        "--flywheel-rpm",
        type=float,
        default=None,
        help="Flywheel RPM (for launcher calibration)",
    )

    parser.add_argument(
        "--flywheel-diameter",
        type=float,
        default=0.1016,
        help="Flywheel diameter in meters (default: 4 inches)",
    )

    parser.add_argument(
        "--hood-pitch",
        type=float,
        default=None,
        help="Hood pitch angle in degrees (for launcher calibration)",
    )

    # Calibration file
    parser.add_argument(
        "--calibration-state",
        type=str,
        default=None,
        help="Path to load/save calibration state JSON",
    )

    # Joint calibration mode
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run joint calibration on existing trajectory JSONs (requires --calibration-state)",
    )

    parser.add_argument(
        "--trajectory-jsons",
        type=str,
        nargs="+",
        default=None,
        help="Trajectory JSON files to use for joint calibration",
    )

    return parser.parse_args()


def run_joint_calibration(args) -> int:
    """Run joint calibration on existing trajectory JSONs.

    Args:
        args: Parsed command line arguments

    Returns:
        Exit code (0 for success)
    """
    if not args.calibration_state:
        print("Error: --calibration-state is required for joint calibration", file=sys.stderr)
        return 1

    if not args.trajectory_jsons:
        print("Error: --trajectory-jsons is required for joint calibration", file=sys.stderr)
        return 1

    # Load or create calibration manager
    cal_path = Path(args.calibration_state)
    if cal_path.exists():
        print(f"Loading existing calibration from {cal_path}...")
        manager = CalibrationManager.load(cal_path)
    else:
        print("Creating new calibration state...")
        manager = CalibrationManager()
        # Set ball parameters
        manager.state.aero.diameter_m = args.ball_diameter
        manager.state.aero.mass_kg = args.ball_mass
        # Set launcher parameters
        manager.state.launcher.flywheel_diameter_m = args.flywheel_diameter

    # Load trajectory JSONs
    print(f"\nLoading {len(args.trajectory_jsons)} trajectory files...")
    loaded = 0
    for json_path in args.trajectory_jsons:
        json_path = Path(json_path)
        if not json_path.exists():
            print(f"  Warning: File not found: {json_path}")
            continue

        record = manager.add_from_json(json_path)
        if record is not None:
            rpm = record.flywheel_rpm or "?"
            pitch = record.hood_pitch_deg or "?"
            print(f"  Loaded: {record.shot_id} (RPM={rpm}, pitch={pitch}°)")
            loaded += 1
        else:
            print(f"  Failed to load: {json_path}")

    if loaded < 2:
        print(f"\nError: Need at least 2 shots with launcher settings for joint calibration")
        print(f"  Each trajectory JSON must have 'launcher_settings' with 'flywheel_rpm'")
        return 1

    # Run joint calibration
    print(f"\nRunning joint calibration on {loaded} shots...")
    try:
        state = manager.fit_joint(verbose=True)
    except ValueError as e:
        print(f"\nError: {e}", file=sys.stderr)
        return 1

    # Save results
    manager.save(cal_path)
    print(f"\nCalibration saved to: {cal_path}")

    # Summary
    print("\n" + "=" * 50)
    print("CALIBRATION RESULTS")
    print("=" * 50)
    print(f"  Drag coefficient (Cd): {state.aero.drag_coefficient:.4f}")
    print(f"  Magnus coefficient (Cm): {state.aero.magnus_coefficient:.4f}")
    print(f"  Velocity efficiency (η): {state.launcher.velocity_efficiency:.4f}")
    print(f"  Global RMS: {state.global_residual_rms_m * 1000:.2f} mm")
    print(f"  Shots used: {state.num_shots_used}")

    return 0


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Handle joint calibration mode
    if args.calibrate:
        return run_joint_calibration(args)

    # Validate required arguments for video processing mode
    if args.video is None:
        print("Error: --video is required (unless using --calibrate mode)", file=sys.stderr)
        return 1
    if args.calibration is None:
        print("Error: --calibration is required (unless using --calibrate mode)", file=sys.stderr)
        return 1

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

    # Optional aerodynamic fitting
    aero_trajectory = None
    if args.fit_aero:
        print("\nFitting aerodynamic model...")

        # Load calibration state if provided
        base_aero = None
        if args.calibration_state and Path(args.calibration_state).exists():
            cal_state = CalibrationState.load(args.calibration_state)
            base_aero = cal_state.aero
            print(f"  Loaded calibration: Cd={base_aero.drag_coefficient:.3f}, "
                  f"Cm={base_aero.magnus_coefficient:.3f}")
        else:
            base_aero = AeroParams(
                diameter_m=args.ball_diameter,
                mass_kg=args.ball_mass,
            )

        aero_fitter = AeroFitter(config.physics, base_aero)
        aero_trajectory = aero_fitter.fit(
            session.times,
            session.positions,
            fit_spin=True,
            fit_drag=True,
            fit_magnus=True,
        )

        if aero_trajectory is not None:
            print(f"  Drag coefficient: {aero_trajectory.drag_coefficient:.3f}")
            print(f"  Magnus coefficient: {aero_trajectory.magnus_coefficient:.3f}")
            print(f"  Spin rate: {aero_trajectory.spin_magnitude_rpm:.0f} RPM")
            print(f"  R²: {aero_trajectory.r_squared:.6f}")
            print(f"  RMS residual: {aero_trajectory.residual_rms * 1000:.2f} mm")
            if aero_trajectory.vacuum_residual_rms is not None:
                print(f"  Vacuum RMS: {aero_trajectory.vacuum_residual_rms * 1000:.2f} mm")
                improvement = (1 - aero_trajectory.residual_rms / aero_trajectory.vacuum_residual_rms) * 100
                print(f"  Improvement: {improvement:.1f}%")
        else:
            print("  Aerodynamic fitting failed")

    # Build launcher settings if provided
    launcher_settings = None
    if args.flywheel_rpm is not None or args.hood_pitch is not None:
        launcher_settings = {
            "flywheel_rpm": args.flywheel_rpm,
            "flywheel_diameter_m": args.flywheel_diameter,
            "hood_pitch_deg": args.hood_pitch,
        }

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
        aero_trajectory=aero_trajectory,
        launcher_settings=launcher_settings,
    )

    # Save to calibration state if requested
    if args.calibration_state and aero_trajectory is not None:
        cal_path = Path(args.calibration_state)
        if cal_path.exists():
            cal_manager = CalibrationManager.load(cal_path)
        else:
            cal_manager = CalibrationManager()

        # Add this trajectory to calibration
        shot_id = Path(args.video).stem
        cal_manager.add_trajectory(
            shot_id=shot_id,
            video_path=args.video,
            times=session.times,
            positions=session.positions,
            flywheel_rpm=args.flywheel_rpm,
            hood_pitch_deg=args.hood_pitch,
        )
        cal_manager.save(cal_path)
        print(f"  Added to calibration: {cal_path}")

    print("Done!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
