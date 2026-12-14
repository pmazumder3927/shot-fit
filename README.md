# shot-fit

film a ball leaving a shooter, find out what the shooter actually did. built for FRC-style flywheel launchers.

- **one camera, no rig.** AprilTags (tag36h11) in one plane give the camera pose, and the ball's
  known diameter gives depth from its apparent size. it finds the ball by HSV color (yellow by default).
- **fits physics, not just a curve.** a 3D parabola with outlier rejection (gravity fixed or
  floating), and optionally an ODE model with drag and Magnus lift that also estimates spin. you
  get launch speed, angle, apex and range, plus the residuals.
- **calibrates the launcher across shots.** tag each shot with flywheel RPM and hood pitch, and a
  joint fit over two or more shots solves for drag, Magnus and flywheel velocity efficiency.

## quickstart

```sh
pip install -r requirements.txt    # python 3.10+
python run_gui.py                  # the GUI
python main.py --video shot.mp4 --calibration camera.yaml --fit-aero \
    --flywheel-rpm <rpm> --hood-pitch <deg> --output shot1.json
python main.py --calibrate --calibration-state launcher.json --trajectory-jsons shot1.json shot2.json
```

You bring the camera intrinsics: an OpenCV YAML/XML file with a camera matrix and, ideally,
distortion coefficients (the GUI also reads JSON). `python main.py --help` lists the rest: tag
size, ball diameter and mass, HSV range, landing height, annotated video output.

## the GUI

PyQt6 app with a video player and four tabs: a detection tuner (HSV mask, morphed mask, candidates
and why each was rejected), a 3D view of raw points against the fitted curves, results, and a log.
Click the ball in the video to pick its color. It reads the slow-mo factor from the video metadata
(using `ffprobe` when available) and rescales time before fitting; the CLI has no slow-mo setting,
so use the GUI for slow-mo clips. It can also simulate a shot from RPM and pitch, run the joint
calibration, and export JSON or an annotated video.

## layout

- `detection/` — ball (`ball.py`) and AprilTag (`apriltag.py`) detection
- `tracking/` — per-frame tracking and 2D → 3D reconstruction
- `physics/` — parabola fit, aero simulation and fit, flywheel + hood launcher model, joint calibration
- `calibration/` — camera intrinsics loader
- `gui/`, `output/` (JSON export), `utils/` (slow-mo detection), `config.py` (defaults)

Defaults assume a 5.9 in, 0.21 kg ball, 6.5 in tags and a 4 in flywheel; change them in the GUI or with flags.
