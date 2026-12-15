# shot-fit

film a ball leaving a shooter, find out what the shooter actually did. frc-ish.

one camera. AprilTags (tag36h11) lying in one plane give the camera pose, the ball is found by HSV color (yellow by default), and its known diameter gives depth from how big it looks. then it fits a 3D parabola with outlier rejection and reports launch speed, angle, apex and range. `--fit-aero` also fits a drag + Magnus model and estimates spin.

if you tag each shot with flywheel RPM and hood pitch, a joint fit over two or more shots solves for drag, Magnus and flywheel velocity efficiency.

```sh
pip install -r requirements.txt    # python 3.10+
python run_gui.py

python main.py --video shot.mp4 --calibration camera.yaml --fit-aero \
    --flywheel-rpm <rpm> --hood-pitch <deg> --output shot1.json
python main.py --calibrate --calibration-state launcher.json --trajectory-jsons shot1.json shot2.json
```

you need your own camera intrinsics as an OpenCV YAML/XML file (the GUI also takes JSON). `python main.py --help` has the rest: tag size, ball diameter and mass, HSV range, landing height, annotated video output. defaults are a 5.9 in, 0.21 kg ball, 6.5 in tags and a 4 in flywheel.

the GUI (PyQt6) has an HSV tuner that shows why each candidate got rejected, a 3D view of points vs fitted curves, and click-to-pick ball color. it also reads the slow-mo factor from the video metadata (via `ffprobe` if it's installed) and rescales time before fitting. the CLI doesn't do that, so use the GUI for slow-mo clips.
