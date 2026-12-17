# SO-101 joint impedance control

[中文](README.md) · [Controller](controller/forearm_law.py) · [Hardware trace](runs/upright_current/run37) · [Third-party notices](THIRD_PARTY.md)

The arm yields when the operator pushes its forearm and returns to its original equilibrium after release. The controller runs five joints at a nominal 250 Hz using position feedback, gravity compensation and a current loop over the serial bus. The gripper motor stays disabled. The run37 profile smooths the increase in resistance during a forward push.

**[Download the run37 hardware demo](media/so101-run37-4k-mosaic.mp4)** · 4K portrait MP4 · 22.75 s · 66.6 MB · Pixelated background and original audio

![Gripper error and forearm displacement during a 125-second hardware trial](runs/upright_current/run37/gripper_returns.png)

The upper plot shows the gripper's distance from the fixed equilibrium. The lower plot shows the forward displacement of a marker on the forearm. In one unloaded trial, the gripper returned to within 5 mm for at least 200 ms after all 14 detected peaks. The largest excursion was 207.44 mm. The median time from a peak to the start of a sustained return within 10 mm was 0.922 s.

Positions are estimates from encoders and forward kinematics. There was no external measurement of applied force, release time or absolute positioning accuracy.

## Offline reproduction

Use Linux and Python 3.11. The following commands run without a connected robot.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./run_whole_arm.sh verify
./run_whole_arm.sh test -q
./run_whole_arm.sh simulate
```

The default command verifies the release files and replays 32,280 controller frames. The tests use pseudo-terminals. The simulation applies reference forces in MuJoCo. To regenerate the plot and event statistics, run `python tools/review_gripper_push.py runs/upright_current/run37`.

## Hardware scope

The bundled calibration belongs to one arm. Hardware mode requires an explicitly chosen serial port, compatible calibration, a low stable starting pose, and a local operator pressing START. Review the [hardware notes in Chinese](docs/hardware.md) before use. The recorded trial reached 104 mA. The controller's 200 mA feedback threshold was tested on the virtual bus.

## License

The original code, documentation and experimental data for reproducing the results are licensed under the [Apache License 2.0](LICENSE). The [SO-101 model](model/) retains its upstream license and attribution. The 4K hardware demo is provided for viewing and is excluded from the project license. See [third-party notices and license scope](THIRD_PARTY.md).
