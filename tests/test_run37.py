"""用真实 rustypot 封包对伪终端做完整切换和故障测试，不访问机械臂。"""

import csv
import io
import os
import pty
import select
import threading
import unittest
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import upright_control as uc
import upright_report as report
import upright_station as st


class Clock:
    """模拟主机的单调时钟。sleep 直接推进纳秒计数，所以回放无需等候真实时间。"""

    def __init__(self, epoch_ns):
        self.now = epoch_ns

    def monotonic_ns(self):
        return self.now

    def monotonic(self):
        return self.now / 1e9

    def sleep(self, seconds):
        self.now += round(seconds * 1e9)


class VirtualArm:
    def __init__(self, missing=None, emulate_position=False, auto_enable=False):
        self.missing = missing
        self.emulate_position = emulate_position
        self.auto_enable = auto_enable
        self.registers = {
            i: {
                3: 777,
                9: 200,
                11: 3900,
                30: 1,
                31: 0x0803,
                40: 1,
                56: 2000 + i,
                62: 74,
                63: 32,
                69: 0x8003,
            }
            for i in range(1, 7)
        }
        self.requests = []
        self.master, self.slave = pty.openpty()
        self.port = os.ttyname(self.slave)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.respond, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)
        os.close(self.master)
        os.close(self.slave)

    def respond(self):
        while not self.stop.is_set():
            if not select.select([self.master], [], [], 0.02)[0]:
                continue
            data = os.read(self.master, 4)
            while len(data) < 4:
                data += os.read(self.master, 4 - len(data))
            while len(data) < data[3] + 4:
                data += os.read(self.master, data[3] + 4 - len(data))
            self.requests.append(data)
            if self.emulate_position and data[4] == 0x83:
                addr, size = data[5:7]
                for index in range(7, len(data) - 1, size + 1):
                    motor_id = data[index]
                    value = int.from_bytes(data[index + 1 : index + 1 + size], "little")
                    self.registers[motor_id][addr] = value
                    if addr == 42:
                        self.registers[motor_id][56] = value
                        if self.auto_enable:
                            self.registers[motor_id][40] = 1
                continue
            if data[4] not in (0x02, 0x82):
                continue
            address, size = data[5:7]
            for motor_id in data[7:-1] if data[4] == 0x82 else [data[2]]:
                if motor_id == self.missing:
                    continue
                table = self.registers[motor_id]
                payload = table.get(address, 0).to_bytes(size, "little")
                if (address, size) == (62, 2):
                    payload = bytes((table[62], table[63]))
                if (address, size) == (56, 15):
                    payload = b"".join(
                        table.get(k, 0).to_bytes(n, "little")
                        for k, n in (
                            (56, 2),
                            (58, 2),
                            (60, 2),
                            (62, 1),
                            (63, 1),
                            (64, 1),
                            (65, 1),
                            (66, 1),
                            (67, 2),
                            (69, 2),
                        )
                    )
                body = bytes([motor_id, len(payload) + 2, 0]) + payload
                os.write(self.master, b"\xff\xff" + body + bytes([~sum(body) & 255]))


class WireTest(unittest.TestCase):
    def setUp(self):
        self.dev = VirtualArm(emulate_position=True, auto_enable=True)
        self.addCleanup(self.dev.close)
        self.report = st.sh.read_json(uc.BASE / "run33" / "before.json")
        for k, m in self.report["motors"].items():
            raw = m["homing_offset"]
            self.dev.registers[int(k)].update(
                {
                    9: m["min_position_limit"],
                    11: m["max_position_limit"],
                    18: m["phase"],
                    19: 44,
                    31: abs(raw) | (2048 if raw < 0 else 0),
                    40: 0,
                    33: 0,
                    44: 0,
                    55: 1,
                    56: m["present_position"],
                    60: 0,
                    62: 125,
                    69: 0,
                }
            )
        self.robot = st.sh.PositionFollower(
            SimpleNamespace(
                port=self.dev.port, serial_profile=st.fp.ac.REFERENCE, max_tracking_deg=3.0
            )
        )
        self.robot.connect()
        self.addCleanup(self.robot.disconnect)
        self.history = []
        self.audit = {}
        self.lower = Event()
        self.log = io.StringIO()
        self.travel = io.StringIO()
        self.held = False
        self.op = st.fp.es.Operator()

        def progress(row):
            self.history.append(row["phase"])
            if row["phase"] == "clear":
                self.lower.set()

        def support(reason):
            self.assertEqual([v[40] for v in self.dev.registers.values()], [1] * 5 + [0])
            self.held = True

        self.op.progress = progress
        self.op.wait_for_support = support

    def run_session(self, inject="", *, tuning=uc.JOINT_GAINS, cue=None, automatic=False, trial=None):
        if automatic and trial is None:
            trial = st.fr.WIDE if tuning == st.fr.WIDE.tuning else st.fr.SHORT
        session = st.Session(
            self.log, self.audit, push=not automatic, tuning=tuning, cue=cue, trial=trial
        )
        if session.anchor:
            self.report = st.sh.read_json(session.anchor)
            for k, m in self.report["motors"].items():
                self.dev.registers[int(k)][56] = m["present_position"]
        clock = Clock(10**12)
        old = self.robot.read_sts_feedback
        index = 0

        def read():
            nonlocal index
            frames = old()
            if self.dev.registers[1][33] != 2:
                index += 1
                if inject == "status" and index == 24:
                    key = uc.JOINTS[1]
                    frames[key] = replace(frames[key], status=4)
                return frames
            step = session.frame_count
            for i, j in enumerate(uc.JOINTS, 1):
                data = self.dev.registers[i]
                f = frames[j]
                q = (f.position + self.robot.calibration[j].homing_offset) % 4096
                u = data[44]
                temp = 30
                if i == 2:
                    if inject == "stop" and step == 110:
                        self.op.stop.set()
                    if inject == "timeout" and step == 123:
                        clock.sleep(0.012)
                if inject == "all_axes" and step > 1100:
                    extent = (45, 115, 60, 42, 45)[i - 1]
                    bias = max(0, min(extent, (step - 1100) // 4, (2400 - step) // 5))
                    data[56] = data[42] + bias
                    q = (data[56] + self.robot.calibration[j].homing_offset) % 4096
                if isinstance(inject, dict) and step > 1030:
                    cue.end.set()
                frames[j] = replace(
                    f,
                    position=q % 4096,
                    temperature_c=temp,
                    load_word=u,
                    current_raw=inject[step, i]
                    if isinstance(inject, dict) and (step, i) in inject
                    else 331
                    if inject == "pan_spike" and i == 1 and step == 745
                    else round(((u & 1023) / 30) ** 2 * 0.5),
                )
            return frames

        with (
            patch.object(st, "time", clock),
            patch.object(st.fp, "time", clock),
            patch.object(st.sh, "time", clock),
            patch.object(self.robot, "read_sts_feedback", read),
        ):
            st.fp.execute(self.robot, self.report, self.op, self.lower, self.travel, station=session)
        return session

    def clean(self, *, wide=False, whole=False):
        for m in self.dev.registers.values():
            self.assertEqual((m[33], m[40], m[44], m[55]), (0, 0, 0, 1))
        writes = [w for w in self.dev.requests if w[4] == 0x83]
        current = False
        on = False
        for w in writes:
            self.assertEqual(list(w[7 : -1 : 1 + w[6]]), st.IDS)
            addr = w[5]
            self.assertIn(addr, (33, 40, 42, 44))
            if addr == 33:
                self.assertFalse(on)
                current = w[8] == 2
            elif addr == 40:
                on = bool(w[8])
            elif addr == 42:
                self.assertFalse(current)
                on = True
            else:
                self.assertTrue(current)
                vals = [int.from_bytes(w[i : i + 2], "little") for i in range(8, len(w) - 1, 3)]
                self.assertTrue(
                    all(
                        0 <= v <= lim or 1024 < v <= 1024 + lim
                        for v, lim in zip(
                            vals,
                            (1000,) * 5 if whole else (40, 91, 60, 40, 40) if wide else uc.LIMITS,
                            strict=True,
                        )
                    )
                )
        return writes

    def test_unlimited_push_and_replay(self):
        cue = st.WholeArmCue()
        called = []
        progress = self.op.progress

        def watch(row):
            progress(row)
            if row.get("hold_stage") == "explore":
                called.append(1)
                if len(called) == 803:
                    cue.end.set()
                if len(called) > 820:
                    self.fail("END 未结束")

        self.op.progress = watch
        config = uc.Run37Gains()
        self.run_session("all_axes", tuning=config, cue=cue)
        self.clean(whole=True)
        self.assertTrue(self.lower.is_set() and self.held)
        self.assertGreater((cue.t_end - cue.t_start) * 1e-9, 32.0)
        self.assertEqual(self.audit["profile"], "whole_arm_37")
        logs = [x for x in csv.DictReader(io.StringIO(self.log.getvalue())) if x["pass_id"] == "2"]
        self.assertEqual(report.replay(logs, self.audit["reference_deg"], config), len(logs))
        self.assertTrue((np.ptp(report.q_matrix(logs, "angle_deg"), axis=0) > 3).all())
        self.assertEqual(np.sum(report.q_matrix(logs, "clipped")), 0)
        self.assertNotIn("remove", self.history)
        self.assertEqual(
            self.audit["passes"][0]["gripperframe_target_m"],
            self.audit["passes"][1]["gripperframe_target_m"],
        )
        target = np.array([[float(r[f"target_{a}_m"]) for a in "xyz"] for r in logs])
        np.testing.assert_equal(np.ptp(target, axis=0), np.zeros(3))
        q = report.q_matrix(logs, "angle_deg")
        fk = report.tip_track(q, self.audit["reference_deg"])
        np.testing.assert_allclose(
            [float(r["tip_error_mm"]) for r in logs], np.linalg.norm(fk, axis=1), atol=1e-9
        )
        self.assertGreater(np.max(np.linalg.norm(fk, axis=1)), 1.0)

    def failure(self, inject, kind):
        with self.assertRaises(kind):
            self.run_session(inject, tuning=uc.Run37Gains(), cue=st.WholeArmCue())
        self.clean(whole=True)
        self.assertNotIn("push", self.history)
        self.assertNotIn("lower", self.history)

    def test_no_recapture_overcurrent(self):
        self.failure("pan_spike", st.HardwareStop)
        self.assertFalse(self.held)

    def test_elbow_current_in_push(self):
        # 复现 run37 的 110.5、104 mA 两拍。再输入连续的 195 mA 和 104 mA，直到 −201.5 mA 才停发。
        with self.assertRaises(st.HardwareStop):
            self.run_session(
                {
                    (1001, 3): 17,
                    (1002, 3): 16,
                    (1003, 3): 30,
                    (1004, 3): 30,
                    (1005, 3): 16,
                    (1006, 3): 32799,
                },
                tuning=uc.Run37Gains(),
                cue=st.WholeArmCue(),
            )
        last = list(csv.DictReader(io.StringIO(self.log.getvalue())))[-1]
        self.assertEqual((last["phase"], last["frame"], last["written_ns"]), ("push", "505", ""))
        self.clean(whole=True)

    def test_elbow_single_peak(self):
        with self.assertRaises(st.HardwareStop):
            self.run_session({(1001, 3): 31}, tuning=uc.Run37Gains(), cue=st.WholeArmCue())
        last = list(csv.DictReader(io.StringIO(self.log.getvalue())))[-1]
        self.assertEqual((last["phase"], last["frame"], last["written_ns"]), ("push", "500", ""))
        self.clean(whole=True)

    def test_five_axis_feedback_threshold(self):
        read = self.robot.read_sts_feedback
        baseline = read()
        for joint in uc.JOINTS:
            for pwm in (False, True):
                frames = {
                    j: replace(
                        f, position=(f.position + self.robot.calibration[j].homing_offset) % 4096
                    )
                    if pwm
                    else f
                    for j, f in baseline.items()
                }
                for raw in (16, 17, 30, 32798, 31, 32799):
                    with self.subTest(joint=joint, pwm=pwm, raw=raw):
                        frames[joint] = replace(frames[joint], current_raw=raw)
                        with patch.object(self.robot, "read_sts_feedback", return_value=frames):
                            if (raw & 32767) == 31:
                                with self.assertRaisesRegex(st.HardwareStop, f"{joint} .*200 mA"):
                                    st.read(self.robot, pwm=pwm)
                            else:
                                st.read(self.robot, pwm=pwm)

    def test_balance_and_check_share_feedback_threshold(self):
        self.failure({(110, 2): 30, (745, 3): 16, (746, 3): 17, (747, 5): 31}, st.HardwareStop)
        last = list(csv.DictReader(io.StringIO(self.log.getvalue())))[-1]
        self.assertEqual((last["phase"], last["frame"], last["written_ns"]), ("balance", "246", ""))
        self.assertEqual(self.audit["feedback_trip_ma"], 200.0)

    def test_stop(self):
        self.failure("stop", InterruptedError)

    def test_alarm(self):
        self.failure("status", RuntimeError)

    def test_timeout(self):
        self.failure("timeout", RuntimeError)


class ResponseTest(unittest.TestCase):
    def test_high_speed_blends_back_to_baseline_and_stops_scaling(self):
        ref = np.array([0.0, -47.0, -39.0, 40.0, -19.0])
        for sign in (-1.0, 1.0):
            for rate, ratio in [(12.0, 0.5), (40.0, None), (55.0, 1.0)]:
                values = []
                for cfg in (uc.WholeArmGains(), uc.Run34Gains()):
                    c = st.make_law(ref, tuning=cfg)
                    q = ref + sign * 6.0
                    c.old = q.copy()
                    c.velocity.fill(np.radians(sign * rate) * (1.0 + uc.DT / 0.030))
                    _, _, _, f = c.outer(q, 0)
                    values.append(f + c.extra)
                factor = values[1] / values[0]
                if ratio is not None:
                    np.testing.assert_allclose(factor, ratio)
                else:
                    self.assertTrue(((factor > 0.5) & (factor < 1.0)).all())

    def test_same_real_trace_measures_zero_change_against_itself(self):
        from measure_session import measure

        identity = measure(uc.BASE / "run33", save=False)
        self.assertEqual(identity["matched"], 1)
        self.assertAlmostEqual(identity["median_speed_change_pct"], 0, places=6)

    def test_both_directions_no_scale_on_gravity_or_estimator(self):
        ref = np.array([0.0, -47, -39, 40, -19])
        for side in [-1.0, 1.0]:
            old = st.make_law(ref, tuning=uc.WholeArmGains())
            new = st.make_law(ref, tuning=uc.Run34Gains())
            for k in range(126):
                a = ref + side * k * 0.04
                _, _, g0, f0 = old.outer(a, 4_000_000 * k)
                _, _, g1, f1 = new.outer(a, 4_000_000 * k)
                self.assertEqual(g0, g1)
                np.testing.assert_allclose(old.velocity, new.velocity)
                if k > 25:
                    np.testing.assert_allclose(f1 + new.extra, 0.50 * (f0 + old.extra), atol=1e-10)
                if k == 0:
                    np.testing.assert_allclose(f1 + new.extra, f0 + old.extra)
            for k in range(126, 181):
                a = ref + side * (250 - k) * 0.04
                _, _, g0, f0 = old.outer(a, 4_000_000 * k)
                _, _, g1, f1 = new.outer(a, 4_000_000 * k)
                self.assertEqual(g0, g1)
                np.testing.assert_allclose(old.velocity, new.velocity)
            self.assertGreater(np.linalg.norm(f1 - f0), 0.01)
            np.testing.assert_allclose(new.reference, ref)

    def test_reference_does_not_drift(self):
        ref = np.array([0.0, -47, -39, 40, -19])
        old = st.make_law(ref, tuning=uc.WholeArmGains())
        new = st.make_law(ref, tuning=uc.Run34Gains())
        for k in range(150):
            q = ref.copy()
            q[[0, 4]] += uc.DEG * (k % 2)
            _, _, g0, f0 = old.outer(q, k * 4_000_000)
            _, _, g1, f1 = new.outer(q, k * 4_000_000)
            self.assertEqual(g0, g1)
            np.testing.assert_allclose(f1 + new.extra, f0 + old.extra)
            self.assertTrue(all(f1[i] + new.extra[i] == 0 for i in (0, 4)))
