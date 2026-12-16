"""给 robot 环境的五轴位置采集适配器。只由显式选择 --serial-profile 的 collect 调用。"""

import json
from types import SimpleNamespace

import rustypot

from arm import JOINTS, check_delta
from current_feedback import read_sts_frames
from first_connect import DEFINITION, DEG_PER_COUNT, MODEL_NUMBER, relative_deg


class PositionFollower:
    """复用 arm.stream 的角度约定和控制循环，只在 RAM 写目标位置和使能。"""

    def __init__(self, args):
        profile = json.loads(args.serial_profile.read_text(encoding="utf-8"))
        self.bus = self
        self.port = args.port
        self.baudrate = profile["baudrate"]
        self.max_tracking_deg = args.max_tracking_deg
        self.motors = {}
        self.calibration = {}
        for i, joint in enumerate(JOINTS, 1):
            m = profile["motors"][str(i)]
            if m.get("error") or m["model_number"] != MODEL_NUMBER or m["expected_joint"] != joint:
                raise ValueError(f"ID {i} 缺少匹配的 STS3215 记录")
            if m["angular_resolution"] != 1 or not 0 <= m["min_position_limit"] < m["max_position_limit"] < DEFINITION.resolution:
                raise ValueError(f"{joint} 的行程或分辨率不适用于单圈角度换算")
            self.motors[joint] = SimpleNamespace(id=i, model="sts3215")
            self.calibration[joint] = SimpleNamespace(range_min=m["min_position_limit"],
                                                      range_max=m["max_position_limit"],
                                                      homing_offset=m["homing_offset"], phase=m["phase"])

    def connect(self, *, timeout_s=.05):
        definitions = {m.id: DEFINITION for m in self.motors.values()}
        self.link = rustypot.Bus(self.port, self.baudrate, timeout_s, definitions)

    def disconnect(self, *, disable_torque=False):
        try:
            if disable_torque:
                self.disable_torque(JOINTS)
        finally:
            self.link.close()

    def resolution(self, model):
        return DEFINITION.resolution

    @property
    def is_calibrated(self):
        """比对设备和采集基准，不写回标定，也不推断模型零位。"""
        for register, field in (("model_number", MODEL_NUMBER), ("angular_resolution", 1),
                                ("min_position_limit", "range_min"), ("max_position_limit", "range_max"),
                                ("homing_offset", "homing_offset"), ("phase", "phase")):
            actual = self.sync_read(register, JOINTS, normalize=False, num_retry=2)
            for joint, value in actual.items():
                expected = field if isinstance(field, int) else getattr(self.calibration[joint], field)
                if value != expected:
                    raise ValueError(f"{joint} 的 {register} 与接机报告不一致")
        return True

    def _decode(self, name, joint, response, normalize):
        value, status = response
        if status:
            raise RuntimeError(f"{joint} 读取 {name} 时应答状态为 {status:#04x}")
        if normalize and name.lower() == "present_position":
            c = self.calibration[joint]
            return relative_deg(value, c.range_min, c.range_max)
        return value

    def read(self, name, joint, *, normalize=True, num_retry=0):
        raw = self.link.read_register_with_error(self.motors[joint].id, name.lower(), retries=num_retry)
        return self._decode(name, joint, raw, normalize)

    def sync_read(self, name, joints, *, normalize=True, num_retry=0):
        ids = [self.motors[j].id for j in joints]
        raw = self.link.sync_read_register_with_error(ids, name.lower(), retries=num_retry)
        return {j: self._decode(name, j, response, normalize) for j, response in zip(joints, raw, strict=True)}

    def read_sts_feedback(self):
        frames = read_sts_frames(self.link, [self.motors[j].id for j in JOINTS])
        return {j: frames[self.motors[j].id] for j in JOINTS}

    def feedback_angles(self, frames):
        return {j: self._decode("present_position", j, (f.position, f.status), True)
                for j, f in frames.items()}

    def _torque(self, joints, value, num_retry):
        ids = [self.motors[j].id for j in joints]
        self.link.sync_write_register(ids, "torque_enable", [value] * len(ids), retries=num_retry)
        states = self.sync_read("torque_enable", joints, normalize=False, num_retry=num_retry)
        if any(state != value for state in states.values()):
            raise RuntimeError(f"舵机使能回读与请求 {value} 不一致，实测 {states}")

    def enable_torque(self, joints):
        self._torque(joints, 1, 0)

    def disable_torque(self, joints, num_retry=0):
        self._torque(joints, 0, num_retry)

    def send_action(self, command):
        target = {j: command[f"{j}.pos"] for j in JOINTS}
        actual = self.sync_read("present_position", JOINTS)
        check_delta(target, actual, self.max_tracking_deg, "位置指令与编码器偏差")
        counts = []
        for j in JOINTS:
            c = self.calibration[j]
            raw = round(target[j] / DEG_PER_COUNT + (c.range_min + c.range_max) / 2)
            if not c.range_min <= raw <= c.range_max:
                raise ValueError(f"{j} 位置指令超出行程")
            counts.append(raw)
        self.link.sync_write_register([self.motors[j].id for j in JOINTS], "goal_position", counts)
        return command
