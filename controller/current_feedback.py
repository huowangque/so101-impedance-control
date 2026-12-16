"""STS 反馈报文与因果电流估计。驱动方向和模型关节正方向分开处理。"""

from collections import deque
from dataclasses import dataclass
import math


CURRENT_REVERSE_BIT = 1 << 15
CURRENT_MA_PER_COUNT = 6.5
PWM_REVERSE_BIT = 1 << 10


def decode_current_ma(raw: int) -> float:
    """保留原生方向位，禁止把第 15 位当成幅值。"""
    if type(raw) is not int or not 0 <= raw <= 0xFFFF:
        raise ValueError(f"电流寄存器应为无符号 16 位整数，收到 {raw!r}")
    magnitude = (raw & (CURRENT_REVERSE_BIT - 1)) * CURRENT_MA_PER_COUNT
    return -magnitude if raw & CURRENT_REVERSE_BIT else magnitude


def decode_load(raw: int) -> int:
    """兼容总线原始的 BIT10 符号幅值和 SDK 已解码的有符号占空比计数。"""
    if type(raw) is not int or not -1023 <= raw <= 2047:
        raise ValueError(f"无效的驱动输出 {raw!r}")
    if raw < PWM_REVERSE_BIT:
        return raw
    return -(raw & (PWM_REVERSE_BIT - 1))


@dataclass(frozen=True)
class STSFrame:
    position: int
    load_word: int
    voltage_v: float
    temperature_c: int
    status: int
    goal: int
    current_raw: int

    @property
    def load(self):
        return decode_load(self.load_word)


def read_sts_frames(link, ids):
    """一次 Sync Read 取地址 56–70，保留原始电流字和驱动字，不跨请求拼接。"""
    replies = link.sync_read_raw_with_error(ids, 56, 15, retries=0)
    frames = {}
    for motor_id, (buf, error) in zip(ids, replies, strict=True):
        if error or len(buf) != 15:
            raise RuntimeError(f"ID {motor_id} 反馈异常，状态 {error:#04x}，长度 {len(buf)}")
        # 单圈 SO-101 的 56、67 是位置计数。60 与 69 的方向位不同。
        frames[motor_id] = STSFrame(
            int.from_bytes(buf[0:2], "little"), int.from_bytes(buf[4:6], "little"),
            buf[6] / 10, buf[7], buf[9], int.from_bytes(buf[11:13], "little"),
            int.from_bytes(buf[13:15], "little"))
    return frames


def sign_by_load(current_ma, load):
    """只用驱动输出的方向。电流非零但驱动为零时没有可用的方向。"""
    if current_ma < 0:
        raise ValueError("已读到原生负电流，请核对电流方向来源")
    if not load:
        return None if current_ma else 0.
    return math.copysign(current_ma, load)


@dataclass(frozen=True)
class Estimate:
    instant_ma: float | None
    mean_ma: float | None
    samples: int
    age_ms: float


class CurrentFeedback:
    """同方向的最近若干个样本取均值。零码保留，换向、未知方向和超时清窗。"""

    def __init__(self, source="register", window=1, max_gap_ms=20.):
        if source not in ("register", "load"):
            raise ValueError("current_source 只能是 register 或 load")
        if type(window) is not int or window < 1 or not math.isfinite(max_gap_ms) or max_gap_ms <= 0:
            raise ValueError("电流平均窗口必须为正整数，允许的采样间隔必须为正")
        self.source = source
        self._history = deque(maxlen=window)
        self._gap_ns = max_gap_ms * 1e6
        self._direction = 0
        self._time = None

    def update(self, t_ns, current_ma, load=None):
        if not math.isfinite(current_ma):
            raise ValueError("电流须为有限数值")
        if self._time is not None:
            if t_ns <= self._time:
                raise ValueError("电流时间戳必须递增")
            if t_ns - self._time > self._gap_ns:
                self._history.clear()
        self._time = t_ns
        if self.source == "load":
            if load is None:
                raise ValueError("驱动定向需要同一帧的 Present_Load")
            load = decode_load(load)
            signed = sign_by_load(current_ma, load)
            direction = int(load > 0) - int(load < 0)
        else:
            signed = current_ma
            direction = int(signed > 0) - int(signed < 0) if signed else self._direction
        if direction != self._direction or not direction:
            self._history.clear()
        self._direction = direction
        if signed is None:
            return Estimate(None, None, 0, 0.)
        self._history.append((t_ns, signed))
        count = len(self._history)
        mean = sum(i for _, i in self._history) / count
        age = sum(t_ns - t for t, _ in self._history) / count / 1e6
        return Estimate(signed, mean, count, age)
