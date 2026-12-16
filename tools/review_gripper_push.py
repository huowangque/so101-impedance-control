"""复算夹爪回正轨迹。使用已经记录的编码器正运动学结果，无需串口。"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks


def analyze(directory, output):
    audit = json.loads((directory / "audit.json").read_text())
    archive = directory / "current.csv.gz"
    source = gzip.open(archive, "rt", encoding="utf-8", newline="") if archive.exists() else (
        directory / "current.csv").open(encoding="utf-8", newline="")
    with source as f:
        r = [row for row in csv.DictReader(f) if row["phase"] == "push" and row["written_ns"]]
    if not r:
        raise ValueError("未进入 PUSH")
    t = np.array([int(i["read_ns"]) for i in r])
    t = (t - t[0]) * 1e-9

    def vec(field):
        return np.asarray([float(i[field]) for i in r])

    fixed = np.column_stack([vec(f"target_{x}_m") for x in "xyz"])
    np.testing.assert_array_equal(np.ptp(fixed, axis=0), np.zeros(3))
    xyz = np.column_stack([vec(f"tip_{x}_m") for x in "xyz"])
    e = np.linalg.norm(xyz - fixed, axis=1) * 1000
    np.testing.assert_allclose(e, vec("tip_error_mm"), atol=1e-9)
    pad = vec("forward_mm")
    peaks = find_peaks(e, prominence=9, distance=140)[0]
    events = []
    for i, k in enumerate(peaks):
        stop = peaks[i + 1] if i + 1 < len(peaks) else len(e)

        def first_hold(radius, start=k, end=stop):
            ok = e[start:end] <= radius
            edges = np.diff(np.r_[0, ok.astype(int), 0])
            for j, last in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
                if t[start + last - 1] - t[start + j] >= 0.2:
                    return float(t[start + j] - t[start])
            return None

        events.append(
            {
                "peak_s": float(t[k]),
                "tip_mm": float(e[k]),
                "min_before_next_peak_mm": float(min(e[k:stop])),
                "peak_to_10mm_s": first_hold(10.0),
                "peak_to_5mm_s": first_hold(5.0),
            }
        )
    good = [v["peak_to_10mm_s"] for v in events if v["peak_to_10mm_s"] is not None]
    result = {
        "profile": audit["profile"],
        "completed": bool(audit.get("completed")),
        "target_xyz_m": fixed[0].tolist(),
        "push_seconds": float(t[-1]),
        "frames": len(e),
        "peak_mm": float(e.max()),
        "last_200ms_mean_mm": float(np.mean(e[t > t[-1] - 0.2])),
        "peaks": len(events),
        "back_to_10mm": len(good),
        "back_to_5mm": sum(v["peak_to_5mm_s"] is not None for v in events),
        "median_s": float(np.median(good)) if good else None,
        "method": "push only, peaks with >=9 mm prominence and >=140 samples apart, first 200 ms inside radius before next peak. Peaks do not identify hand release.",
        "events": events,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "gripper_returns.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print({k: v for k, v in result.items() if k != "events"})
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "sans-serif"],
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    blue, green, ink, grey = "#315587", "#00796B", "#163449", "#536678"
    fig = plt.figure(figsize=(12.8, 6.1), dpi=145, facecolor="#F7FAFC")
    fig.text(0.06, 0.916, "SO-101   /   夹爪回正实测", fontsize=19, color=ink, weight="bold")
    fig.text(
        0.948,
        0.926,
        audit["profile"].replace("whole_arm_", "RUN  ") + "     ·     " + f"{t[-1]:.1f} 秒",
        ha="right",
        color=green,
        weight="bold",
        fontsize=12,
    )
    tail = (f"末段均值 {result['last_200ms_mean_mm']:.2f} mm" if result['completed']
            else "试推中断，最后一段未回完")
    fig.text(
        0.06,
        0.852,
        f"夹爪最大偏离 {e.max():.1f} mm       {tail}       回到 10 mm 内并保持 0.2 秒的峰值  {len(good)} / {len(events)}",
        fontsize=12,
        color=grey,
    )
    for y, height, signal, color, title in [
        (0.505, 0.25, e, blue, "夹爪到固定平衡点的三维距离（mm）"),
        (0.18, 0.20, pad, green, "前臂标记点前移量（mm）"),
    ]:
        ax = fig.add_axes([0.06, y, 0.888, height])
        ax.plot(t, signal, color=color, lw=1.4)
        ax.set_title(title, loc="left", color=ink, fontsize=11.5, pad=8)
        ax.set_xlim(0, t[-1])
        ax.tick_params(colors=grey, length=0, pad=5)
        ax.grid(axis="y", color="#E3EBF0")
        for spine in ax.spines.values():
            spine.set_color("#D0DBE2")
        if signal is e:
            ax.set_ylim(0, max(12, 1.1 * e.max()))
            ax.axhspan(0, 10, color="#CDF1E7")
            ax.scatter(t[peaks], e[peaks], color=blue, s=11)
        else:
            ax.axhline(0, color="#93A7B5", lw=0.7)
            ax.set_xlabel("PUSH 阶段时间（秒）", color=grey)
    fig.text(
        0.06,
        0.035,
        "位置由编码器和模型估算，回正时间从偏移峰值起算。未记录松手时刻。仅统计试推阶段，末段取最后 0.2 秒。",
        color=grey,
        fontsize=10.0,
    )
    fig.savefig(output / "gripper_returns.png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path, default=Path("artifacts"), help="图和逐次回正数据目录")
    args = p.parse_args()
    analyze(args.directory, args.out)
