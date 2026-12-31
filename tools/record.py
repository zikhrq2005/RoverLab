"""Render a silent MP4 from a real mission. Requires ffmpeg on PATH."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/cleaning_slam"))
from cleaning_slam_code.console3d import Console
from cleaning_slam_code.desktop import Simulation


def record():
    s = Simulation()
    app = Console(s)
    app.running = True
    dest = ROOT / "runs"
    dest.mkdir(exist_ok=True)
    # Each tuple specifies the last control tick, camera, steps per frame and LiDAR.
    shots = [
        (34, 2, 1, False),
        (74, 1, 1, True),
        (245, 0, 3, False),
        (325, 1, 2, False),
        (465, 3, 4, True),
        (625, 0, 3, False),
        (705, 2, 2, False),
        (875, 1, 4, True),
        (1100, 0, 4, False),
        (1190, 1, 3, False),
        (2401, 0, 2, False),
    ]
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x768",
            "-r",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest / "RoverLab-3D.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        i = 0
        for end, view, stride, lidar in shots:
            app.view = view
            app.lidar = lidar
            app.note = "Mission replay    /    Variable playback speed"
            while i < end and not s.mission.done:
                for _ in range(stride):
                    if not s.mission.done:
                        s.step()
                        i += 1
                frame = app.frame()
                process.stdin.write(frame.tobytes())
                if i in (34, 74, 245, 627, 1191):
                    frame.save(dest / f"camera-{i}.png")
            print(i, s.mission.state, flush=True)
        app.running = False
        still = app.frame().tobytes()
        for _ in range(38):
            process.stdin.write(still)
    finally:
        process.stdin.close()
        app.close()
        if process.wait() != 0:
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    record()
