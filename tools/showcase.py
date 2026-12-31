"""Render real, accelerated Studio mission highlights to runs/RoverLab-V3.mp4."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src/cleaning_slam")]
from rover.ui import H, Studio, StudioSim, W


def main():
    dest = ROOT / "runs"
    dest.mkdir(exist_ok=True)
    with subprocess.Popen(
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
            f"{W}x{H}",
            "-r",
            "18",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest / "RoverLab-V3.mp4"),
        ],
        stdin=subprocess.PIPE,
    ) as enc:
        a = Studio(StudioSim())
        a.replay = True

        def snap(n=1, still=None):
            frame = a.frame()
            if still:
                frame.save(dest / (still + ".png"))
            for _ in range(n):
                enc.stdin.write(frame.tobytes())

        try:
            snap(15)
            a.running = True
            for view, count, stride, lidar in [
                (0, 20, 1, False),
                (2, 39, 1, False),
                (1, 30, 2, True),
                (4, 36, 1, False),
                (0, 25, 18, False),
            ]:
                a.view = view
                a.lidar = lidar
                for _ in range(count):
                    for _ in range(stride):
                        a.s.step()
                    snap()
            print("Home tour", flush=True)
            s = a.s
            a.action("scenes")
            snap(24, "layouts")
            a.action("escape")
            a.action("editor")
            a.action("scatter")
            snap(22, "editor")
            a.action("escape")
            for scene in ["Office", "Warehouse", "Supermarket", "Hospital", "Random"]:
                b = Studio(StudioSim(scene))
                b.running = True
                b.replay = True
                for j in range(25):
                    b.offset = (j - 12) * 0.59
                    b.s.step()
                    if scene == "Hospital" and j == 0:
                        b.action("light")
                    frame = b.frame()
                    enc.stdin.write(frame.tobytes())
                b.close()
                print(scene, flush=True)
            a.running = True
            a.rate = 60
            seen = False
            for i in range(50000):
                if s.pilot.done:
                    break
                s.step()
                if i == 2500:
                    a.replay = False
                    snap(still="studio")
                    a.replay = True
                if i % 160 == 0:
                    a.layer = "Occupancy" if 5500 < i < 8500 else "Coverage"
                    snap()
                if not seen and s.pilot.state == "CHARGING":
                    print("Service", i, flush=True)
                    a.view = 1
                    for _ in range(26):
                        for _ in range(4):
                            s.step()
                        snap()
                    a.view = 0
                    seen = True
            a.running = False
            a.layer = "Coverage"
            snap(14, "complete")
            a.action("charts")
            snap(42, "charts")
            a.action("escape")
            snap(30)
            print(
                "Final",
                s.pilot.state,
                s.grid.cleaned,
                s.grid.count,
                s.contacts,
                s.d.time,
                flush=True,
            )
        finally:
            a.close()
            enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    main()
