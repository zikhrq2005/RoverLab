"""Windows portable entry. Keep application data out of the installed tree."""

import ctypes
import os
import runpy
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parent
data = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "RoverLab"
try:
    data.mkdir(exist_ok=True, parents=True)
    os.chdir(data)
    os.environ.update(
        TCL_LIBRARY=str(root / "tcl/tcl8.6"),
        TK_LIBRARY=str(root / "tcl/tk8.6"),
        OPENBLAS_NUM_THREADS="1",
        MUJOCO_GL="glfw",
        PYGLFW_LIBRARY=str(root / "site/glfw/glfw3.dll"),
    )
    dlls = [
        os.add_dll_directory(str(root / name))
        for name in (".", "site/glfw", "site/mujoco", "site/numpy.libs")
    ]
    sys.stdout = sys.stderr = (data / "startup.log").open(
        "w", encoding="utf8", buffering=1
    )
    if "--self-test" in sys.argv:
        import tkinter as tk

        from PIL import Image, ImageTk

        from rover.fleet import Fleet
        from rover.insights import Insights
        from rover.metrics import SAMPLES, capture, history
        from rover.reports import report
        from rover.ui import Studio

        assert len(Insights().getrows()) == 5 and len(history(SAMPLES)) == 10
        assert callable(Studio.frame)

        w = tk.Tk()
        w.withdraw()
        photo = ImageTk.PhotoImage(Image.new("RGB", (24, 24)))
        w.update_idletasks()
        w.destroy()
        sim = Fleet(vision=False)
        for _ in range(60):
            sim.step()
        assert sim.grid.cleaned and not sim.contacts
        for mode in ("ppo", "ddqn", "sac"):
            sim.pilot.switch(mode)
            sim.step()
        report(capture(sim), data / "self-test.pdf")
        sim.close()
        print("RoverLab self-test passed")
    else:
        runpy.run_path(str(root / "app/run.py"), run_name="__main__")
except Exception:
    msg = traceback.format_exc()
    try:
        (data / "error.log").write_text(msg, encoding="utf8")
    except OSError:
        pass
    if "--self-test" not in sys.argv and "--headless" not in sys.argv:
        ctypes.windll.user32.MessageBoxW(
            0,
            "RoverLab could not start. Details in "
            + str(data / "error.log")
            + "\n\n"
            + msg[-500:],
            "RoverLab",
            16,
        )
    sys.exit(1)
