"""Build a relocatable Windows x64 distribution from locked upstream binaries on Linux."""

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "build"
CACHE = BUILD / "cache"
DEST = BUILD / "RoverLab"
R = DEST / "runtime"
APP = R / "app"


def inputs():
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, digest in json.loads((HERE / "inputs.json").read_text()).items():
        p = CACHE / name
        if not p.exists():
            if p.suffix == ".whl":
                pkg, ver = name.split("-")[:2]
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "download",
                        "--no-deps",
                        "--only-binary=:all:",
                        "--implementation",
                        "cp",
                        "--python-version",
                        "3.12",
                        "--abi",
                        "cp312",
                        "--platform",
                        "win_amd64",
                        "-d",
                        str(CACHE),
                        pkg + "==" + ver,
                    ],
                    check=True,
                )
            else:
                url = (
                    "https://www.python.org/ftp/python/3.12.10/"
                    + ("amd64/" if name == "tcltk.msi" else "")
                    + name
                )
                subprocess.run(
                    ["curl", "--fail", "-sSL", url, "-o", str(p)], check=True
                )
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Different release file " + name)
        yield p


def runtime():
    tk = BUILD / "tk"
    if tk.exists():
        shutil.rmtree(tk)
    tk.mkdir()
    for p in inputs():
        if p.suffix == ".msi":
            subprocess.run(
                ["msiextract", "-C", str(tk), str(p)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            shutil.copytree(tk / "Lib/tkinter", R / "Lib/tkinter")
            shutil.copytree(tk / "DLLs", R, dirs_exist_ok=True)
            for d in ("tcl8", "tcl8.6", "tk8.6"):
                shutil.copytree(tk / "tcl" / d, R / "tcl" / d)
        elif p.name.startswith("msvc_runtime"):
            with zipfile.ZipFile(p) as z:
                for f in z.namelist():
                    if "/data/Scripts/" in f and f.endswith(".dll"):
                        (R / Path(f).name).write_bytes(z.read(f))
                    if f.endswith("/licenses/LICENSE"):
                        (R / "MSVC-LICENSE.txt").write_bytes(z.read(f))
        else:
            with zipfile.ZipFile(p) as z:
                z.extractall(R / "site" if p.suffix == ".whl" else R)
    (R / "python312._pth").write_text(
        "python312.zip\n.\nLib\nsite\napp\napp/src/cleaning_slam\nimport site\n"
    )
    for f in ["run.py", "NOTICE", "LICENSE", "README.md", "V2.md", "V3.md", "V4.md"]:
        shutil.copy2(ROOT / f, APP / f)
    for d in ["rover", "src/cleaning_slam", "docs", "notebooks"]:
        shutil.copytree(
            ROOT / d,
            APP / d,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "mission.webp"),
        )
    shutil.copy2(HERE / "boot.py", R)
    shutil.copy2(HERE / "README.txt", DEST)
    # The project logo, drawn at each native Windows small-icon resolution.
    logo = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(logo)
    draw.rounded_rectangle((0, 0, 255, 255), 56, "#0c1623")
    draw.polygon(
        [(128, 20), (225, 73), (225, 184), (128, 236), (31, 184), (31, 73)], "#52e2c0"
    )
    draw.polygon([(128, 55), (193, 181), (128, 149), (63, 181)], "#0c1623")
    logo.save(R / "rover.ico", sizes=[(i, i) for i in (16, 24, 32, 48, 64, 128, 256)])


def binaries():
    cc = shutil.which("x86_64-w64-mingw32-gcc-posix") or "x86_64-w64-mingw32-gcc"
    (BUILD / "logo.rc").write_text('1 ICON "runtime/rover.ico"\n')
    subprocess.run(
        [
            "x86_64-w64-mingw32-windres",
            "--preprocessor=" + cc,
            "--preprocessor-arg=-E",
            "--preprocessor-arg=-x",
            "--preprocessor-arg=c",
            str(BUILD / "logo.rc"),
            "-O",
            "coff",
            "-o",
            str(BUILD / "logo.o"),
        ],
        cwd=DEST,
        check=True,
    )
    subprocess.run(
        [
            cc,
            "-Os",
            "-municode",
            "-mwindows",
            "-static",
            "-s",
            str(HERE / "launcher.c"),
            str(BUILD / "logo.o"),
            "-o",
            "RoverLab.exe",
        ],
        cwd=DEST,
        check=True,
    )
    lines = []
    for p in sorted(R.rglob("*"), reverse=True):
        target = str(p.relative_to(DEST)).replace("/", "\\").replace("$", "$$")
        lines.append(
            ("RMDir" if p.is_dir() else "Delete") + ' "$INSTDIR\\' + target + '"'
        )
    lines.append('RMDir "$INSTDIR\\runtime"')
    (BUILD / "remove.nsh").write_text("\n".join(lines))
    shutil.copy(HERE / "installer.nsi", BUILD / "installer.nsi")
    subprocess.run(
        [
            "makensis",
            "-V2",
            "-NOCD",
            '-X!addincludedir "' + str(BUILD) + '"',
            str(BUILD / "installer.nsi"),
        ],
        cwd=DEST,
        check=True,
    )


if __name__ == "__main__":
    if DEST.exists():
        shutil.rmtree(DEST)
    APP.mkdir(parents=True)
    runtime()
    binaries()
    (ROOT / "dist").mkdir(exist_ok=True)
    shutil.make_archive(str(ROOT / "dist/RoverLab-Windows"), "zip", BUILD, "RoverLab")
    print("Windows ZIP ready")
