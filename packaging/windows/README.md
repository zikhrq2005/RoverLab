# Windows distribution

Use **Actions → Build and verify Windows release → Run workflow** on a checkout that includes the bundled policy weights and demo records. This read-only workflow produces two ZIP files and checksums. The Windows job exercises the launcher, Tk, simulation, PDF export, installation and uninstallation. A green job does not check hardware rendering. Test camera motion and playback on a Windows machine with an OpenGL driver before publishing.

## Build locally on Linux

Use Python 3.12, Bash, curl, pip and the following system packages.

```bash
sudo apt-get update
sudo apt-get install -y msitools nsis gcc-mingw-w64-x86-64-posix binutils-mingw-w64-x86-64
python -m pip install pillow==11.3.0
python packaging/windows/build.py
git archive --format zip --prefix RoverLab-V5/ -o dist/RoverLab-Source.zip HEAD
(cd dist && sha256sum *.zip > SHA256SUMS.txt)
```

The builder checks each file against [inputs.json](inputs.json). It caches downloaded wheels and the CPython 3.12.10 Windows embedded and Tcl/Tk distributions under `build/cache`. It recreates `build/RoverLab` on each build. The native x64 launcher resolves the bundled interpreter relative to itself. NSIS installs to the current user's Programs folder. Keep the installer alongside the portable runtime. The included third-party binaries retain their own licensing terms.

## Windows smoke test

Run these commands from the extracted folder with PowerShell.

```powershell
Get-FileHash ..\..\RoverLab-Windows.zip -Algorithm SHA256
$p = Start-Process .\RoverLab.exe -ArgumentList '--self-test' -PassThru -Wait
$p.ExitCode
Get-Content "$env:LOCALAPPDATA\RoverLab\startup.log"
```

Compare the digest with the release checksum from a trusted source. The build is unsigned. The self-test should exit with 0 and write `self-test.pdf`. A startup failure can create `error.log` in the same folder. For an interactive check, open **RoverLab.exe**, start a mission, change cameras and open **Insights → History → Watch replay**. Repeat after installing. Removing the installed app preserves user data under `%LOCALAPPDATA%\RoverLab`.
