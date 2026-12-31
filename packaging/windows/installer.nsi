Unicode True
Name "RoverLab Fleet 5"
OutFile "Install.exe"
Icon "runtime\rover.ico"
UninstallIcon "runtime\rover.ico"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\RoverLab"
ShowInstDetails show
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles
Function .onInit
 IfFileExists "$EXEDIR\runtime\boot.py" +3 0
 MessageBox MB_ICONSTOP "Extract the full archive before installing." /SD IDOK
 Abort
 MessageBox MB_YESNO "Install RoverLab for this user and add shortcuts? Close any running copy before continuing." /SD IDYES IDYES +2
 Abort
FunctionEnd
Section "Install"
 SetShellVarContext current
 SetOutPath "$INSTDIR"
 ClearErrors
 CopyFiles /SILENT "$EXEDIR\RoverLab.exe" "$INSTDIR"
 CopyFiles /SILENT "$EXEDIR\README.txt" "$INSTDIR"
 CreateDirectory "$INSTDIR\runtime"
 CopyFiles /SILENT "$EXEDIR\runtime\*.*" "$INSTDIR\runtime"
 IfErrors bad
 IfFileExists "$INSTDIR\runtime\app\rover\sac.npz" +2 0
 Goto bad
 IfFileExists "$INSTDIR\runtime\pythonw.exe" +2 0
 Goto bad
 WriteUninstaller "$INSTDIR\Uninstall.exe"
 CreateShortCut "$DESKTOP\RoverLab.lnk" "$INSTDIR\RoverLab.exe"
 CreateShortCut "$SMPROGRAMS\RoverLab.lnk" "$INSTDIR\RoverLab.exe"
 WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RoverLabFleet" "DisplayName" "RoverLab Fleet 5"
 WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RoverLabFleet" "DisplayVersion" "5.0.0"
 WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RoverLabFleet" "UninstallString" '"$INSTDIR\Uninstall.exe"'
 WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RoverLabFleet" "DisplayIcon" "$INSTDIR\RoverLab.exe"
 Goto done
 bad:
 MessageBox MB_ICONSTOP "Installation incomplete. Close RoverLab and extract the entire ZIP into a short path." /SD IDOK
 SetErrorLevel 1
 Abort
 done:
SectionEnd
Section "Uninstall"
 SetShellVarContext current
 Delete "$DESKTOP\RoverLab.lnk"
 Delete "$SMPROGRAMS\RoverLab.lnk"
 DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\RoverLabFleet"
 !include "remove.nsh"
 Delete "$INSTDIR\README.txt"
 Delete "$INSTDIR\RoverLab.exe"
 Delete "$INSTDIR\Uninstall.exe"
 RMDir "$INSTDIR"
SectionEnd
