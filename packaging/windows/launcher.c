#define _UNICODE
#include <windows.h>
#include <wchar.h>
#include <stdlib.h>
/* Resolve the runtime next to this executable, even when started from a shortcut. */
int WINAPI wWinMain(HINSTANCE instance, HINSTANCE prev, PWSTR args, int show) {
    static WCHAR home[32768], python[32768], command[32768];
    DWORD n = GetModuleFileNameW(NULL, home, 32768);
    if (!n || n >= 32000) return 2;
    *wcsrchr(home,L'\\')=0;
    if (swprintf(python,32768,L"%ls\\runtime\\pythonw.exe",home)<0 ||
        swprintf(command,32768,L"\"%ls\" \"%ls\\runtime\\boot.py\" %ls",python,home,args)<0) return 3;
    STARTUPINFOW startup={0};
    startup.cb=sizeof(startup);
    PROCESS_INFORMATION process={0};
    if (!CreateProcessW(python,command,NULL,NULL,FALSE,0,NULL,home,&startup,&process)) {
        MessageBoxW(NULL,L"Could not start the bundled runtime. Extract the entire RoverLab ZIP into a writable folder.",L"RoverLab",MB_ICONERROR);
        return 4;
    }
    CloseHandle(process.hThread);
    WaitForSingleObject(process.hProcess,INFINITE);
    DWORD code=1;
    GetExitCodeProcess(process.hProcess,&code);
    CloseHandle(process.hProcess);
    return (int) code;
}
