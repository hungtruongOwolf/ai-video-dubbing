' Opens the dubbing library page (`python -m dub.cli ui` of this checkout) with no window:
' the desktop shortcut made by `dub ui --shortcut` runs this file with wscript.exe. Window
' style 0 hides the console, and the programs the page starts (ffmpeg, dubs) share that hidden
' console instead of opening their own. The venv's pythonw.exe could not do it: it is the same
' launcher as python.exe and opened a terminal window.
Option Explicit
Dim fso, sh, repo
Set fso = CreateObject("Scripting.FileSystemObject")
' this file is <repo>\src\dub\ui\launch.vbs
repo = fso.GetParentFolderName(fso.GetParentFolderName(fso.GetParentFolderName( _
    fso.GetParentFolderName(WScript.ScriptFullName))))
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = repo
sh.Run """" & repo & "\.venv\Scripts\python.exe"" -m dub.cli ui", 0, False
