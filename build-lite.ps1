$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
python -m PyInstaller --clean --noconfirm --onefile --windowed --name DLT-Lite-7 --paths src --icon resources/app.ico --add-data "resources/dlt_history.csv:resources" --exclude-module numpy --exclude-module pandas --exclude-module sklearn lite.py
if ($LASTEXITCODE) { throw "Build failed" }
$file = Get-Item dist/DLT-Lite-7.exe
if ($file.Length -gt 50000000) { throw "Size limit exceeded" }
$test = Start-Process -FilePath $file.FullName -ArgumentList '--self-test' -WindowStyle Hidden -PassThru
if (!$test.WaitForExit(60000) -or $test.ExitCode -ne 0) { throw "Self-test failed" }
Get-FileHash $file.FullName
