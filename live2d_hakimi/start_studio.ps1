param(
    [int]$Port = 8765,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$launcher = Join-Path $PSScriptRoot "launch_studio.py"

$cmd = Get-Command pythonw -ErrorAction SilentlyContinue
if (-not $cmd) {
    $cmd = Get-Command pyw -ErrorAction SilentlyContinue
}
if (-not $cmd) {
    Write-Host "pythonw / pyw not found in PATH. Please install Python 3." -ForegroundColor Red
    exit 1
}
$pythonw = $cmd.Source

$argList = @("`"$launcher`"", "--port", "$Port")
if ($NoBrowser) {
    $argList += "--no-browser"
}

Start-Process -FilePath $pythonw -ArgumentList $argList
