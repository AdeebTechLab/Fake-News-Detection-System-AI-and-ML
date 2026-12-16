<#
.SYNOPSIS
  Start SignalLens locally on Windows after git pull.

.DESCRIPTION
  One command from the project folder:
      .\run_local.ps1

  This script is local-only. It does not deploy anything and it never
  overwrites .env, .venv-crew, or signallens-transformer-output.
  It creates .env from .env.example only when .env is missing, uses
  Python 3.12 in .venv-crew for CrewAI, installs the normal + CrewAI
  requirements only when imports are missing, chooses a free local
  port, prints the page and health URLs, and starts Flask.
  Transformer/torch dependencies are never auto-installed.
#>
[CmdletBinding()]
param(
    [int]$Port = 0,
    [switch]$SkipInstall,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

if (-not (Test-Path ".\app.py")) {
    throw "app.py was not found. Run this script from the SignalLens project folder."
}

Write-Host "SignalLens local start" -ForegroundColor Green
Write-Host "Project: $ProjectRoot"

# --- Private .env: create only when missing, never overwrite. ---
if (-not (Test-Path ".\.env")) {
    Copy-Item ".\.env.example" ".\.env"
    Write-Host "Created .env from .env.example." -ForegroundColor Yellow
    Write-Host "Open .env privately and replace placeholder values with your real Gemini/Groq keys and MongoDB URI."
    Write-Host "Never share, screenshot, commit, or ZIP .env."
} else {
    Write-Host ".env found; keeping your existing private settings."
    $envText = Get-Content ".\.env" -Raw
    if ($envText -match "replace_with_your_|paste-your-|your_private_key_here|<username>|<password>|<cluster>") {
        Write-Host "Warning: .env still contains placeholder values." -ForegroundColor Yellow
        Write-Host "Fast Check will work. Deep Check needs a real Gemini or Groq key; MongoDB needs a real private URI in .env, then restart."
    }
}

# --- Python 3.12 environment for CrewAI. ---
$VenvPython = Join-Path $ProjectRoot ".venv-crew\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    $PyLauncher = Get-Command "py" -ErrorAction SilentlyContinue
    if (-not $PyLauncher) {
        throw "Python launcher 'py' was not found. Install Python 3.12 from python.org, then run .\run_local.ps1 again."
    }
    Write-Host "Creating .venv-crew with Python 3.12..."
    & py -3.12 -m venv .venv-crew
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create .venv-crew. Install Python 3.12, then run .\run_local.ps1 again."
    }
}

$PythonVersion = & $VenvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($PythonVersion -ne "3.12" -and $PythonVersion -ne "3.13") {
    throw ".venv-crew uses Python $PythonVersion. CrewAI needs Python 3.12 or 3.13. Rename .venv-crew and run this script again to recreate it."
}
Write-Host "Using .venv-crew Python $PythonVersion"

# --- Install only missing normal/CrewAI packages. No torch. ---
if (-not $SkipInstall) {
    & $VenvPython -c "import flask, sklearn, crewai" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Installing SignalLens + CrewAI requirements (first run can take a few minutes)..."
        & $VenvPython -m pip install --upgrade pip
        & $VenvPython -m pip install -r requirements.txt -r requirements-crewai.txt
        if ($LASTEXITCODE -ne 0) {
            throw "Package installation failed. Check internet connection, then run .\run_local.ps1 again."
        }
    } else {
        Write-Host "Required packages already installed."
    }
}

if (Test-Path ".\signallens-transformer-output") {
    Write-Host "Transformer folder found; keeping it as-is."
} else {
    Write-Host "Transformer folder not found; Deep Check will honestly show it as unavailable."
}

# --- Choose a free local port. ---
function Test-PortFree([int]$Candidate) {
    $listener = $null
    try {
        $listener = [System.Net.Sockets.TcpListener]::new(
            [System.Net.IPAddress]::Parse("127.0.0.1"), $Candidate)
        $listener.Start()
        return $true
    } catch {
        return $false
    } finally {
        if ($listener) { $listener.Stop() }
    }
}

if ($Port -eq 0) {
    foreach ($Candidate in 5025..5099) {
        if (Test-PortFree $Candidate) {
            $Port = $Candidate
            break
        }
    }
}
if ($Port -eq 0 -or -not (Test-PortFree $Port)) {
    throw "No free local port was found. Close an old SignalLens server or run .\run_local.ps1 -Port 5100"
}

$env:PORT = "$Port"
$env:SIGNALLENS_ENV = "local"
if (-not $env:SIGNALLENS_PUBLIC_HISTORY) {
    $env:SIGNALLENS_PUBLIC_HISTORY = "0"
}

$PageUrl = "http://127.0.0.1:$Port"
$HealthUrl = "$PageUrl/api/health"
Write-Host ""
Write-Host "SignalLens page:   $PageUrl" -ForegroundColor Cyan
Write-Host "Health check:      $HealthUrl" -ForegroundColor Cyan
Write-Host "Press Ctrl+F5 in the browser if an old page appears."
Write-Host "Press Ctrl+C here to stop SignalLens."
Write-Host ""

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($Url)
        Start-Sleep -Seconds 3
        Start-Process $Url
    } -ArgumentList $PageUrl | Out-Null
}

& $VenvPython app.py
