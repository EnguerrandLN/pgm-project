# Windows setup: python virtual environment, dependencies and .env file.
# Usage (PowerShell, from the repository folder): .\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env: open it and paste your Riot API key after RIOT_API_KEY="
} else {
    Write-Host ".env already exists, left unchanged."
}
Write-Host "Done. Activate the environment with: .\.venv\Scripts\Activate.ps1"
