# Quick start script for LangGraph Agent with A2A Protocol
# PowerShell version

Write-Host "🚀 LangGraph Agent Quick Start" -ForegroundColor Cyan
Write-Host "=============================="
Write-Host ""

# Check if Python is installed
try {
    $pythonVersion = python --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ Python found: $pythonVersion" -ForegroundColor Green
    }
} catch {
    Write-Host "❌ Python 3 is not installed. Please install Python 3.12 or higher." -ForegroundColor Red
    exit 1
}

# Check if uv is installed
try {
    $uvVersion = uv --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ uv is installed: $uvVersion" -ForegroundColor Green
    }
} catch {
    Write-Host "📦 Installing uv package manager..." -ForegroundColor Yellow
    try {
        Invoke-WebRequest -Uri https://astral.sh/uv/install.ps1 -UseBasicParsing | Invoke-Expression
        Write-Host "✅ uv installed successfully" -ForegroundColor Green
        
        # Add uv to PATH for current session
        $cargoPath = Join-Path $env:USERPROFILE ".cargo\bin"
        $env:Path += ";$cargoPath"
        
        # Reload PATH if needed
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            Write-Host "⚠️  Please restart your terminal" -ForegroundColor Yellow
        }
    } catch {
        Write-Host "❌ Failed to install uv. Please install manually from https://astral.sh/uv" -ForegroundColor Red
        exit 1
    }
}

# Check if .env exists
if (-not (Test-Path .env)) {
    Write-Host "⚙️  No .env file found. Running setup..." -ForegroundColor Yellow
    python setup.py
    Write-Host ""
}

# Install dependencies
Write-Host "📦 Installing dependencies..." -ForegroundColor Yellow
uv sync

if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Failed to install dependencies" -ForegroundColor Red
    exit 1
}

# Create data directory if it doesn't exist
if (-not (Test-Path data)) {
    New-Item -ItemType Directory -Path data | Out-Null
    Write-Host "✅ Created data directory" -ForegroundColor Green
}

Write-Host ""
Write-Host "✅ Setup complete!" -ForegroundColor Green
Write-Host ""
Write-Host "🎯 Next steps:"
Write-Host "1. Add PDF documents to the 'data' directory (optional)"
Write-Host "2. Start the agent server:"
Write-Host "   uv run python -m app" -ForegroundColor Cyan
Write-Host ""
Write-Host "3. In another terminal, test the agent:"
Write-Host "   uv run python app/test_client.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "📖 See README.md for more details and usage examples."
