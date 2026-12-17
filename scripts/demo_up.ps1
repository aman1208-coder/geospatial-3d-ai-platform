param(
    [ValidateSet("Docker", "Native")]
    [string]$Mode = "Docker",
    [switch]$SkipSeed
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created local .env from .env.example"
}

Write-Host "=== 1. Verifying permitted sample assets ==="
& "services\api-gateway\.venv\Scripts\python.exe" "scripts\generate_demo_assets.py" --check
if ($LASTEXITCODE -ne 0) {
    & "services\api-gateway\.venv\Scripts\python.exe" "scripts\generate_demo_assets.py"
}

if ($Mode -eq "Docker") {
    Write-Host "=== 2. Starting full Docker Compose stack ==="
    docker compose --env-file .env -f infra/docker/docker-compose.yml up -d
    if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

    Write-Host "=== 3. Waiting for API Gateway health ==="
    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $resp = Invoke-RestMethod -Uri "http://localhost:8000/health" -TimeoutSec 2
            if ($resp.status -eq "ok") { $ready = $true; break }
        } catch {}
        Start-Sleep -Seconds 2
    }
    if (-not $ready) {
        Write-Warning "API Gateway did not respond within 60s; check 'docker compose logs api-gateway'."
    } else {
        Write-Host "=== 4. Applying Alembic migrations 0001 -> 0003 ==="
        docker compose --env-file .env -f infra/docker/docker-compose.yml exec -T api-gateway alembic upgrade head
    }
} else {
    Write-Host "=== 2. Native Hybrid Mode (ensure backing stores are running: docker compose up -d postgis elasticsearch redis minio) ==="
    docker compose --env-file .env -f infra/docker/docker-compose.yml up -d postgis elasticsearch redis minio
    Push-Location "services\api-gateway"
    .\.venv\Scripts\python.exe -m alembic upgrade head
    Pop-Location
    Write-Host "Start services in separate terminals:"
    Write-Host "  services\api-gateway\.venv\Scripts\uvicorn.exe app.main:app --port 8000"
    Write-Host "  services\inference-cv\.venv\Scripts\uvicorn.exe app.main:app --port 8001"
    Write-Host "  services\ml-routing\.venv\Scripts\uvicorn.exe routing.main:app --port 8002"
    Write-Host "  services\mcp-agent\.venv\Scripts\uvicorn.exe agent.server:app --port 8003"
    Write-Host "  services\workers-3dgs\.venv\Scripts\arq.exe worker.arq_worker.WorkerSettings"
    Write-Host "  npm --prefix apps\frontend run dev"
}

if (-not $SkipSeed -and $Mode -eq "Docker") {
    Write-Host "=== 5. Seeding Bengaluru features, ML champion & RAG docs ==="
    & "services\api-gateway\.venv\Scripts\python.exe" "scripts\seed_demo.py"
}

Write-Host "`nDemo URLs:"
Write-Host "  Frontend UI : http://localhost:3000"
Write-Host "  API Gateway : http://localhost:8000/docs"
Write-Host "  MinIO UI    : http://localhost:9001"
Pop-Location
