$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$backend = Join-Path $root "backend"
$runtime = if ($env:RAGAS_RUNTIME_DIR) { $env:RAGAS_RUNTIME_DIR } else { Join-Path $PSScriptRoot ".runtime" }
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path $runtime | Out-Null
if (-not (Test-Path $venvPython)) { throw "Evaluation Python environment missing. See eval/README.md." }

# Isolate this baseline from the app's Postgres database, Qdrant collection, Redis queue, and resume storage.
$env:DATABASE_URL = "sqlite:///$($runtime -replace '\\','/')/baseline.sqlite"
$env:QDRANT_PATH = Join-Path $runtime "qdrant"
$env:REDIS_URL = "redis://localhost:6379/1"
$env:UPLOAD_DIR = Join-Path $runtime "resumes"
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:OLLAMA_MODEL = "qwen3:8b"
$env:OLLAMA_TIMEOUT_SECONDS = "600"
$env:FRONTEND_ORIGIN = "http://localhost:5173"
$env:RAGAS_DO_NOT_TRACK = "true"
$env:RAGAS_API_URL = "http://127.0.0.1:8001/api/search"
$env:OLLAMA_URL = "http://localhost:11434"
$env:RAGAS_JUDGE_MODEL = "qwen3:8b"
$env:RAGAS_EMBED_MODEL = "bge-m3"
if (-not $env:RAGAS_OUT_CSV) { $env:RAGAS_OUT_CSV = Join-Path $PSScriptRoot "baseline_results.csv" }

$api = $null
$worker = $null
try {
    $api = Start-Process -FilePath "python" -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8001") -WorkingDirectory $backend -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $runtime "api.log") -RedirectStandardError (Join-Path $runtime "api-error.log")
    $worker = Start-Process -FilePath "python" -ArgumentList @("-m", "celery", "-A", "app.worker:celery_app", "worker", "--pool=solo", "--loglevel=INFO") -WorkingDirectory $backend -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $runtime "worker.log") -RedirectStandardError (Join-Path $runtime "worker-error.log")

    $deadline = (Get-Date).AddSeconds(90)
    do {
        try { $health = Invoke-RestMethod "http://127.0.0.1:8001/api/health" -TimeoutSec 2; break }
        catch { Start-Sleep -Seconds 2 }
    } while ((Get-Date) -lt $deadline)
    if (-not $health -or $health.status -ne "ok") { throw "Isolated API did not become healthy. See eval/.runtime/api-error.log." }

    & $venvPython (Join-Path $PSScriptRoot "create_fixtures.py") (Join-Path $runtime "fixtures")
    if ($LASTEXITCODE -ne 0) { throw "Synthetic fixture generation failed." }
    Copy-Item (Join-Path $runtime "fixtures\*.docx") (Join-Path $PSScriptRoot "fixtures") -Force
    & $venvPython (Join-Path $PSScriptRoot "prepare_corpus.py") --api-url "http://127.0.0.1:8001" --data-dir $runtime
    if ($LASTEXITCODE -ne 0) { throw "Synthetic corpus indexing failed. See eval/.runtime/worker-error.log." }
    $evalArgs = @()
    if ($env:RAGAS_COLLECT_ONLY -eq "1") { $evalArgs += "--collect-only" }
    if ($env:RAGAS_COMPARE_CSV) { $evalArgs += @("--compare", $env:RAGAS_COMPARE_CSV) }
    & $venvPython (Join-Path $PSScriptRoot "run_ragas.py") @evalArgs
    if ($LASTEXITCODE -ne 0) { throw "RAGAS evaluation failed. See eval/.runtime/api-error.log and eval/.runtime/worker-error.log." }
}
finally {
    if ($worker -and -not $worker.HasExited) { Stop-Process -Id $worker.Id -Force }
    if ($api -and -not $api.HasExited) { Stop-Process -Id $api.Id -Force }
}


