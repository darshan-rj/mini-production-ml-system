param(
    [switch]$StartApi
)

$ErrorActionPreference = "Stop"
$condaEnvironment = "mini-production-ml"

Set-Location -LiteralPath $PSScriptRoot

if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "Conda was not found. Install Conda or add it to PATH before running this script."
}

$datasetPath = Join-Path $PSScriptRoot "data\creditcard.csv"
$generateDataset = -not (Test-Path -LiteralPath $datasetPath)
if (-not $generateDataset) {
    $firstLine = Get-Content -LiteralPath $datasetPath -TotalCount 1
    $generateDataset = $firstLine -like "version https://git-lfs.github.com/spec/v1*"
}

function Invoke-ProjectPython {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$PythonArgs,

        [Parameter(Mandatory = $true)]
        [string]$StepName,

        [Parameter(Mandatory = $true)]
        [int]$StepNumber
    )

    $totalSteps = 6
    $completedPercent = [int](($StepNumber - 1) / $totalSteps * 100)
    Write-Progress `
        -Activity "Mini Production ML pipeline" `
        -Status "Step $StepNumber/$totalSteps - $StepName (running)" `
        -CurrentOperation "Conda environment: $condaEnvironment" `
        -PercentComplete $completedPercent
    Write-Host "`n[$StepNumber/$totalSteps] $StepName"

    & conda run --no-capture-output -n $condaEnvironment python @PythonArgs
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        Write-Progress -Activity "Mini Production ML pipeline" -Completed
        throw "Step '$StepName' failed with exit code ${exitCode}: python $($PythonArgs -join ' ')"
    }

    $completedPercent = [int]($StepNumber / $totalSteps * 100)
    Write-Progress `
        -Activity "Mini Production ML pipeline" `
        -Status "Step $StepNumber/$totalSteps - $StepName (complete)" `
        -PercentComplete $completedPercent
}

if ($generateDataset) {
    Invoke-ProjectPython -StepName "Generating synthetic data" -StepNumber 1 -PythonArgs @(
        "data\generate_transactions.py",
        "--output",
        "data/creditcard.csv"
    )
}
else {
    Write-Host "`nUsing existing dataset at $datasetPath"
}

Invoke-ProjectPython -StepName "Training models" -StepNumber 2 -PythonArgs @("-m", "src.train")

Invoke-ProjectPython -StepName "Evaluating models" -StepNumber 3 -PythonArgs @("-m", "src.evaluate")

Invoke-ProjectPython -StepName "Running API benchmark" -StepNumber 4 -PythonArgs @(
    "-m",
    "serving.benchmark",
    "--requests",
    "300",
    "--skip-batch"
)

Invoke-ProjectPython -StepName "Running tests" -StepNumber 5 -PythonArgs @("-m", "pytest", "-q")

Invoke-ProjectPython -StepName "Generating batch predictions" -StepNumber 6 -PythonArgs @(
    "-m",
    "serving.app",
    "--input",
    "data/creditcard.csv",
    "--output",
    "data/predictions.csv"
)

Write-Progress -Activity "Mini Production ML pipeline" -Completed

if ($StartApi) {
    Write-Host "`nStarting API at http://127.0.0.1:8000 (press Ctrl+C to stop)"
    Invoke-ProjectPython -PythonArgs @(
        "-m",
        "uvicorn",
        "serving.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000"
    )
}
else {
    Write-Host "`nPipeline complete. To also start the API, run: .\run_all.ps1 -StartApi"
}
