param(
    [string]$OutputPath = (Join-Path $PSScriptRoot "hand_landmarker.task")
)

$ErrorActionPreference = "Stop"

$modelUrl = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

Write-Host "Downloading MediaPipe Hand Landmarker model..."
Invoke-WebRequest -Uri $modelUrl -OutFile $OutputPath
Write-Host "Saved $OutputPath"
