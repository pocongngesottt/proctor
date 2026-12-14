$ErrorActionPreference = 'Stop'

$modelDir = Join-Path $PSScriptRoot 'models'
$modelPath = Join-Path $modelDir 'pose_landmarker_lite.task'
$modelUrl = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'

New-Item -ItemType Directory -Force -Path $modelDir | Out-Null

if (Test-Path $modelPath) {
    Write-Host "Model sudah ada: $modelPath"
    exit 0
}

Write-Host 'Mengunduh model Pose Landmarker Lite dari Google MediaPipe...'
Invoke-WebRequest -Uri $modelUrl -OutFile $modelPath

$file = Get-Item $modelPath
if ($file.Length -lt 1000000) {
    Remove-Item $modelPath -Force
    throw 'File model terlalu kecil. Unduhan tidak valid; silakan ulangi.'
}

Write-Host "Berhasil: $modelPath"
Write-Host "Ukuran file: $([math]::Round($file.Length / 1MB, 2)) MB"
