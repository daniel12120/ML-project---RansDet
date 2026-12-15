# RANSDET FINAL independent test of v6 (threshold 0.14 fixed BEFORE this run, see THRESHOLD_DECISION.md).
#   (a) repeated real saves on NapierOne Tiny originals 0041-0100 (never used for a decision)
#       Word/Excel/PowerPoint (COM, 3 chained saves), LibreOffice (UNO, 3 chained saves), PDF (PyMuPDF)
#   (b) real ransomware recall on NapierOne SMALL (seq >= 101, files identical to any Tiny file removed)
# Run ONCE, from the PROJECT ROOT, venv active, all Office windows closed:
#   powershell -ExecutionPolicy Bypass -File src\ml\run_final_test.ps1
# Optional: $env:LIBREOFFICE_HOME = folder of your LibreOffice install (default: C:\Program Files\LibreOffice)
# Download: about 10 GB (needs ~21 GB free with extraction). Total run time: a few hours.
# Nothing is retuned after this run. Results are reported as they come out.
$ErrorActionPreference = "Continue"
$T = 0.14   # NOTE: PowerShell names are case-insensitive, never use $t for anything else
$models  = "results\models"
$reports = "results\reports"
$M = "$models\ransdet_model.joblib"   # final v6 bundle (threshold 0.14 stored inside)
$logs = "$reports\final_test"; New-Item -ItemType Directory -Force -Path $logs | Out-Null
function Log($f) { process { $_ | Out-File -Append -Encoding utf8 "$logs\$f"; $_ } }
if ($env:LIBREOFFICE_HOME) { $LO = "$env:LIBREOFFICE_HOME\program\python.exe" }
else { $LO = "$env:ProgramFiles\LibreOffice\program\python.exe" }
$N1 = "external\napierone\extracted"

Write-Host "0/6 promote v6 as the production model (threshold $T)" -ForegroundColor Cyan
# (already done on 2026-11-21; v6_all.joblib was copied to ransdet_model.joblib and T set to 0.14)
# python -m src.tools.set_threshold --thr $T --reason "v6 promoted, fpr<=1% rule on dev (THRESHOLD_DECISION.md 2026-11-20)" 2>&1 | Log "promote.txt"

Write-Host "1/6 download NapierOne SMALL: 4 originals sets + 8 families (~10 GB, resumable)" -ForegroundColor Cyan
$match = '^NapierOne/Data/((DOCX/DOCX|XLSX/XLSX|PPTX/PPTX|PDF/PDF)|EXTRA/(SUNCRYPT|NETWALKER|LOCKBIT|BLACKBASTA|HELLOKITTY|MAZE|CONTI|PHOBOS))-small\.zip$'
python -m src.tools.napierone_fetch get --match $match --max-mb 11000 2>&1 | Log "download.txt"
if ($LASTEXITCODE -ne 0) { Write-Host "Download did not finish. Run the script again; it resumes." -ForegroundColor Red; exit 1 }
Write-Host "2/6 extract (Small only; skips what is already extracted)" -ForegroundColor Cyan
python -m src.tools.napierone_fetch extract --match='-small\.zip$' 2>&1 | Log "extract.txt"
Write-Host "3/6 Small vs Tiny overlap check (identical files are excluded)" -ForegroundColor Cyan
python -m src.ml.check_subset_overlap --root $N1 --out "$logs\small_overlap.txt" 2>&1 | Log "overlap.txt"
if ($LASTEXITCODE -ne 0) { Write-Host "Overlap check failed - stopping." -ForegroundColor Red; exit 1 }

Write-Host "4/6 (a) generate repeated real saves on Tiny 0041-0100" -ForegroundColor Cyan
foreach ($ft in @("DOCX","XLSX","PPTX")) {
    $l = $ft.ToLower()
    if (-not (Test-Path "external\final_office\$l\manifest.csv")) {
        python -m src.tools.office_edit --src "$N1\NapierOne__Data__$($ft)__$ft-tiny" --out "external\final_office\$l" --chain 3 --seq-min 41 --seq-max 100 2>&1 | Log "gen_office_$l.txt" | Select-Object -Last 2
    }
    if (-not (Test-Path "external\final_lo\$l\manifest.csv")) {
        & $LO -m src.tools.lo_edit --src "$N1\NapierOne__Data__$($ft)__$ft-tiny" --out "external\final_lo\$l" --chain 3 --seq-min 41 --seq-max 100 2>&1 | Log "gen_lo_$l.txt" | Select-Object -Last 2
    }
}
if (-not (Test-Path "external\final_pdf\mupdf\manifest.csv")) {
    python -m src.tools.pdf_edit --src "$N1\NapierOne__Data__PDF__PDF-tiny" --out "external\final_pdf\mupdf" --engine pymupdf --seq-min 41 --seq-max 100 2>&1 | Log "gen_pdf.txt" | Select-Object -Last 2
}

Write-Host "5/6 (a) score the saves with v6 at T=$T" -ForegroundColor Cyan
$mans = @("external\final_office\docx\manifest.csv","external\final_office\xlsx\manifest.csv","external\final_office\pptx\manifest.csv",
          "external\final_lo\docx\manifest.csv","external\final_lo\xlsx\manifest.csv","external\final_lo\pptx\manifest.csv",
          "external\final_pdf\mupdf\manifest.csv")
foreach ($man in $mans) {
    if (-not (Test-Path $man)) { Write-Host "  [missing] $man" -ForegroundColor Red; continue }
    $name = ($man -replace '\\manifest.csv','' -replace '^external\\','' -replace '\\','_')
    Write-Host "  $name"
    python -m src.ml.real_edits_eval --manifest $man --model $M --thr $T --tag v6final 2>&1 | Log "test_$name.txt" | Out-Null
}

Write-Host "6/6 (b) ransomware recall on NapierOne SMALL, seq >= 101 (about 1-2 hours)" -ForegroundColor Cyan
python -m src.ml.napierone_eval --root $N1 --subset small --seq-min 101 --exclude-list "$logs\small_overlap.txt" --model $M --thr $T --out-dir "$reports\napierone_v6final" --families SUNCRYPT NETWALKER LOCKBIT BLACKBASTA HELLOKITTY MAZE CONTI PHOBOS 2>&1 | Log "test_napierone_small.txt" | Select-Object -Last 6

python -m src.ml.summarize_v4_test --models "v6final=$T" 2>&1 | Out-File -Encoding utf8 "$logs\final_summary.txt"
Get-Content "$logs\final_summary.txt"
Write-Host "`nDone. Send $logs\final_summary.txt and $logs\small_overlap.txt" -ForegroundColor Green
