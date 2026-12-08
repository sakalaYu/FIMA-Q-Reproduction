param([string]$DocPath, [string]$PdfPath)
$ErrorActionPreference = 'Stop'
$app = $null
$doc = $null
try {
    $app = New-Object -ComObject Word.Application
    if ($app.Documents.Count -ne 0) { throw 'Unexpected existing documents in Word instance' }
    $app.Visible = $false
    $app.DisplayAlerts = 0
    $doc = $app.Documents.Open($DocPath, $false, $true)
    $doc.Fields.Update() | Out-Null
    $doc.Repaginate()
    $doc.ExportAsFixedFormat($PdfPath, 17)
    Write-Output ('Pages: ' + $doc.ComputeStatistics(2))
} finally {
    if ($null -ne $doc) { try { $doc.Close(0) } catch {}; [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($doc) }
    if ($null -ne $app) {
        try { if ($app.Documents.Count -eq 0) { $app.Quit() } } catch {}
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($app)
    }
}
