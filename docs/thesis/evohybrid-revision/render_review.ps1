param([string]$Destination = $env:TMPDIR)
$ErrorActionPreference = 'Stop'
$Destination = [System.IO.Path]::GetFullPath($Destination)
[void][System.IO.Directory]::CreateDirectory($Destination)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    foreach ($name in @('Chapter2-Revised', 'Chapter3-Revised', 'Supporting-Appendices', 'Chapter1-Proposed-Corrections')) {
        $inputPath = Join-Path $PSScriptRoot ($name + '.docx')
        $outputPath = Join-Path $Destination ($name + '.pdf')
        $doc = $word.Documents.Open($inputPath, $false, $true, $false)
        try {
            $doc.Repaginate()
            $doc.ExportAsFixedFormat($outputPath, 17)
            Write-Output ('{0}: {1} pages; {2} tables; {3} inline shapes' -f $name, $doc.ComputeStatistics(2), $doc.Tables.Count, $doc.InlineShapes.Count)
        } finally { $doc.Close([ref]0) }
    }
} finally { $word.Quit([ref]0) }
