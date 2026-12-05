# Word로 보고서를 열어 목차(필드)를 갱신하고, docx를 다시 저장한 뒤 PDF로 내보낸다.
# 실행(레포 루트에서): powershell -File docs/reports/build/export_pdf.ps1
param(
    [string]$Docx = "docs/reports/3조_지능형소프트웨어_최종보고서.docx"
)
$ErrorActionPreference = "Stop"
$docxPath = (Resolve-Path $Docx).Path
$pdfPath = [System.IO.Path]::ChangeExtension($docxPath, ".pdf")

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($docxPath)
    # 목차 스타일: 1수준은 굵게, 2수준은 작고 촘촘하게 (wdStyleTOC1=-20, wdStyleTOC2=-21)
    $t1 = $doc.Styles.Item(-20); $t1.Font.Name = '맑은 고딕'; $t1.Font.NameFarEast = '맑은 고딕'; $t1.Font.Size = 10.5; $t1.Font.Bold = $true
    $t1.ParagraphFormat.SpaceBefore = 7; $t1.ParagraphFormat.SpaceAfter = 1; $t1.ParagraphFormat.LineSpacingRule = 0
    $t2 = $doc.Styles.Item(-21); $t2.Font.Name = '맑은 고딕'; $t2.Font.NameFarEast = '맑은 고딕'; $t2.Font.Size = 9.5; $t2.Font.Bold = $false
    $t2.ParagraphFormat.SpaceBefore = 0; $t2.ParagraphFormat.SpaceAfter = 0; $t2.ParagraphFormat.LineSpacingRule = 0
    $doc.Repaginate()
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() }
    $doc.Fields.Update() | Out-Null
    $doc.Repaginate()
    $pages = $doc.ComputeStatistics(2)
    $doc.Save()
    # 17 = wdExportFormatPDF
    $doc.ExportAsFixedFormat($pdfPath, 17, $false, 0, 0, 0, 0, 0, $true, 1)
    Write-Output "pages=$pages"
    Write-Output "pdf=$pdfPath"
    $doc.Close($false)
}
finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
