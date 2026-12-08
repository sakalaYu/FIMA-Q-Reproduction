Set args = WScript.Arguments
Set app = CreateObject("Word.Application")
app.Visible = False
app.DisplayAlerts = 0
Set doc = app.Documents.Open(args(0), False, True)
doc.Repaginate
doc.ExportAsFixedFormat args(1), 17
WScript.Echo "Pages: " & doc.ComputeStatistics(2)
doc.Close 0
app.Quit
