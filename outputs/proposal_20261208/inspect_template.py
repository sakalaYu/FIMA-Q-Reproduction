import sys, json, zipfile
from lxml import etree as E
sys.stdout.reconfigure(encoding='utf-8')
p='outputs/proposal_20261208/reference.docx'
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
with zipfile.ZipFile(p) as z:
 d=E.fromstring(z.read('word/document.xml'))
 for i,t in enumerate(d.findall('.//w:body/w:tbl',ns)):
  print('TABLE',i)
  for j,r in enumerate(t.findall('w:tr',ns)):
   print('ROW',j,E.tostring(r.find('w:trPr',ns),encoding='unicode') if r.find('w:trPr',ns) is not None else '')
   if j<3:
    for c in r.findall('w:tc',ns):
     ps=c.findall('w:p',ns)
     print('P',*[E.tostring(x,encoding='unicode')[-1800:] for x in ps[:2]])
