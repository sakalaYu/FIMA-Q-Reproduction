from pathlib import Path
import hashlib, json, zipfile

root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
paths=['FIMA-Q/test_quant.py','FIMA-Q/scripts/run_lsvit_mr.py',
       'FIMA-Q/utils/lsvit_mr.py','FIMA-Q/utils/lsvit_protocol.py',
       'FIMA-Q/tests/test_mr_ablations.py','FIMA-Q/MR_ABLATIONS_20261208.md']
with zipfile.ZipFile(out/'mr_ablation_update_20261208.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in paths:z.write(root/p,p)
manifest={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths}
(out/'experiment_files_sha256.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
src=Path('D:/C_Drive_Migration/Desktop/电子科技大学/开题/软件学院专业学位硕士研究生开题材料/1.专业学位研究生学位论文开题报告表.docx')
assert src.read_bytes()==(out/'reference.docx').read_bytes()
print('Source unchanged; package files:',len(paths))
with zipfile.ZipFile(out/'proposal_yumengfan.docx') as z:
    from lxml import etree as E
    d=E.fromstring(z.read('word/document.xml'))
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    txt=''.join(d.xpath('//w:t/text()',namespaces=ns))
    for value in ['于梦凡','202522090615','许毅','2028.03—2028.06','66.956','67.492']:
        assert value in txt,value
print('Report identity, result and timeline checks passed')
