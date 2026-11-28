from pathlib import Path
import cv2, numpy as np, pytest
from sprd.data import export_manifest,read_csv,write_csv,FIELDS
from sprd.records import validate_manifest

def test_manifest_verification(tmp_path):
    for i,s in enumerate(('train','val','test')):
        im=tmp_path/'images'/s;la=tmp_path/'labels'/s;im.mkdir(parents=True);la.mkdir(parents=True)
        cv2.imwrite(str(im/f'{s}.png'),np.random.default_rng(i).integers(0,256,(24,24,3),dtype=np.uint8))
        (la/f'{s}.txt').write_text('0 .5 .5 .25 .25\n')
    spec=tmp_path/'data.yaml';spec.write_text('train: images/train\nval: images/val\ntest: images/test\nnames: [fixture]\n');man=tmp_path/'m.csv'
    export_manifest(spec,tmp_path,'fixture',man)
    report=validate_manifest(tmp_path,man,1);assert report['test_instances']=={'single':1};assert report['annotation_hashes_present']
    (tmp_path/'labels/test/test.txt').write_text('0 .5 .5 .2 .2\n')
    with pytest.raises(ValueError,match='Annotation changed'):validate_manifest(tmp_path,man,1)

def test_duplicate_identifier(tmp_path):
    r=dict.fromkeys(FIELDS,'');r.update(dataset='fixture',split='test',image_id='id',image_path='../outside',annotation_path='label.txt');p=tmp_path/'m.csv';write_csv(p,[r],FIELDS)
    with pytest.raises(ValueError,match='outside'):validate_manifest(tmp_path,p,1)
