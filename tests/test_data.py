import numpy as np,cv2,pytest,torch
from sprd.data import export_manifest,audit,read_csv,letterbox,labels,PCBData,collate

def test_manifest_audit(tmp_path):
    for i,split in enumerate(('train','val','test')):
        im=tmp_path/'images'/split; lab=tmp_path/'labels'/split;im.mkdir(parents=True);lab.mkdir(parents=True)
        # Test fixture only, deliberately duplicates an image across two splits.
        image=np.random.default_rng(0 if i<2 else 1).integers(0,256,(32,40,3),dtype=np.uint8)
        cv2.imwrite(str(im/f'{split}.png'),image);(lab/f'{split}.txt').write_text('0 0.5 0.5 0.1 0.1\n' if i else '')
    spec=tmp_path/'data.yaml';spec.write_text('train: images/train\nval: images/val\ntest: images/test\nnames: [fixture]\n');manifest=tmp_path/'manifest.csv'
    export_manifest(spec,tmp_path,'fixture',manifest);r=audit(read_csv(manifest),tmp_path/'audit');assert r[0]['identical_sha256_pairs']==1;assert r[0]['near_duplicate_pairs']>=1
    batch=collate([PCBData(tmp_path,manifest,'train',1)[0],PCBData(tmp_path,manifest,'test',1)[0]]);assert batch['img'].shape==(2,3,640,640) and batch['bboxes'].shape==(1,4) and batch['batch_idx'].item()==1

def test_letterbox_and_missing_label(tmp_path):
    x=np.zeros((20,40,3),np.uint8);lab=np.array([[0,.5,.5,.5,.5]],np.float32);im,z,valid=letterbox(x,lab,64);assert z[0,4]==.25 and valid.sum()==64*32
    with pytest.raises(FileNotFoundError):labels(tmp_path/'missing.txt')
