import json,pytest
from sprd.compare_precision import compare

def test_paired_precision(tmp_path):
    a=[];b=[]
    # Deliberately artificial unit-test fixture, never manuscript results.
    for seed in (0,42,3407):
        base=dict(config='F',strategy='residual',seed=seed,manifest_sha256='a'*64,checkpoint_sha256='b'*64,mAP50=10.,mAP50_95=5.)
        x=tmp_path/f'32_{seed}.json';y=tmp_path/f'16_{seed}.json';x.write_text(json.dumps(base));y.write_text(json.dumps({**base,'mAP50_95':4.}));a.append(x);b.append(y)
    _,s=compare(a,b);assert s[0]['delta_mAP50_95_pp_mean']==-1
    y.write_text(json.dumps({**base,'checkpoint_sha256':'c'*64}))
    with pytest.raises(ValueError,match='checkpoint_sha256'):compare(a,b)
