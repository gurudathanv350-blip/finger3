from pathlib import Path
import hashlib
import json
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from evaluate import variant
from matcher import compare, decode, extract
from registry import arrays, delete, initialize, list_records, save, verify


def test_archive():
    x,y=arrays(); a,b=arrays('train')
    assert x.shape==(10,160,160) and list(y)==list(range(10))
    assert a.shape==(800,160,160) and np.all(np.bincount(b)==80)


def test_extraction_and_matching():
    x,_=arrays()
    ref,sk,mask=extract(x[0]); other=extract(x[1])[0]
    assert sk.dtype==bool and mask.shape==x[0].shape
    for mode in ['Full','Partial','Damaged']:
        q=extract(variant(x[0],mode))[0]
        good=compare(q,ref); bad=compare(q,other)
        assert good['score']>45 and good['inliers']>=10 and good['score']>bad['score']+9
    assert not extract(np.full((80,80),255,np.uint8))[0]['points']
    with pytest.raises(OSError): decode(b'not an image')


def test_similarity_geometry():
    rng=np.random.default_rng(22); xy=rng.uniform(12,140,(20,2)); theta=rng.uniform(0,np.pi,20)
    pts=np.column_stack([xy,theta,np.resize([1,3],20)])
    ang=.41; c,s=np.cos(ang),np.sin(ang)
    new=pts.copy(); new[:,:2]=1.3*xy@np.array([[c,s],[-s,c]])+[30,50]; new[:,2]+=ang
    result=compare({'points':pts[:14],'period':7},{'points':new,'period':9})
    assert result['inliers']==14


def test_registry(tmp_path):
    p=tmp_path/'reg.sqlite'; initialize(p); initialize(p)
    records=list_records(p); assert len(records)==10
    t=json.loads(records[0]['template']); save(p,'record','Test','Index','',t)
    assert len(list_records(p))==10 and len(list_records(p,True))==11
    save(p,'record','Updated','Index','notes',update=True)
    assert [r['name'] for r in list_records(p,True) if not r['demo']]==['Updated']
    delete(p,'DB4B-00000'); delete(p,'record'); assert len(list_records(p,True))==10


def test_admin_and_ui(tmp_path,monkeypatch):
    monkeypatch.setenv('FP_DB_PATH',str(tmp_path/'ui.sqlite'))
    salt=b'z'*16; pw='test-admin-password'
    token=salt.hex()+':'+hashlib.scrypt(pw.encode(),salt=salt,n=16384,r=8,p=1,dklen=32).hex()
    monkeypatch.setenv('FP_ADMIN_VERIFIER',token)
    assert verify(pw,token) and not verify('wrong',token) and not verify(pw,'invalid')
    app=AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py',default_timeout=30).run()
    assert not app.exception
    next(r for r in app.radio if r.label=="Probe source").set_value('Bundled demo').run()
    app.button[0].click().run()
    assert not app.exception and len(app.dataframe)==1 and app.success
    app.sidebar.radio[0].set_value('Admin').run()
    app.text_input[0].set_value(pw); app.button[0].click().run()
    assert not app.exception and any(b.label=='Sign out' for b in app.sidebar.button)
    app.sidebar.button[0].click().run()
    assert app.text_input[0].label=='Administrator password'


def test_seed_without_archive(tmp_path, monkeypatch):
    import registry
    monkeypatch.setattr(registry, 'ARCHIVE', tmp_path/'missing.zip')
    p=tmp_path/'reg.sqlite'
    registry.initialize(p)
    assert len(registry.list_records(p))==10
