import hashlib
import hmac
import io
import json
import sqlite3
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from matcher import extract

SEED = Path(__file__).parent / 'data' / 'demo_seed.npz'
ARCHIVE = Path(__file__).parent / 'data' / 'fingerdaatset1.zip'


@contextmanager
def connect(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def arrays(split='real', archive=None):
    archive = ARCHIVE if archive is None else archive
    if split == 'real' and archive == ARCHIVE and SEED.is_file():
        with np.load(SEED, allow_pickle=False) as data:
            return data['images'], data['labels']
    with Path(archive).open('rb') as file:
        if file.read(40).startswith(b'version https://git-lfs.github.com/'):
            raise ValueError('Dataset is a Git LFS pointer, not the ZIP contents.')
    with zipfile.ZipFile(archive) as z:
        def load(name):
            names = [p for p in z.namelist() if p.endswith('/np_data/'+name+'.npy')]
            if len(names) != 1: raise ValueError('Unexpected dataset layout.')
            return np.load(io.BytesIO(z.read(names[0])), allow_pickle=False)
        return load('img_'+split).squeeze(-1), load('label_'+split).ravel()


def initialize(path, seed=True):
    with connect(path) as db:
        db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY)')
        db.execute('''CREATE TABLE IF NOT EXISTS records (
          id TEXT PRIMARY KEY, name TEXT NOT NULL, finger TEXT NOT NULL,
          notes TEXT NOT NULL, demo INTEGER NOT NULL, template TEXT NOT NULL)''')
        if seed and db.execute("INSERT OR IGNORE INTO meta VALUES ('seed-v1')").rowcount:
            imgs,labels=arrays()
            for gray,label in zip(imgs,labels):
                template,_,_=extract(gray)
                db.execute('INSERT INTO records VALUES (?,?,?,?,?,?)',
                    (f'DB4B-{label:05d}',f'Synthetic subject {label:05d}', 'Unspecified',
                    'Supplied FVC2000 DB4 B derivative; not a real person.',1,json.dumps(template)))


def list_records(path, include_private=False):
    with connect(path) as db:
        return [dict(r) for r in db.execute('SELECT * FROM records WHERE demo=1 OR ? ORDER BY id',(int(include_private),))]


def save(path, identifier, name, finger, notes, template=None, update=False):
    identifier,name,finger = [x.strip() for x in (identifier,name,finger)]
    if not all((identifier,name,finger)) or identifier.upper().startswith('DB4B-'):
        raise ValueError('Enter ID, name and finger. DB4B- is reserved.')
    if template is not None and len(template['points'])<8:
        raise ValueError('Enrollment needs at least eight usable minutiae.')
    with connect(path) as db:
        if update:
            result=db.execute('UPDATE records SET name=?,finger=?,notes=?,template=COALESCE(?,template) WHERE id=? AND demo=0',
                (name,finger,notes,json.dumps(template) if template is not None else None,identifier))
            if not result.rowcount: raise ValueError('Record no longer exists.')
        else:
            if template is None: raise ValueError('An enrollment image is required.')
            db.execute('INSERT INTO records VALUES (?,?,?,?,0,?)',(identifier,name,finger,notes,json.dumps(template)))


def delete(path, identifier):
    with connect(path) as db:
        db.execute('DELETE FROM records WHERE id=? AND demo=0',(identifier,))


def verify(password, verifier):
    try:
        salt, expected = map(bytes.fromhex, verifier.split(':'))
        if len(salt)!=16 or len(expected)!=32: return False
        actual=hashlib.scrypt(password.encode(),salt=salt,n=16384,r=8,p=1,dklen=32)
        return hmac.compare_digest(actual,expected)
    except (ValueError,AttributeError):
        return False
