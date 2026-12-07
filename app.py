import json
import logging
import tempfile
import zipfile
import os
import sqlite3
import time
from pathlib import Path

import streamlit as st
from PIL import Image

from matcher import compare, decode, extract
from evaluate import variant
from registry import arrays, delete, initialize, list_records, save, verify

st.set_page_config(page_title='Fingerprint Workbench',page_icon='🔎',layout='wide')


def setting(key, default=''):
    try:
        return os.environ.get(key, str(st.secrets.get(key,default)))
    except FileNotFoundError:
        return os.environ.get(key,default)


path=setting('FP_DB_PATH',str(Path(tempfile.gettempdir()) / 'forensic-fingerprint-workbench' / 'registry.sqlite3'))
verifier=setting('FP_ADMIN_VERIFIER')
if not verifier or time.time()>st.session_state.get('expires',0):
    st.session_state['admin']=False
admin=st.session_state.get('admin',False)
demo_enabled=setting('FP_ENABLE_DEMO','true').lower()=='true'
try:
    initialize(path,seed=demo_enabled)
except (OSError, sqlite3.Error, ValueError, zipfile.BadZipFile, KeyError) as exc:
    logging.getLogger(__name__).exception('Registry initialization failed (demo=%s, db=%s)', demo_enabled, path)
    if isinstance(exc, sqlite3.Error):
        st.error('SQLite could not initialize. Remove an invalid FP_DB_PATH override or set it to a writable SQLite file path.')
    else:
        st.error('Demo data could not load. Commit data/demo_seed.npz or set FP_ENABLE_DEMO = false in app Secrets.')
    st.caption('See the Streamlit app logs for the underlying exception.')
    st.stop()

st.title('Forensic Fingerprint Workbench')
st.caption('Training-free candidate search • research and demonstration only')
page=st.sidebar.radio('Workspace',['Identify','Admin','About'])
if admin and st.sidebar.button('Sign out'):
    st.session_state.pop('result',None)
    st.session_state['admin']=False
    st.rerun()
formats=['png','jpg','jpeg','bmp','tif','tiff','webp']
errors=(ValueError,OSError,Image.DecompressionBombError,sqlite3.Error)

if page=='Identify':
    st.info('Public searches use synthetic records only. Scores are similarity measures, not probabilities or identification decisions.')
    if admin: st.caption('Signed-in searches also include private records.')
    source=st.radio('Probe source',['Upload','Mobile / webcam']+(['Bundled demo'] if demo_enabled else []),horizontal=True)
    sample=None
    probe=None
    if source=='Bundled demo':
        label=st.selectbox('Synthetic subject',range(10),format_func=lambda i:f'DB4B-{i:05d}')
        mode=st.selectbox('Probe condition',['Full','Partial','Damaged'])
        imgs,labels=arrays()
        sample=variant(imgs[labels==label][0],mode)
        st.caption('This probe is derived from the enrolled image; it is not an independent capture.')
    elif source=='Upload':
        probe=st.file_uploader('Upload fingerprint',type=formats)
    else:
        probe=st.camera_input('Photograph a flat fingerprint impression')
    invert=st.checkbox('Invert polarity (light ridges on dark background)')
    if st.button('Search registry',type='primary',disabled=probe is None and sample is None):
        try:
            gray=sample if sample is not None else decode(probe.getvalue())
            template,sk,_=extract(gray,invert)
            a,b=st.columns(2)
            a.image(gray,caption='Probe',clamp=True); b.image(sk.astype('uint8')*255,caption='Extracted ridge skeleton',clamp=True)
            st.write(f"Usable minutiae: {len(template['points'])}")
            rows=[r for r in list_records(path,admin) if demo_enabled or not r['demo']]
            if len(template['points'])<8:
                st.warning('Insufficient ridge detail. Try a sharper or larger crop.')
            elif not rows:
                st.info('No searchable records.')
            else:
                with st.spinner('Aligning minutiae against enrolled records…'):
                    ranked=sorted([(compare(template,json.loads(r['template'])),r) for r in rows],key=lambda x:-x[0]['score'])
                lead=ranked[0][0]
                margin=lead['score']-(ranked[1][0]['score'] if len(ranked)>1 else 0)
                if lead['score']>=45 and lead['inliers']>=10 and margin>=9:
                    st.success('Candidate for manual review — not a confirmed identification.')
                else:
                    st.warning('Inconclusive: insufficient or ambiguous agreement.')
                st.dataframe([{'Record ID':r['id'],'Registered name':r['name'],'Finger':r['finger'],'Similarity':round(m['score'],1),'Paired minutiae':m['inliers']} for m,r in ranked[:5]],hide_index=True)
                with st.expander('Top-ranked record details (unverified)'):
                    r=ranked[0][1]
                    st.text(f"{r['name']} | {r['id']} | {r['finger']}\n{r['notes']}")
        except errors:
            st.error('Could not process the probe or read the registry. Try a supported, smaller image.')
elif page=='Admin':
    if not verifier:
        st.warning('Admin login is disabled until FP_ADMIN_VERIFIER is configured. See the README.')
    elif not admin:
        with st.form('login',clear_on_submit=True):
            password=st.text_input('Administrator password',type='password',max_chars=256)
            if st.form_submit_button('Sign in'):
                now=time.time()
                if now<st.session_state.get('next_attempt',0): st.warning('Wait before retrying.')
                elif verify(password,verifier):
                    st.session_state.update(admin=True,expires=now+1800,next_attempt=0)
                    st.rerun()
                else:
                    st.session_state['next_attempt']=now+3
                    st.error('Invalid credentials.')
    else:
        if st.session_state.pop('saved',False): st.success('Registry updated.')
        rows={r['id']:r for r in list_records(path,True) if not r['demo']}
        mode=st.radio('Action',['Add','Update','Delete'],horizontal=True)
        if mode!='Add' and not rows: st.info('No administrator-managed records. Demo references are read-only.')
        else:
            selected=st.selectbox('Record',list(rows)) if mode!='Add' else None
            r=rows.get(selected,{})
            with st.form('edit-'+mode+'-'+str(selected)):
                if mode=='Delete':
                    confirmed=st.checkbox('Permanently delete this enrollment from the active registry')
                else:
                    identifier=selected or st.text_input('Record ID',max_chars=64)
                    name=st.text_input('Registered name or alias',r.get('name',''),max_chars=100)
                    finger=st.text_input('Finger designation',r.get('finger',''),max_chars=64)
                    notes=st.text_area('Notes',r.get('notes',''),max_chars=500)
                    upload=st.file_uploader('Enrollment image (optional for update)',type=formats)
                    inv=st.checkbox('Invert enrollment polarity')
                if st.form_submit_button(mode):
                    try:
                        if mode=='Delete':
                            if not confirmed: raise ValueError('Confirm deletion first.')
                            delete(path,selected)
                        else:
                            template=extract(decode(upload.getvalue()),inv)[0] if upload else None
                            save(path,identifier,name,finger,notes,template,update=mode=='Update')
                        st.session_state['saved']=True
                        st.rerun()
                    except sqlite3.IntegrityError: st.error('That record ID already exists.')
                    except ValueError as e: st.error(str(e))
                    except errors: st.error('Could not process the image or update the registry.')
else:
    st.markdown('''### How it works
    The app estimates ridge orientation and spacing from each image, reconstructs visible ridge contrast with Gabor filters, then skeletonizes and detects ridge endings and bifurcations. Translation, rotation and scale hypotheses are checked using one-to-one minutiae agreement.

    ### Capture tips
    Fill the frame with a flat, well-lit print. Avoid glare, blur and perspective distortion. A phone camera is not a fingerprint sensor; upload a cropped scanner image if camera capture is unsuitable.

    ### Limits
    Built for 2D images, not raw OCT volumes. The demo data, including its augmented probes, cannot establish real-world accuracy. Missing ridge detail cannot be recovered reliably. Do not use in casework or for identity decisions.''')
