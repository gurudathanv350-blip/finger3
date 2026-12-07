"""Training-free ridge reconstruction and geometric minutiae verification."""
import io
import cv2 as cv
import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.distance import cdist
from skimage.morphology import skeletonize, remove_small_objects


def decode(raw):
    if len(raw) > 12_000_000:
        raise ValueError('Image exceeds 12 MB.')
    with Image.open(io.BytesIO(raw)) as im:
        if im.width * im.height > 18_000_000:
            raise ValueError('Image exceeds 18 megapixels.')
        return np.array(ImageOps.exif_transpose(im).convert('L'))


def extract(gray, invert=False):
    if min(gray.shape) < 42:
        raise ValueError('Image is too small.')
    if max(gray.shape) > 640:
        s = 640 / max(gray.shape)
        gray = cv.resize(gray, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
    if invert:
        gray = 255-gray
    f = cv.createCLAHE(2.0, (4, 4)).apply(gray).astype('float32') / 255
    blur = lambda a, sigma: cv.GaussianBlur(a, (0, 0), sigma)
    local = f - blur(f, 6)
    sd = np.sqrt(np.maximum(blur(local**2, 5), 0))
    x, y = cv.Sobel(f,-1,1,0), cv.Sobel(f,-1,0,1)
    a,b,c = blur(x*x,3),blur(y*y,3),blur(x*y,3)
    theta = np.mod(.5*np.arctan2(2*c,a-b), np.pi)
    coh = np.hypot(a-b,2*c)/(a+b+1e-5)
    mask = cv.morphologyEx(((sd > .027) & (coh > .22)).astype('uint8'),cv.MORPH_CLOSE,np.ones((7,7),np.uint8))
    mask[[0,-1],:] = 0; mask[:,[0,-1]]=0
    distance = cv.distanceTransform(mask,cv.DIST_L2,5)
    angles = np.arange(8)*np.pi/8
    bins = np.rint(theta*8/np.pi).astype(int)%8
    best = -1; response = local; chosen = 7
    roi = distance > 3
    for period in (4, 5.5, 7, 9, 12, 16, 22):
        g = np.zeros_like(f)
        for i, angle in enumerate(angles):
            k = cv.getGaborKernel((29,29), .46*period, angle, period, .75, 0, ktype=cv.CV_32F)
            k -= k.mean(); k /= np.linalg.norm(k)+1e-6
            r = cv.filter2D(local,-1,k)
            g[bins==i] = r[bins==i]
        merit = np.mean(np.abs(g[roi])) / np.sqrt(period) if roi.any() else 0
        if merit > best:
            best,response,chosen = merit,g,period
    # Blend observed and filtered ridges only where an orientation is visible.
    enhanced = .40*local/(sd+.025) + .60*response/(blur(abs(response),5)+.04)
    ridges = remove_small_objects((enhanced < -.12) & (mask > 0), min_size=12)
    sk = skeletonize(ridges)
    p = np.pad(sk.astype(np.int8),1); h,w=sk.shape
    ring = [p[1+dy:1+dy+h,1+dx:1+dx+w] for dx,dy in ((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1))]
    cn = sum(abs(ring[i]-ring[(i+1)%8]) for i in range(8))//2
    ys,xs = np.where(sk & (distance > max(5,chosen*.8)) & ((cn==1)|(cn==3)))
    pts=[]
    for yy,xx in sorted(zip(ys,xs),key=lambda q: -float(coh[q]*sd[q])):
        if any((xx-t[0])**2+(yy-t[1])**2 < 25 for t in pts): continue
        pts.append([int(xx),int(yy),float(theta[yy,xx]),int(cn[yy,xx])])
        if len(pts)==120: break
    return {'points':pts,'period':chosen}, sk, mask


def angle_diff(a,b):
    return abs((a-b+np.pi/2)%np.pi-np.pi/2)


def compare(query, reference):
    """Vote for similarity transforms, then score one-to-one geometric inliers."""
    q,r = [np.asarray(t['points'],dtype=float).reshape(-1,4) for t in (query,reference)]
    empty = {'score':0.,'inliers':0}
    if min(len(q),len(r))<6: return empty
    ratio = reference['period']/query['period']
    i,j=np.where(q[:,3,None]==r[:,3]); da=r[j,2]-q[i,2]
    best=empty
    for scale in sorted(set(np.clip([.75,.9,1,1.1,1.3,ratio*.85,ratio,ratio*1.15],.35,3.2))):
        rot=np.r_[da,da+np.pi]; qi=np.tile(i,2); rj=np.tile(j,2)
        cs,sn=np.cos(rot),np.sin(rot)
        x,y=q[qi,:2].T
        tx=r[rj,0]-scale*(cs*x-sn*y); ty=r[rj,1]-scale*(sn*x+cs*y)
        candidates=set()
        for shift in (0,.5):
            bins=np.column_stack((np.floor((rot%(2*np.pi))/.24+shift),np.floor(tx/9+shift),np.floor(ty/9+shift))).astype(int)
            _,ind,counts=np.unique(bins,axis=0,return_index=True,return_counts=True)
            candidates.update(ind[np.argsort(counts)[-10:]].tolist())
        for k in candidates:
            m=np.array([[cs[k],sn[k]],[-sn[k],cs[k]]]); xy=scale*q[:,:2]@m+[tx[k],ty[k]]
            d=cdist(xy,r[:,:2]); ok=(d<=max(3.5,min(7,reference['period']*.72))) & (angle_diff(q[:,2,None]+rot[k],r[:,2])<.43)
            d[~ok]=np.inf
            d += (q[:,3,None]!=r[:,3])*1.8
            pairs=np.argwhere(np.isfinite(d)); usedq=set(); usedr=set(); hits=[]
            for u,v in sorted(pairs,key=lambda uv:d[tuple(uv)]):
                if u not in usedq and v not in usedr:
                    usedq.add(u);usedr.add(v);hits.append((u,v))
            n=len(hits)
            if n<3: continue
            span=np.linalg.norm(np.ptp(xy[list(usedq)],axis=0))
            score=100*n/(min(len(q),len(r))+6)*min(1,n/10)*min(1,span/(5*reference['period']))
            if score>best['score']: best={'score':float(score),'inliers':n}
    return best
