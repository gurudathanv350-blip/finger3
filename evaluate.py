"""Reproducible smoke benchmark; not an independent accuracy study."""
import numpy as np
from matcher import compare, extract
from registry import arrays


def variant(image, mode):
    if mode=='Partial': return image[10:145,10:140]
    if mode=='Damaged':
        probe=image.copy(); probe[38:67,60:99]=255
        return np.clip(probe.astype(float)+np.random.default_rng(17).normal(0,7,probe.shape),0,255).astype('uint8')
    return image


if __name__=='__main__':
    images,labels=arrays(); aug,al=arrays('train')
    refs=[extract(im)[0] for im in images]
    for mode in ['Full','Partial','Damaged','Archive variant #15']:
        correct=review=wrong_review=0
        for im,label in zip(images,labels):
            probe=aug[al==label][15] if mode.startswith('Archive') else variant(im,mode)
            q=extract(probe)[0]
            ranks=sorted(zip(labels,(compare(q,t) for t in refs)),key=lambda z:-z[1]['score'])
            good=ranks[0][0]==label; correct+=good
            lead=ranks[0][1]
            if lead['score']>=45 and lead['inliers']>=10 and lead['score']-ranks[1][1]['score']>=9:
                review+=good; wrong_review+=not good
        print(f'{mode}: top-ranked {correct}/{len(labels)}; correct review flags {review}; incorrect review flags {wrong_review}')
