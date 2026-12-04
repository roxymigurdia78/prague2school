"""Portable numeric brightness model, using the original sRGB feature definitions."""
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageCms,ImageOps
from scipy.interpolate import BSpline

FEATURES=('p05_Lstar','dark_L_lt5_pct','mean_Lstar','p95_Lstar')


def image_features(path):
    """Measure displayed opaque RGB without resizing; P05 is not a semantic shadow mask."""
    with Image.open(path) as original:
        image=ImageOps.exif_transpose(original)
        if original.info.get('icc_profile'):
            image=ImageCms.profileToProfile(image,ImageCms.ImageCmsProfile(io.BytesIO(original.info['icc_profile'])),
                                          ImageCms.createProfile('sRGB'),outputMode='RGB')
        else:image=image.convert('RGB')
        rgb=np.asarray(image,dtype=np.float64)/255
    linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    y=linear@np.array([.2126,.7152,.0722])
    lightness=np.where(y>(6/29)**3,116*np.cbrt(y)-16,(29/3)**3*y)
    p05,p95=np.percentile(lightness,[5,95])
    return dict(p05_Lstar=float(p05),dark_L_lt5_pct=float(np.mean(lightness<5)*100),
                mean_Lstar=float(lightness.mean()),p95_Lstar=float(p95))


class BrightnessModel:
    def __init__(self,path):
        self.path=Path(path).resolve()
        payload=self.path.read_bytes()
        self.revision=sha256(payload).hexdigest()
        data=json.loads(payload)
        if data['protocol']!='brightness-spline-numeric-v1' or tuple(data['features'])!=FEATURES:
            raise ValueError('対応する明るさ4特徴量モデルではありません。')
        if data['include_bias'] is not False or data['extrapolation']!='constant' or len(data['splines'])!=4:
            raise ValueError('未対応のスプライン設定です。')
        self.id=data['id'];self.data=data
        self.splines=[]
        for item in data['splines']:
            t=np.asarray(item['t'],dtype=float);c=np.asarray(item['c'],dtype=float);k=item['k']
            if type(k) is not int or not np.isfinite(t).all() or not np.isfinite(c).all():raise ValueError('モデルの数値が不正です。')
            self.splines.append((BSpline(t,c,k,extrapolate=False),float(t[k]),float(t[-k-1])))
        self.mean=np.asarray(data['scale_mean']);self.scale=np.asarray(data['scale_scale']);self.coef=np.asarray(data['ridge_coef'])
        if self.mean.shape!=self.scale.shape or self.mean.shape!=self.coef.shape or not np.isfinite(np.r_[self.mean,self.scale,self.coef]).all() or np.any(self.scale<=0):
            raise ValueError('モデルの係数が不正です。')
        fixtures=data['verification']['fixtures']
        predicted=self.predict_matrix(np.array([r['x'] for r in fixtures]))
        if np.max(np.abs(predicted-np.array([r['prediction'] for r in fixtures])))>1e-10:
            raise ValueError('HPCの学習済みモデルとの一致確認に失敗しました。')

    def predict_matrix(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=2 or x.shape[1]!=4 or not np.isfinite(x).all():raise ValueError('4特徴量の有限な数値が必要です。')
        basis=[bs(np.clip(x[:,i],low,high))[:,:-1] for i,(bs,low,high) in enumerate(self.splines)]
        joined=np.column_stack(basis)
        return ((joined-self.mean)/self.scale)@self.coef+float(self.data['ridge_intercept'])

    def score(self,features):
        x=[features[key] for key in FEATURES]
        return {'score':float(self.predict_matrix([x])[0]),
                'outside_training_range':[key for key,value,(_,low,high) in zip(FEATURES,x,self.splines) if not low<=value<=high]}
