"""Outils communs ISIC 2017. Prototype académique, pas de diagnostic clinique."""
from pathlib import Path
import json, random
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix

SIZE=224
FEATURES=['network','negative network','streaks','milia-like cysts']
TARGETS=['melanoma','seborrheic_keratosis']
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MEAN=torch.tensor([.485,.456,.406])[:,None,None]
STD=torch.tensor([.229,.224,.225])[:,None,None]
DISCLAIMER="Prototype de recherche : ne constitue pas un diagnostic médical."

def find_root(start=None):
    p=Path(start or Path.cwd()).resolve()
    for q in (p,*p.parents):
        if (q/'data'/'processed'/'224').is_dir(): return q
    raise FileNotFoundError('Ouvrir le projet Medical_Multimodal_Agent et exécuter le notebook 02 avec EXPORT=True.')

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def read_manifest(root,split,task=None):
    p=root/'data'/'processed'/'224'/split/'manifest.csv'
    df=pd.read_csv(p)
    needed=['image_id','image_path','processed_image','top','left','resized_height','resized_width','original_height','original_width']
    if task=='features': needed+=['superpixel_path','feature_path']
    if task=='classification': needed+=TARGETS
    if not set(needed)<=set(df.columns): raise ValueError(f'Colonnes manquantes : {set(needed)-set(df.columns)}')
    if df.empty or df[needed].isna().any().any() or not df.image_id.is_unique: raise ValueError(f'Manifeste invalide : {split}')
    for col in [c for c in needed if c.endswith('_path') or c=='processed_image']:
        if not all((root/str(p)).is_file() for p in df[col]): raise FileNotFoundError(f'{split}: fichiers absents dans {col}')
    if task=='classification' and (not df[TARGETS].isin([0,1]).all().all() or (df[TARGETS].sum(axis=1)>1).any()): raise ValueError('Cibles invalides')
    return df

def train_val(root,task):
    a,b=[read_manifest(root,s,task) for s in ('training','validation')]
    if set(a.image_id)&set(b.image_id): raise ValueError('Identifiants communs entre train et validation')
    return a,b

def rgb_read(path):
    with Image.open(path) as im: return np.array(im.convert('RGB'))

def letterbox(rgb):
    h,w=rgb.shape[:2]; scale=SIZE/max(h,w)
    nh,nw=max(1,round(h*scale)),max(1,round(w*scale))
    top,left=(SIZE-nh)//2,(SIZE-nw)//2
    img=np.zeros((SIZE,SIZE,3),np.uint8)
    img[top:top+nh,left:left+nw]=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    return img,(top,left,nh,nw)

def tensor_rgb(rgb,imagenet=True):
    t=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float()/255
    return (t-MEAN)/STD if imagenet else t

def bounds(row): return tuple(int(getattr(row,k)) for k in ('top','left','resized_height','resized_width'))

def valid_mask(geo):
    t,l,h,w=geo; m=np.zeros((SIZE,SIZE),np.float32); m[t:t+h,l:l+w]=1; return m

def crop_restore(prob,geo,shape):
    t,l,h,w=geo; H,W=shape
    return cv2.resize(prob[t:t+h,l:l+w],(W,H),interpolation=cv2.INTER_LINEAR)

def load_weights(path): return torch.load(path,map_location=DEVICE,weights_only=True)

def save_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))

# Architecture exacte du notebook 03 : aucune réinitialisation des poids appris.
def double_conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.BatchNorm2d(cout),nn.ReLU(),
                         nn.Conv2d(cout,cout,3,padding=1),nn.BatchNorm2d(cout),nn.ReLU())

class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.e1=double_conv(3,base)
        self.e2=double_conv(base,base*2)
        self.e3=double_conv(base*2,base*4)
        self.pool=nn.MaxPool2d(2)
        self.bridge=double_conv(base*4,base*8)
        self.u3=nn.ConvTranspose2d(base*8,base*4,2,stride=2)
        self.d3=double_conv(base*8,base*4)
        self.u2=nn.ConvTranspose2d(base*4,base*2,2,stride=2)
        self.d2=double_conv(base*4,base*2)
        self.u1=nn.ConvTranspose2d(base*2,base,2,stride=2)
        self.d1=double_conv(base*2,base)
        self.out=nn.Conv2d(base,1,1)

    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b))
        z=self.bridge(self.pool(c))
        z=self.d3(torch.cat([self.u3(z),c],dim=1))
        z=self.d2(torch.cat([self.u2(z),b],dim=1))
        z=self.d1(torch.cat([self.u1(z),a],dim=1))
        return self.out(z)


class Segmenter:
    def __init__(self,root):
        folder=root/'models'/'segmentation'; cfg=read_json(folder/'config.json')
        if cfg['size']!=SIZE: raise ValueError('Taille de segmentation incompatible')
        self.threshold=float(cfg['threshold']); self.model=UNet(int(cfg['base'])).to(DEVICE)
        self.model.load_state_dict(load_weights(folder/'unet_isic2017.pt')); self.model.eval()
    @torch.inference_mode()
    def __call__(self,path):
        rgb=rgb_read(path); x,g=letterbox(rgb)
        prob=torch.sigmoid(self.model(tensor_rgb(x,False)[None].to(DEVICE)))[0,0].cpu().numpy()
        return (crop_restore(prob,g,rgb.shape[:2])>=self.threshold).astype(np.uint8)

def geometry(mask,rgb):
    # Mesures descriptives, pas de score ABCD clinique ; aucune échelle physique.
    b=(mask>0).astype(np.uint8); area=int(b.sum())
    out={'area_pixels':area,'area_percent':100*area/b.size}
    if area==0: return {**out,'mask_empty':True}
    contours,_=cv2.findContours(b,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    perimeter=sum(cv2.arcLength(c,True) for c in contours)
    contour_area=sum(cv2.contourArea(c) for c in contours)
    x,y,w,h=cv2.boundingRect(b); crop=b[y:y+h,x:x+w].astype(bool)
    asym=lambda a,z: float(np.logical_xor(a,z).sum()/max(1,np.logical_or(a,z).sum()))
    return {**out,'mask_empty':False,'perimeter_pixels':float(perimeter),
            'circularity':float(4*np.pi*contour_area/(perimeter**2)) if perimeter else None,
            'asymmetry_horizontal_proxy':asym(crop,np.fliplr(crop)),
            'asymmetry_vertical_proxy':asym(crop,np.flipud(crop)),
            'mean_rgb':rgb[b.astype(bool)].mean(0).round(2).tolist()}

# Task 2 : décodage officiel ISIC, les listes JSON sont indexées par ID de région.
def decode_superpixels(path):
    rgb=rgb_read(path).astype(np.int32)
    return rgb[:,:,0]+(rgb[:,:,1]<<8)+(rgb[:,:,2]<<16)

def feature_truth(root,row):
    sp=decode_superpixels(root/row.superpixel_path); j=read_json(root/row.feature_path)
    if set(FEATURES)-set(j): raise ValueError(f'Clés manquantes : {row.image_id}')
    y=np.asarray([j[k] for k in FEATURES]).T
    if y.ndim!=2 or y.shape[1]!=4 or not np.isin(y,[0,1]).all() or sp.max()>=len(y): raise ValueError(f'Annotation incohérente : {row.image_id}')
    if sp.shape!=(int(row.original_height),int(row.original_width)): raise ValueError('Superpixels non alignés')
    return sp,y.astype(np.uint8)

def feature_target(root,row):
    sp,y=feature_truth(root,row); t,l,h,w=bounds(row)
    # Plus proche voisin : aucun nouvel identifiant créé. Les petites régions peuvent disparaître.
    ids=cv2.resize(sp.astype(np.float32),(w,h),interpolation=cv2.INTER_NEAREST).astype(np.int32)
    target=np.zeros((4,SIZE,SIZE),np.uint8); target[:,t:t+h,l:l+w]=y[ids].transpose(2,0,1)
    return target

def cache_features(root,df,split):
    dest=root/'data'/'cache_features_224'/split; dest.mkdir(parents=True,exist_ok=True)
    sums=np.zeros(4,np.float64); n=0
    for i,row in enumerate(df.itertuples(index=False),1):
        p=dest/(row.image_id+'.npy')
        if not p.exists(): np.save(p,feature_target(root,row))
        y=np.load(p,allow_pickle=False); sums+=y.sum((1,2)); n+=int(row.resized_height)*int(row.resized_width)
        if i%200==0 or i==len(df): print(split,i,'/',len(df))
    return sums,n

class FeatureDataset(Dataset):
    def __init__(self,root,df,split,augment=False): self.root=root; self.df=df.reset_index(drop=True); self.split=split; self.augment=augment
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; x=rgb_read(self.root/r.processed_image)
        y=np.load(self.root/'data'/'cache_features_224'/self.split/(r.image_id+'.npy'),allow_pickle=False)
        v=valid_mask(bounds(r))[None]
        if self.augment and random.random()<.5: x=x[:,::-1]; y=y[:,:,::-1]; v=v[:,:,::-1]
        return tensor_rgb(x),torch.from_numpy(y.copy()).float(),torch.from_numpy(v.copy()).float()

class FeatureNet(nn.Module):
    """ResNet18 comme encodeur + tête dense 4 canaux. Pas un ResNet classifieur par image."""
    def __init__(self,pretrained=False):
        super().__init__(); r=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem=nn.Sequential(r.conv1,r.bn1,r.relu,r.maxpool); self.l1=r.layer1; self.l2=r.layer2; self.l3=r.layer3
        self.head=nn.Sequential(nn.Conv2d(64+128+256,32,1),nn.ReLU(),nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,4,1))
        for block in (self.stem,self.l1,self.l2,self.l3): block.requires_grad_(False)
    def train(self,mode=True):
        super().train(mode)
        for block in (self.stem,self.l1,self.l2,self.l3): block.eval()
        return self
    def forward(self,x):
        a=self.l1(self.stem(x)); b=self.l2(a); c=self.l3(b)
        up=lambda z:F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False)
        return F.interpolate(self.head(torch.cat([a,up(b),up(c)],1)),size=x.shape[-2:],mode='bilinear',align_corners=False)

@torch.inference_mode()
def feature_scores(model,x): return torch.sigmoid(model(tensor_rgb(x)[None].to(DEVICE)))[0].cpu().numpy()

def per_superpixel(prob,geo,sp,n):
    ids=sp.ravel(); counts=np.bincount(ids,minlength=n); seen=counts>0
    result=np.zeros((n,4),np.float32)
    for k in range(4):
        native=crop_restore(prob[k],geo,sp.shape)
        sums=np.bincount(ids,weights=native.ravel(),minlength=n)
        result[seen,k]=sums[seen]/counts[seen]
    return result,seen

def feature_presence(prob,geo):
    # Score d'image pour VQA, distinct du score officiel par superpixel.
    t,l,h,w=geo; return prob[:,t:t+h,l:l+w].max((1,2))

def binary_metrics(y,s,threshold=.5):
    y=np.asarray(y,dtype=int); s=np.asarray(s); p=(s>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return {'auc':float(roc_auc_score(y,s)) if len(np.unique(y))==2 else None,
            'average_precision':float(average_precision_score(y,s)) if np.any(y) else None,
            'f1':float(f1_score(y,p,zero_division=0)), 'sensitivity':float(tp/(tp+fn)) if tp+fn else None,
            'specificity':float(tn/(tn+fp)) if tn+fp else None,'positives':int(y.sum()),'n':len(y)}

def best_threshold(y,s):
    if len(np.unique(y))<2: return .5
    return float(max(np.linspace(.05,.95,19),key=lambda t:(f1_score(y,s>=t,zero_division=0),-abs(t-.5))))

@torch.inference_mode()
def eval_features(root,model,df):
    model.eval(); ys=[]; scores=[]; iy=[]; ip=[]
    for r in df.itertuples(index=False):
        sp,y=feature_truth(root,r); prob=feature_scores(model,rgb_read(root/r.processed_image)); geo=bounds(r)
        s,seen=per_superpixel(prob,geo,sp,len(y)); ys.append(y[seen]); scores.append(s[seen]); iy.append(y[seen].max(0)); ip.append(feature_presence(prob,geo))
    return tuple(map(np.concatenate,[ys,scores]))+(np.stack(iy),np.stack(ip))

class FeatureTool:
    def __init__(self,root):
        folder=root/'models'/'features'; self.cfg=read_json(folder/'config.json')
        self.model=FeatureNet().to(DEVICE); self.model.load_state_dict(load_weights(folder/'resnet_features.pt')); self.model.eval()
    def __call__(self,path):
        rgb=rgb_read(path); x,g=letterbox(rgb); p=feature_scores(self.model,x); s=feature_presence(p,g)
        return {k:{'score':float(s[i]),'present':bool(s[i]>=self.cfg['presence_thresholds'][i])} for i,k in enumerate(FEATURES)}
    def heatmaps(self,path):
        rgb=rgb_read(path); x,g=letterbox(rgb); p=feature_scores(self.model,x)
        return np.stack([crop_restore(q,g,rgb.shape[:2]) for q in p])

# Task 3 : deux sorties binaires indépendantes, mêmes images que le challenge.
class ClassDataset(Dataset):
    def __init__(self,root,df,augment=False): self.root=root; self.df=df.reset_index(drop=True); self.augment=augment
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; x=rgb_read(self.root/r.processed_image)
        if self.augment and random.random()<.5: x=x[:,::-1]
        return tensor_rgb(x),torch.tensor(r[TARGETS].to_numpy(dtype=np.float32))

def classifier(pretrained=False):
    m=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    m.requires_grad_(False); m.fc=nn.Linear(m.fc.in_features,2); return m

@torch.inference_mode()
def eval_classifier(model,loader):
    model.eval(); ys=[]; ps=[]
    for x,y in loader:
        ps.append(torch.sigmoid(model(x.to(DEVICE))).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys),np.concatenate(ps)

class ClassTool:
    def __init__(self,root):
        folder=root/'models'/'classification'; self.cfg=read_json(folder/'config.json')
        self.model=classifier().to(DEVICE); self.model.load_state_dict(load_weights(folder/'resnet_classification.pt')); self.model.eval()
    @torch.inference_mode()
    def __call__(self,path):
        x,_=letterbox(rgb_read(path)); s=torch.sigmoid(self.model(tensor_rgb(x)[None].to(DEVICE)))[0].cpu().numpy()
        return {k:{'score':float(s[i]),'present':bool(s[i]>=self.cfg['thresholds'][i])} for i,k in enumerate(TARGETS)}
