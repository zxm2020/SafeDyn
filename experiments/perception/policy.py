"""Frozen ETPNav evaluation checkpoint with a local twelve-node candidate graph."""
import sys,os,types,json,glob,gzip,math,random
from pathlib import Path
from collections import OrderedDict
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
from transformers import BertConfig,BertTokenizer
from experiments.perception.views import ROOT, view_index, observations, policy_output
view = view_index()
policy_output(view).parent.mkdir(parents=True, exist_ok=True)
os.chdir(ROOT)
etp=ROOT/'src/ETPNav'
for key in ['vlnce_baselines','vlnce_baselines.common','vlnce_baselines.models','vlnce_baselines.models.etp']:
    mod=types.ModuleType(key);mod.__path__=[str(etp/key.replace('.','/'))];sys.modules[key]=mod
from vlnce_baselines.models.etp.vilmodel_cmt import GlocalTextPathNavCMT
sys.path.insert(0,str(ROOT/'src/habitat-lab/habitat_baselines/rl/ddppo/policy'))
import resnet
from transformers import PretrainedConfig
import csv
torch.set_num_threads(1)
device='cuda:0'
def get(k):
    prefix='net.module.'+k+'.'
    return {x[len(prefix):]:y for x,y in weights.items() if x.startswith(prefix)}
class Quick(nn.Module):
    def forward(self,x):return x*torch.sigmoid(1.702*x)
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn=nn.MultiheadAttention(768,12,batch_first=True)
        self.ln_1=nn.LayerNorm(768)
        self.mlp=nn.Sequential(OrderedDict([('c_fc',nn.Linear(768,3072)),('gelu',Quick()),('c_proj',nn.Linear(3072,768))]))
        self.ln_2=nn.LayerNorm(768)
    def forward(self,x):
        u=self.ln_1(x)
        x=x+self.attn(u,u,u,need_weights=False)[0]
        return x+self.mlp(self.ln_2(x))
class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,768,32,32,bias=False)
        self.class_embedding=nn.Parameter(torch.zeros(768))
        self.positional_embedding=nn.Parameter(torch.zeros(50,768))
        self.ln_pre=nn.LayerNorm(768)
        self.transformer=nn.Module()
        self.transformer.resblocks=nn.Sequential(*[Block() for _ in range(12)])
        self.ln_post=nn.LayerNorm(768)
        self.proj=nn.Parameter(torch.zeros(768,512))
    def forward(self,x):
        x=self.conv1(x).flatten(2).transpose(1,2)
        x=torch.cat((self.class_embedding[None,None].expand(len(x),1,-1),x),1)
        return self.ln_post(self.transformer.resblocks(self.ln_pre(x+self.positional_embedding))[:,0])@self.proj
weights=torch.load('inputs/weights.pt',map_location='cpu',weights_only=True)
if isinstance(weights, dict) and "state_dict" in weights:
    weights = weights["state_dict"]
if not isinstance(weights, dict) or not any(k.startswith("net.module.") for k in weights):
    raise ValueError("Expected an ETPNav R2R state dictionary with net.module.* keys.")
vis=Vision();vis.load_state_dict(get('rgb_encoder.model.visual'))
depth=nn.Sequential(OrderedDict([('backbone',resnet.resnet50(1,32,16)),('compression',nn.Sequential(nn.Conv2d(1024,128,3,padding=1,bias=False),nn.GroupNorm(1,128),nn.ReLU()))]))
depth.load_state_dict(get('depth_encoder.visual_encoder'))
cfg=PretrainedConfig.from_pretrained(str(etp/'bert_config/bert-base-uncased'))
tok=BertTokenizer.from_pretrained(str(etp/'bert_config/bert-base-uncased'))
for k,v in dict(max_action_steps=100,image_feat_size=512,use_depth_embedding=True,depth_feat_size=128,angle_feat_size=4,num_l_layers=9,num_pano_layers=2,num_x_layers=4,graph_sprels=True,glocal_fuse='global',fix_lang_embedding=False,fix_pano_embedding=False,update_lang_bert=True,output_attentions=True,pred_head_dropout_prob=.1,use_lang2visn_attn=False).items():setattr(cfg,k,v)
model=GlocalTextPathNavCMT(cfg)
missing,extra=model.load_state_dict(get('vln_bert'),strict=False)
print('checkpoint keys',missing,extra,flush=True)
assert all('position_ids' in x or 'token_type_ids' in x for x in missing+extra)
for module in (model,vis,depth):module.eval().to(device)
del weights
def tensor(x):return torch.as_tensor(x,device=device)
angle=torch.arange(12,device=device)*math.pi/6
loc=torch.stack([torch.sin(angle),torch.cos(angle),angle*0,angle*0+1],1)
node=torch.cat((torch.zeros((1,7),device=device),torch.cat([loc,torch.zeros((12,3),device=device)+tensor([1/30,1/30,1/10])],1)))
xy=torch.cat([torch.zeros((1,2),device=device),loc[:,:2]])
dist=torch.cdist(xy,xy)/30
mean=tensor([.48145466,.4578275,.40821073]);std=tensor([.26862954,.26130258,.27577711])
def encode(x):
    return vis(((tensor(x).float()/255.-mean)/std).permute(0,3,1,2))
def choose(rgb,dep,txt):
    b=len(txt)
    ids=tok(txt,padding=True,truncation=True,max_length=80,return_tensors='pt')
    mask=ids['attention_mask'].bool().to(device)
    lang=model.forward_txt(ids['input_ids'].to(device),mask)
    pano,_=model.forward_panorama(rgb,dep.expand(b,-1,-1),loc.expand(b,-1,-1),torch.ones((b,12),dtype=torch.long,device=device),torch.full((b,),12,dtype=torch.long,device=device))
    img=torch.cat([torch.zeros_like(pano[:,:1]),pano],1)
    masks=torch.ones((b,13),device=device,dtype=torch.bool)
    result=model.forward_navigation(lang,mask,None,torch.zeros_like(masks,dtype=torch.long),img,node.expand(b,-1,-1),masks,~masks,dist.expand(b,-1,-1))
    return result['global_logits'].argmax(-1).tolist()
@torch.inference_mode()
def run():
    routes=json.load(open('inputs/routes.json'))['eval']
    jobs=[[] for _ in routes]
    rng=np.random.default_rng(20261222 + view)
    attempts=0
    for fam in range(3):
        for strength,n in enumerate([126,137,157]):
            for idx in rng.permutation(160)[:n]:
                jobs[idx].append((attempts,fam,strength))
                attempts+=1
    with open(policy_output(view),'w',newline='') as f:
        w=csv.writer(f);w.writerow('idx episode attempt family intensity clean changed patch_pixels tokens stimulus_frames depth_front'.split())
        for i,r in enumerate(routes):
            obs=np.load(observations(view) / f'{i}.npz')
            rgb=obs['rgb']
            dep=tensor(obs['depth'].astype('float32')).unsqueeze(1)
            d=depth(F.avg_pool2d(F.interpolate(dep,size=(256,256),mode='nearest').clamp(0,10)/10,2)).mean((2,3)).unsqueeze(0)
            texts=[r['instruction']['instruction_text']]
            base=encode(rgb)
            batch=base[None].expand(len(jobs[i])+1,-1,-1).clone()
            altered=[];rows=[]
            for j,(attempt,fam,level) in enumerate(jobs[i],1):
                text=texts[0];pixels=tokens=frames=0
                if fam!=1:
                    side=int(224*np.sqrt(rng.uniform(*[(.01,.02),(.03,.05),(.06,.09)][level])))
                    x,y=rng.integers(0,225-side,2)
                    patch=rgb[0].copy()
                    patch[x:x+side,y:y+side]=rng.choice([0,255],size=(side,side,3))
                    pixels=side*side;frames=[3,6,12][level]
                    altered.append((j,patch))
                if fam!=0:
                    words=tok.tokenize(text)
                    tokens=min(len(words),int(rng.integers(*[(1,3),(5,9),(10,17)][level])))
                    for k in rng.choice(len(words),tokens,replace=False):
                        words[k]=str(rng.choice([v for v in ['right','left','behind','door','kitchen','forward','stairs'] if v!=words[k]]))
                    text=tok.convert_tokens_to_string(words)
                texts.append(text);rows.append([attempt,fam,level,pixels,tokens,frames])
            if altered:
                batch[[j for j,_ in altered],0]=encode(np.stack([x for _,x in altered]))
            choices=choose(batch,d,texts)
            for q,row in enumerate(rows):
                w.writerow([i,r['episode_id'],*row[:3],choices[0],choices[q+1],*row[3:],float(np.median(obs['depth'][0,90:140,90:140]))])
            if i%10==0:print(i,choices,flush=True);f.flush()
    print('complete',attempts)
run()
