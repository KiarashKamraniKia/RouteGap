from pathlib import Path
import random
import pytest,numpy as np,torch
from torch import nn
from routegap.data import select,groups,check
from routegap.model import pack,attention,CELLS
from routegap.stats import decide,ci
from train import fit,predict
from ablate import holm
torch.set_num_threads(2)

@pytest.mark.parametrize('name',['far','outside','near','random','uniform'])
def test_budget(name):
    for k in (8,16,20):
        s=select(name,k)
        assert s==sorted(set(s)) and len(s)==k and 0<=min(s)<=max(s)<64
        if name in ('far','near','outside'):
            g=groups(s);assert len(g)==1024 and (g==0).sum()==256 and (g==1).sum()==16*k
def test_geometry():
    assert set(select('far',16)).isdisjoint(select('near',16))
    for s in ([0,0],[18],[8,1],[-1],[64],[]):
        with pytest.raises(ValueError):groups(s)
    with pytest.raises(ValueError):select('outside',49)
def test_bbox():
    x=torch.zeros(3,3,512,512);x[1,:,130,129]=1;check(x)
    x[1,:,100,120]=1
    with pytest.raises(ValueError):check(x)
def test_position():
    ids=torch.tensor([1]+[99]*64+[7,8]);short,pos=pack(ids,99,[2,60])
    assert short.tolist()==[1,99,99,7,8] and pos.tolist()==[0,3,61,65,66]
    assert pack(ids,99,[2,60],True)[1].tolist()==list(range(5))
    with pytest.raises(ValueError):pack(ids,99,[1,1])
class Attention(nn.Module):
    def __init__(self):
        super().__init__();self.num_heads=2
        self.q_proj=nn.Linear(8,8);self.k_proj=nn.Linear(8,8);self.v_proj=nn.Linear(8,8);self.out_proj=nn.Linear(8,8)

@pytest.mark.parametrize('mode',['replay','cut'])
def test_edge_direction_and_closed(mode):
    torch.manual_seed(8);att=Attention()
    g=torch.tensor([0,1,2,1,0,2])
    h=torch.randn(1,6,8).repeat(3,1,1);h[:,g==0]=torch.randn(3,2,8)
    h=torch.cat([h[:2]]*4+[h[2:]])
    y=attention(att,h,g,CELLS,mode)
    assert torch.allclose(y[2,g==2],y[3,g==2]) and not torch.allclose(y[2,g==1],y[3,g==1])
    assert torch.allclose(y[4,g==1],y[5,g==1]) and not torch.allclose(y[4,g==2],y[5,g==2])
    for _ in range(3):y=attention(att,y+h,g,CELLS,mode)
    assert torch.allclose(y[6,g!=0],y[7,g!=0])
    assert not torch.allclose(y[4,g==1],y[5,g==1],atol=1e-7)
def test_native_equivalent():
    torch.manual_seed(42);att=Attention();h=torch.randn(3,6,8)
    g=torch.tensor([0,1,2]*2)
    q,k,v=[fn(h).view(3,6,2,4).transpose(1,2) for fn in (att.q_proj,att.k_proj,att.v_proj)]
    y=(torch.softmax((q@k.transpose(-1,-2))/2,dim=-1)@v).transpose(1,2).reshape_as(h)
    assert torch.allclose(att.out_proj(y),attention(att,h,g,['11'],'replay'),atol=1e-6)
def test_gate():
    yes=dict(mean=-.6,lo=-.9,hi=-.2)
    assert decide(.90,.8,1,.8,yes)=='GO'
    assert decide(.8,.8,1,.8,yes)=='STOP_BASE'
    assert decide(.9,.8,1,.6,yes)=='STOP_SIGNAL'
    assert decide(.9,.8,1,.8,dict(mean=.1,lo=-.3,hi=.4))=='STOP_SMALL'
    assert decide(.9,.8,1,.8,dict(mean=.6,lo=-.3,hi=.9))=='STOP_UNCERTAIN'
def test_statistics():
    assert np.allclose(holm([.04,.001,.03]),[.06,.003,.06])
    assert ci([4,4],np.array([[0,1],[1,1]]))==dict(mean=4.,lo=4.,hi=4.)
def test_probe_loss_gradient_checkpoint(tmp_path):
    torch.manual_seed(173);x=torch.randn(160,2);y=x[:,0]*x[:,1];p=tmp_path/'pr.pt'
    val=fit(x[:120],y[:120],x[120:],y[120:],p)
    assert val<.02 and torch.allclose(predict(p,x),predict(p,x))
    x.requires_grad_();loss=nn.SmoothL1Loss()(x[:,0],y);loss.backward()
    assert 0<loss.item() and torch.isfinite(x.grad).all() and x.grad.norm()>0

def test_reference_independent_of_live_states():
    torch.manual_seed(173)
    att=Attention()
    g=torch.tensor([0,1,2,1,0,2])
    x=torch.randn(9,6,8)
    changed=x.clone()
    changed[:-1] += 2.5
    assert torch.equal(attention(att,x,g,CELLS,'replay')[-1],
                       attention(att,changed,g,CELLS,'replay')[-1])
    with pytest.raises(ValueError):
        attention(att,x[:-1],g,CELLS,'replay')
    with pytest.raises(ValueError):
        attention(att,x,g,['11','10','01','x0'],'replay')


def test_support_across_budgets_and_seeds():
    center=set(select('oracle',16))
    for seed in range(12):
        for k in range(1,49):
            for policy in ('far','near','outside'):
                idx=select(policy,k,seed)
                assert idx==sorted(set(idx)) and len(idx)==k
                assert not center.intersection(idx) and min(idx)>=0 and max(idx)<64
