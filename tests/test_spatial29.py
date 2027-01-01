import pytest
from experimental.spatial29 import masks,grids,tile,CENTER,POLICIES

@pytest.mark.parametrize('seed',range(64))
def test_support(seed):
    p=masks(seed); u,e=grids(seed)
    assert len(u)==len(e)==16 and p['spatial_uniform']==u and p['spatial_exterior']==e
    assert len(set(u)&CENTER)==4 and not set(e)&CENTER
    assert len({tile(i) for i in u})==16 and len({tile(i) for i in e})==12
    assert set(u)-CENTER<=set(e)
    assert masks(seed)==masks(seed)
    assert tuple(p)==POLICIES

def test_all_phases_cover_grid():
    masks4=[set(grids(s)[0]) for s in range(4)]
    assert set.union(*masks4)==set(range(64))
    assert sum(map(len,masks4))==64
    for s in range(4):assert len({i%8 for i in masks4[s]})==4 and len({i//8 for i in masks4[s]})==4
