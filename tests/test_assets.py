import pytest, torch
from pathlib import Path
from routegap.data import units, select, images
from routegap.model import Engine

pytestmark = pytest.mark.skipif(
    not Path("assets/pets/splits.json").exists(), reason="Run prepare.py first"
)


def test_dataset():
    tr = units("train")
    te = units("test")
    oo = units("ood")
    assert set(r["cat"] for r in tr).isdisjoint(r["cat"] for r in te)
    assert torch.equal(images(tr[0]), images(tr[0]))
    assert torch.equal(*images(oo[0])[1:].unbind(0))
    assert images(te[0], True).shape == (3, 3, 512, 512)


@pytest.mark.skipif(
    not Path("assets/model/model.safetensors").exists(), reason="Pinned weights missing"
)
@torch.inference_mode()
def test_real_model():
    m = Engine()
    x = images(units("smoke")[0])
    idx = select("far", 16)
    # The connector concatenates exactly the 16 patches of each tile.
    grid = torch.arange(1024).reshape(1, 1024, 1)
    folded = m.core.connector.pixel_shuffle(grid, 4)[0]
    for i in range(64):
        r, c = divmod(i, 8)
        assert set(folded[i].tolist()) == set(
            grid.view(32, 32)[4 * r : 4 * r + 4, 4 * c : 4 * c + 4].reshape(-1).tolist()
        )
    z = m.encode(x, idx, cells=("11", "00"))
    assert z.shape == (5, 64, 576)
    assert torch.allclose(
        m.native(x[:2]), m.read(z[:2], list(range(64))), atol=0.002, rtol=0
    )
    assert torch.allclose(z[2, idx], z[3, idx], atol=1e-5)

    recorded = {}

    def capture_decoder_input(module, args, kwargs):
        for key in ("input_ids", "position_ids", "image_hidden_states"):
            recorded[key] = kwargs[key].clone()

    hook = m.net.register_forward_pre_hook(capture_decoder_input, with_kwargs=True)
    try:
        scores = m.read(z[:2], idx)
    finally:
        hook.remove()
    image_positions = [i for i, t in enumerate(m.ids.tolist()) if t == m.token]
    retained = {image_positions[i] for i in idx}
    expected = [
        i for i, t in enumerate(m.ids.tolist()) if t != m.token or i in retained
    ]
    assert recorded["position_ids"].tolist() == [expected, expected]
    assert torch.equal(recorded["input_ids"][0], m.ids[expected])
    assert recorded["input_ids"].shape == (2, len(m.ids) - 48)
    assert torch.equal(recorded["image_hidden_states"], z[:2, idx])

    assert torch.allclose(scores, m.read(m.original(x[:2]), idx), atol=0.002, rtol=0)
    assert (m.read(z[2:4], idx)[0] - m.read(z[2:4], idx)[1]).abs().max() <= 0.002
