import torch
import torch.nn.functional as F

from arxives.clip.finetune import FineTune, PairLoader, contrastive_loss, relations
from arxives.tools.merge_lora import merge


def test_pairs_and_loss(toy):
    kept_out = toy.collection.events([0, 1, 2])
    loader = PairLoader(toy.collection, toy.reader, FineTune(batch=8), kept_out)
    pairs = next(iter(loader))
    photos = toy.collection.photos
    events = [photos[q].event for q in pairs.photos]
    assert len(set(events)) == 8 and not set(events) & kept_out
    assert all(photos[q].split == "train" for q in pairs.photos)
    same, shows, has_name = relations(toy.collection, pairs, "cpu")
    assert same.diagonal().all() and shows.diagonal()[has_name].all()
    torch.manual_seed(0)
    v, t, n = (F.normalize(torch.randn(8, 16), dim=-1) for _ in range(3))
    scale = torch.tensor(20.0)
    chance = contrastive_loss(v, t, n, scale, same, shows, has_name)
    fitting = contrastive_loss(v, v, v, scale, same, shows, has_name)
    assert 0 <= fitting < chance


def test_merging_averages_the_changes():
    torch.manual_seed(0)
    a = {"m.lora_A.weight": torch.randn(2, 9), "m.lora_B.weight": torch.randn(7, 2)}
    change = a["m.lora_B.weight"] @ a["m.lora_A.weight"]
    twist = torch.tensor([[2.0, 1.0], [0.0, 0.5]])  # other files, the same change
    b = {"m.lora_A.weight": twist.inverse() @ a["m.lora_A.weight"],
         "m.lora_B.weight": a["m.lora_B.weight"] @ twist}
    merged, lost = merge([a, b])
    assert torch.allclose(merged["m.lora_B.weight"] @ merged["m.lora_A.weight"], change, atol=1e-5)
    assert max(lost) < 1e-9
