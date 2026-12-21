import sys
sys.path.insert(0, "/home/user/adv-code/13")
import torch.nn as nn
from lora import LoRALinear
def add_lora(model, names=("q_proj", "v_proj"), r=8, alpha=16.0):
    for p in model.parameters():
        p.requires_grad_(False)          # freeze everything first
    targets = [(parent, name, child)
               for parent in model.modules()
               for name, child in parent.named_children()
               if isinstance(child, nn.Linear) and name.endswith(names)]
    for parent, name, child in targets:  # replace after collecting
        setattr(parent, name, LoRALinear(child, r, alpha))
    return model
class Blk(nn.Module):
    def __init__(s):
        super().__init__(); s.q_proj=nn.Linear(16,16); s.k_proj=nn.Linear(16,16); s.v_proj=nn.Linear(16,8)
m=nn.Sequential(Blk(),Blk())
add_lora(m,r=2)
print(m); print(sum(p.numel() for p in m.parameters() if p.requires_grad), 2*(2*(16+16)+2*(16+8)))
