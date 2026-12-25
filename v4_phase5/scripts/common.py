import torch
from pickplace.bc import BCPolicy
from pickplace.faults import FilteredExpert
from pickplace.scene import SizeAwareExpert

ALPHA = 0.2  # frozen in Phase 3


def policy(arm, k=0, edge=0.05):
    torch.set_num_threads(1)
    if arm == "expert_filtered":
        return FilteredExpert(ALPHA)
    if arm == "expert_size_aware":
        return SizeAwareExpert(ALPHA, edge)
    return BCPolicy.load(f"checkpoints/{arm}_seed{k}.pt")
