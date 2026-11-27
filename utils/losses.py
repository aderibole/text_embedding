import torch.nn.functional as F

def cosine_similarity_loss(a, b, label):
    sim = F.cosine_similarity(a, b)
    return F.mse_loss(sim, label)
