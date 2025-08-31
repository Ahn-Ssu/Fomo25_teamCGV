def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print

import torch
import torch.nn as nn
def set_bn_eval(m):
    if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        m.eval()  # running_mean/var 사용, 업데이트 방지
        # m.requires_grad_(False)  # 그래디언트 계산 비활성화
        # m.track_running_stats = False  # running mean/variance 업데이트 비활성화

import torch.nn.functional as F
def supervised_contrastive_loss(proj1, proj2, labels1, labels2, temperature=0.1, eps=1e-8):
    """
    Supervised Contrastive Loss with stability fixes.
    """
    # Normalize
    proj1 = F.normalize(proj1, dim=-1)
    proj2 = F.normalize(proj2, dim=-1)
    
    # Concat
    projections = torch.cat([proj1, proj2], dim=0)   # [2B, D]
    labels = torch.cat([labels1, labels2], dim=0)    # [2B]
    N = projections.size(0)

    # Similarity matrix
    sim_matrix = torch.matmul(projections, projections.T) / temperature  # [2B, 2B]

    # Mask: same label & not self
    labels_eq = labels.unsqueeze(0).expand(N, N).eq(labels.unsqueeze(1).expand(N, N))
    mask = labels_eq & ~torch.eye(N, dtype=torch.bool, device=labels.device)

    # Numerator: sum over positives
    exp_sim = torch.exp(sim_matrix)
    pos_sum = (exp_sim * mask.float()).sum(dim=1)

    # Denominator: sum over all except self
    all_sum = exp_sim.sum(dim=1) - torch.exp(torch.diag(sim_matrix))

    # Avoid division by 0
    loss = -torch.log((pos_sum + eps) / (all_sum + eps))
    
    # 평균 내기 (positive가 없는 anchor는 제외)
    valid_loss = loss[pos_sum > 0]
    if valid_loss.numel() == 0:
        return torch.tensor(0.0, device=proj1.device, requires_grad=True)
    else:
        return valid_loss.mean()