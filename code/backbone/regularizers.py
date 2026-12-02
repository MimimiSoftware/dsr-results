from abc import ABC, abstractmethod
from typing import Tuple, Optional

import torch
from torch import nn


class Regularizer(nn.Module, ABC):
    @abstractmethod
    def forward(self, factors: Tuple[torch.Tensor]):
        pass

class N3(Regularizer):
    def __init__(self, weight: float):
        super(N3, self).__init__()
        self.weight = weight

    def forward(self, factors):
        norm = 0
        for f in factors:
            norm += self.weight * torch.sum(torch.abs(f) ** 3)
        return norm / factors[0].shape[0]


class Lambda3(Regularizer):
    def __init__(self, weight: float):
        super(Lambda3, self).__init__()
        self.weight = weight

    def forward(self, factor):
        ddiff = factor[1:] - factor[:-1]
        rank = int(ddiff.shape[1] / 2)
        diff = torch.linalg.vector_norm(torch.stack((ddiff[:, :rank], ddiff[:, rank:]), dim=-1), dim=-1)**3
        return self.weight * torch.sum(diff) / (factor.shape[0] - 1)

class Linear3(Regularizer):
    def __init__(self, weight: float):
        super(Linear3, self).__init__()
        self.weight = weight

    def forward(self, factor, W):
        rank = int(factor.shape[1] / 2)
        ddiff = factor[1:] - factor[:-1] - W.weight[:rank*2].t()
        diff = torch.linalg.vector_norm(torch.stack((ddiff[:, :rank], ddiff[:, rank:]), dim=-1), dim=-1)**3
        return self.weight * torch.sum(diff) / (factor.shape[0] - 1)


class Spiral3(Regularizer):
    def __init__(self, weight: float):
        super(Spiral3, self).__init__()
        self.weight = weight

    def forward(self, factor, time_phase):
        ddiff = factor[1:] - factor[:-1] 
        ddiff_pahse = time_phase[1:] - time_phase[:-1]
        rank = int(ddiff.shape[1] / 2)
        rank1 = int(ddiff_pahse.shape[1] / 2)
        diff = torch.sqrt(ddiff[:, :rank]**2 + ddiff[:, rank:]**2 + ddiff_pahse[:, :rank1]**2 + ddiff_pahse[:, rank1:]**2)**3
        return self.weight * torch.sum(diff) / (factor.shape[0] - 1)

class OmegaTNT(Regularizer):
    """TNTComplEx embedding regulariser (paper Eq. 8).

        Omega^3 = 1/3 ( 2||u_i||^3 + 2||u_k||^3 + ||v^t_j * t_l||^3 + ||v_j||^3 )

    The four factors arrive as moduli of the complex vectors; the 1/3 and the
    per-term coefficients (2,2,1,1) are applied here.  Averaged over the batch
    exactly like N3 so the weight scale carries over from the other backbones.
    """

    def __init__(self, weight: float, coeffs=(2.0, 2.0, 1.0, 1.0)):
        super(OmegaTNT, self).__init__()
        self.weight = weight
        self.coeffs = coeffs

    def forward(self, factors):
        norm = 0
        for c, f in zip(self.coeffs, factors):
            norm = norm + c * torch.sum(torch.abs(f) ** 3)
        return self.weight * norm / (3.0 * factors[0].shape[0])
