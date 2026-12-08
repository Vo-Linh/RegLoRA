"""Label-free anchor regulariser L_U on unlabeled pixels (the bank_U term of DAPCN).

Every pixel feature F (256-d pre-classifier feature of the UPerNet decoder, 1/4 resolution) of a raw unlabeled crop is
softly assigned to K anchors by a 3-step differentiable EM (cosine similarity / tau), starting from an EMA anchor bank
(farthest-point sampling at the first call). The loss pulls each feature towards its anchors and pushes anchors apart:

    L_U = L_intra + w_inter * L_inter
    L_intra = mean_i (1 - sum_k a_ik cos(f_i, p_k))
    L_inter = mean_{k != l} max(0, cos(p_k, p_l) - margin)

Gradients reach the neck + decoder; with `encoder_grad=True` they also reach the LoRA weights.
BatchNorm layers of the neck / decoder normalise with batch statistics but their running statistics are not updated.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AnchorBank:
    def __init__(self, num_anchors=32, ema=0.999, max_spread=0.9):
        self.k, self.ema, self.max_spread = num_anchors, ema, max_spread
        self.p, self.writes, self.skipped = None, 0, 0

    @staticmethod
    def spread(p):
        pn = F.normalize(p, dim=1)
        s = pn @ pn.t()
        k = len(p)
        return (s.sum() - s.diagonal().sum()) / (k * (k - 1))

    @torch.no_grad()
    def write(self, p):
        if self.spread(p) > self.max_spread:  # refuse collapsed anchor sets
            self.skipped += 1
            return
        if self.p is None:
            self.p = p.clone()
        else:
            d = min(self.ema, 1.0 - 1.0 / (self.writes + 1.0))
            self.p.mul_(d).add_(p, alpha=1 - d)
        self.writes += 1

    def state_dict(self):
        return dict(p=self.p, writes=self.writes, skipped=self.skipped)

    def load_state_dict(self, s):
        self.p, self.writes, self.skipped = s['p'], s['writes'], s['skipped']


class AnchorLoss:
    def __init__(self, model, num_anchors=32, tau=0.1, em_steps=3, margin=0.3, w_inter=0.5, bank_ema=0.999,
                 max_spread=0.9, encoder_grad=False, generator=None):
        self.model, self.tau, self.em_steps, self.margin, self.w_inter = model, tau, em_steps, margin, w_inter
        self.encoder_grad, self.gen = encoder_grad, generator
        self.bank = AnchorBank(num_anchors, bank_ema, max_spread)
        self.bns = [m for m in list(model.neck.modules()) + list(model.head.modules()) if isinstance(m, nn.modules.batchnorm._BatchNorm)]

    @torch.no_grad()
    def fps(self, f, pool=4096):
        f = f[torch.randperm(len(f), device=f.device, generator=self.gen)[:pool]]
        n = F.normalize(f, dim=1)
        picked, best = [0], 1.0 - n @ n[0]
        for _ in range(self.bank.k - 1):
            j = int(best.argmax())
            picked.append(j)
            best = torch.minimum(best, 1.0 - n @ n[j])
        return f[picked]

    def features(self, xu):
        feats = self.model.encode(xu, grad=self.encoder_grad)
        mom = [m.momentum for m in self.bns]
        for m in self.bns:
            m.momentum = 0.0
        try:
            self.model.decode(feats)
        finally:
            for m, v in zip(self.bns, mom):
                m.momentum = v
        z = self.model._prelogit
        return z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])

    def __call__(self, xu):
        """returns (loss, stats dict)"""
        feats = self.features(xu)
        fn = F.normalize(feats, dim=1)
        proto = F.normalize(self.bank.p if self.bank.p is not None else self.fps(feats.detach()), dim=1)
        for _ in range(self.em_steps):
            a = torch.softmax(torch.clamp(fn @ proto.t() / self.tau, -50.0, 50.0), dim=1)
            pn = a.t() @ feats / a.sum(0).clamp(min=1e-4)[:, None]
            proto = F.normalize(pn / pn.norm(dim=1, keepdim=True).clamp(0.1, 10.0), dim=1)
        self.bank.write(proto.detach())
        intra = (1.0 - ((fn @ proto.t()) * a).sum(1)).mean()
        k = len(proto)
        s = proto @ proto.t()
        off = 1.0 - torch.eye(k, device=s.device)
        inter = (F.relu(s - self.margin) * off).sum() / (k * (k - 1))
        return intra + self.w_inter * inter, dict(intra=intra.item(), inter=inter.item(), cos=((s * off).sum() / (k * (k - 1))).item())
