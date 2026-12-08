"""Supervised and self-training loops.

Self-training (one optimisation step = `accum` chunks of `batch_size` labeled + `batch_size` unlabeled crops):
  1. supervised CE on labeled crops;
  2. EMA teacher predicts the raw unlabeled crop; pixels with max softmax >= threshold become pseudo-labels;
  3. ClassMix (half of the classes of the labeled crop pasted onto the unlabeled crop) + colour jitter + Gaussian blur;
     CE on the mixed crop, labeled pixels weight 1, unlabeled pixels weight (confident) x ramp-up;
  4. optional label-free anchor regulariser L_U on the raw unlabeled crop (weight `anchor_loss.weight`);
  5. AdamW step, cosine schedule, EMA update of the teacher.
The scored model is the student at the last iteration (no validation-based checkpoint selection)."""
import json
import os
import time
from collections import defaultdict

import kornia
import numpy as np
import torch
import torch.nn.functional as F

from .anchor_loss import AnchorLoss
from .data import IGNORE, NUM_CLASSES, OEM, CropSampler, load_pool, read_list, split_files
from .evaluation import format_iou, iou, predict_confusions
from .model import RegLoRASegmentor, setup_precision

K = NUM_CLASSES


def build_model(cfg, device, pretrained=True):
    m = cfg['model']
    return RegLoRASegmentor(num_classes=K, encoder=m['encoder'], rank=m['rank'], alpha=m['alpha'], layers=m['layers'],
                            pretrained=m['pretrained'] if pretrained else None, precision=cfg['precision'],
                            arch=m.get('arch', 'vit_large_patch16_dinov3')).to(device)


class Trainer:
    def __init__(self, cfg, work_dir, device='cuda:0'):
        self.cfg, self.dir, self.dev = cfg, work_dir, device
        os.makedirs(work_dir, exist_ok=True)
        with open(os.path.join(work_dir, 'config.json'), 'w') as f:
            json.dump(cfg, f, indent=1)
        d, o, st, al = cfg['data'], cfg['optim'], cfg['selftrain'], cfg['anchor_loss']
        self.ssl = bool(st['enabled'])
        self.lam = float(al['weight']) if self.ssl else 0.0
        seed = int(cfg['seed'])
        setup_precision(cfg['precision'])
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.oem = OEM(d['root'])
        f_lab, f_unl, f_val = split_files(d['split_dir'], d['split'])
        self.lab_names, self.val_names = read_list(f_lab), read_list(f_val)
        self.lab = CropSampler(load_pool(self.oem, self.lab_names), np.random.default_rng(seed), d['crop'], device)
        print('labeled imgs %d | iters %d batch %d x accum %d | seed %d' % (len(self.lab_names), o['iters'], o['batch_size'], o['accum'], seed), flush=True)
        self.net = build_model(cfg, device)
        self.opt = torch.optim.AdamW(self.net.param_groups(o['head_lr'], o['lora_lr'], o['full_lr']), weight_decay=0)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=o['iters'])
        if self.ssl:
            unl = read_list(f_unl)
            assert not set(unl) & set(self.lab_names), 'labeled and unlabeled pools overlap'
            self.rngu = np.random.default_rng(seed + 1000)  # unlabeled crops, ClassMix and strong-augmentation draws
            self.unl = CropSampler(load_pool(self.oem, unl), self.rngu, d['crop'], device)
            print('unlabeled imgs %d | threshold %.3f ema %.3f warm-up %d | L_U weight %g' % (
                len(unl), st['threshold'], st['ema'], st['warmup'], self.lam), flush=True)
            self.tea = self._make_teacher()
            self.jitter = kornia.augmentation.ColorJitter(0.2, 0.2, 0.2, 0.2, p=1.0)
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + 2000)  # own stream: the anchor initialisation does not touch the other draws
            self.anchor = AnchorLoss(self.net, al['num_anchors'], al['tau'], al['em_steps'], al['margin'], al['w_inter'],
                                     al['bank_ema'], al['max_spread'], al['encoder_grad'], gen) if self.lam > 0 else None
        n_tr = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        print('encoder %s | trainable %.2fM | precision %s' % (cfg['model']['encoder'], n_tr / 1e6, cfg['precision']), flush=True)

    # ------------------------------------------------------------------ teacher
    def _make_teacher(self):
        tea = build_model(self.cfg, self.dev)
        tea.load_state_dict(self.net.state_dict())
        if self.net.encoder == 'lora':  # share the frozen DINOv3 weights with the student
            for bs, bt in zip(self.net.bb.blocks, tea.bb.blocks):
                for ps, pt in ((bs.attn, bt.attn), (bs.mlp, bt.mlp)):
                    for nm in (('qkv', 'proj') if ps is bs.attn else ('fc1', 'fc2')):
                        getattr(pt, nm).lin = getattr(ps, nm).lin
        for p in tea.parameters():
            p.requires_grad = False
        tea.eval()
        SP = {n: p for n, p in self.net.named_parameters() if p.requires_grad}
        TP = dict(tea.named_parameters())
        persistent = set(self.net.state_dict())
        SB = {n: b for n, b in self.net.named_buffers() if not n.startswith('bb.') and n in persistent}
        self._ema_pairs = ([(TP[n], p) for n, p in SP.items()], [(dict(tea.named_buffers())[n], b) for n, b in SB.items()])
        return tea

    @torch.no_grad()
    def ema_update(self, it):
        a = min(1 - 1 / (it + 1), self.cfg['selftrain']['ema'])
        params, bufs = self._ema_pairs
        for t, s in params:
            t.mul_(a).add_(s.detach(), alpha=1 - a)
        for t, s in bufs:
            if s.dtype.is_floating_point:
                t.mul_(a).add_(s, alpha=1 - a)
            else:
                t.copy_(s)

    # ------------------------------------------------------------------ one step
    def step_supervised(self, bs, acc, stats):
        for _ in range(acc):
            x, y = self.lab(bs)
            loss = F.cross_entropy(self.net(x), y, ignore_index=IGNORE) / acc
            loss.backward()
            stats['sup'] += loss.item()

    def step_selftrain(self, it, bs, acc, stats):
        st = self.cfg['selftrain']
        wscale = min(1.0, (it - 1) / st['warmup'])
        for _ in range(acc):
            x, y = self.lab(bs)
            xu, yu = self.unl(bs)
            with torch.no_grad():
                conf, pl = torch.softmax(self.tea(xu), 1).max(1)
            keep = conf >= st['threshold']
            ll = F.cross_entropy(self.net(x), y, ignore_index=IGNORE) / acc
            ll.backward()
            cls = torch.unique(y)  # ClassMix: per sample, paste the pixels of half of the batch's classes
            n = len(cls)
            M = torch.stack([(y[i][None] == cls[torch.from_numpy(self.rngu.choice(n, (n + n % 2) // 2, replace=False)).to(self.dev)]
                              [:, None, None]).any(0) for i in range(len(y))])
            xm = torch.where(M[:, None], x, xu)
            ym = torch.where(M, y, pl)
            wm = torch.where(M, torch.ones_like(conf), keep.float() * wscale)
            cj, bl, sg = self.rngu.random(), self.rngu.random(), self.rngu.uniform(0.15, 1.15)
            if cj > 0.2:
                xm = self.jitter(xm)
            if bl > 0.5:
                xm = kornia.filters.gaussian_blur2d(xm, (51, 51), (sg, sg))
            lm = (F.cross_entropy(self.net(xm), ym, ignore_index=IGNORE, reduction='none') * wm).mean() / acc
            lm.backward()
            if self.anchor is not None:
                lu, s = self.anchor(xu)
                (self.lam * lu / acc).backward()
                for k_, v_ in s.items():
                    stats['L_U_' + k_] += v_ / acc
            v = yu < K  # GT of the unlabeled crop: logging of pseudo-label accuracy only
            bad = (pl != yu) & v
            stats['sup'] += ll.item()
            stats['mix'] += lm.item()
            stats['pl_kept'] += keep.float().mean().item() / acc
            stats['_err_kept'] += (keep & bad).sum().item()
            stats['_n_kept'] += (keep & v).sum().item()

    # ------------------------------------------------------------------ checkpoints / eval
    def _ckpt_path(self):
        return os.path.join(self.dir, 'resume.pth')

    def save_resume(self, it):
        c = dict(it=it, model=self.net.trainable_state_dict(), opt=self.opt.state_dict(), sched=self.sched.state_dict(),
                 rng=self.lab.rng.bit_generator.state, trng=torch.get_rng_state(), crng=torch.cuda.get_rng_state(self.dev))
        if self.ssl:
            c.update(teacher=self.tea.trainable_state_dict(), rngu=self.rngu.bit_generator.state)
            if self.anchor is not None:
                c.update(anchor_bank=self.anchor.bank.state_dict(), gen=self.anchor.gen.get_state())
        torch.save(c, self._ckpt_path() + '.tmp')
        os.replace(self._ckpt_path() + '.tmp', self._ckpt_path())

    def load_resume(self):
        if not os.path.exists(self._ckpt_path()):
            return 1
        c = torch.load(self._ckpt_path(), map_location=self.dev)
        self.net.load_state_dict(c['model'], strict=False)
        self.opt.load_state_dict(c['opt'])
        self.sched.load_state_dict(c['sched'])
        self.lab.rng.bit_generator.state = c['rng']
        torch.set_rng_state(c['trng'].cpu())
        torch.cuda.set_rng_state(c['crng'].cpu(), self.dev)
        if self.ssl:
            self.tea.load_state_dict(c['teacher'], strict=False)
            self.rngu.bit_generator.state = c['rngu']
            if self.anchor is not None:
                self.anchor.bank.load_state_dict(c['anchor_bank'])
                self.anchor.gen.set_state(c['gen'].cpu())
        print('resumed from step %d' % c['it'], flush=True)
        return c['it'] + 1

    def evaluate(self, tag, model):
        cm, cities = predict_confusions(model, self.oem, self.val_names, 'val', self.cfg['data']['test_size'], self.dev)
        np.savez(os.path.join(self.dir, 'pred_%s.npz' % tag), cm=cm, city=cities)
        per_class = iou(cm.sum(0))
        print('VAL %s mIoU %.2f | %s' % (tag, 100 * per_class.mean(), format_iou(per_class)), flush=True)
        if model is self.net:
            self.net.train()

    # ------------------------------------------------------------------ main loop
    def fit(self):
        o = self.cfg['optim']
        iters, bs, acc = o['iters'], o['batch_size'], o['accum']
        eval_every, ck_every = self.cfg.get('eval_every', 0), self.cfg.get('ckpt_every', 250)
        start = self.load_resume()
        self.net.train()
        t0 = time.time()
        stats = defaultdict(float)
        for it in range(start, iters + 1):
            self.opt.zero_grad()
            if self.ssl:
                self.step_selftrain(it, bs, acc, stats)
            else:
                self.step_supervised(bs, acc, stats)
            self.opt.step()
            self.sched.step()
            if self.ssl:
                self.ema_update(it)
            if it % 20 == 0 or it == start:
                k = 20 if it % 20 == 0 and it - start >= 19 else (it - start + 1)
                msg = ' '.join('%s %.4f' % (n, v / k) for n, v in stats.items() if not n.startswith('_') and n != 'pl_kept')
                if self.ssl:
                    msg += ' | PL kept %.3f err_kept %.4f' % (stats['pl_kept'] / k, stats['_err_kept'] / max(stats['_n_kept'], 1))
                print('it %d/%d %s | lr %.2e | %.2f s/it | mem %.1f GB' % (
                    it, iters, msg, self.sched.get_last_lr()[0], (time.time() - t0) / (it - start + 1),
                    torch.cuda.max_memory_allocated(self.dev) / 2 ** 30), flush=True)
                stats.clear()
            if eval_every and it % eval_every == 0 and it != iters:
                self.evaluate('it%d' % it, self.net)
                if self.ssl:
                    self.evaluate('it%d_teacher' % it, self.tea)
            if ck_every and it % ck_every == 0 and it != iters:
                self.save_resume(it)
        final = dict(model=self.net.trainable_state_dict(), config=self.cfg)
        if self.ssl:
            final['teacher'] = self.tea.trainable_state_dict()
            if self.anchor is not None:
                final['anchor_bank'] = self.anchor.bank.state_dict()
        torch.save(final, os.path.join(self.dir, 'last.pth'))
        self.evaluate('last', self.net)
        if self.ssl:
            self.evaluate('last_teacher', self.tea)
        print('DONE', flush=True)

