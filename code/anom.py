"""anom.py - anomaly detection on Crop36, first-pass convergence check (S).

    python p1/anom.py --model patchcore     # patchcore | padim | fastflow | efficientad | draem | deepsvdd | dagmm
Setup: normal = the Fashion-MNIST classes of FashionLetters36 (train crops of those classes only), anomalies = the
letter classes. Test = all Crop36 test crops (normal 0 / anomaly 1). Image-level AUROC (chance 0.5).
Pass: AUROC >= 0.6, and for the trained models the training loss decreased (S rule).
Compact Workshop implementations of each method's core (Workshop deviations listed in --help of each model and in
result.json notes). Feature-based models use torchvision ResNet-18 ImageNet weights (download on first use).
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, auroc, device, load_crops, loss_decreased, seed_all  # noqa: E402

NOTES = {
    "patchcore": "PatchCore (Roth et al. 2022): layer2+layer3 patch features (3x3 avg), memory bank = random 10 % "
                 "subsample (paper: greedy coreset), score = max patch NN distance",
    "padim": "PaDiM (Defard et al. 2021): layer1-3 embedding, random 100 dims, Gaussian per position, Mahalanobis",
    "fastflow": "FastFlow (Yu et al. 2021) simplified: 4 affine coupling blocks (3x3 conv) on frozen layer2 features",
    "efficientad": "EfficientAD (Batzner et al. 2024) student-teacher part only: PDN student regresses frozen "
                   "ResNet-18 layer2 features (paper: distilled teacher + autoencoder branch)",
    "draem": "DRAEM (Zavrtanik et al. 2021) simplified: rectangle masks with pasted patches instead of Perlin noise, "
             "L2 reconstruction (no SSIM) + BCE segmentation",
    "deepsvdd": "Deep SVDD (Ruff et al. 2018): one-class, bias-free CNN, centre from initial mean",
    "dagmm": "DAGMM (Zong et al. 2018): AE (latent 4) + relative Euclidean / cosine errors -> estimation net, "
             "GMM K=4, energy + covariance penalty",
}


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3 = r.layer1, r.layer2, r.layer3
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x):                       # x in [-1, 1], [N, 1, 64, 64] -> 128 px RGB
        x = F.interpolate((x + 1) / 2, size=128, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        h1 = self.l1(self.stem((x - self.m) / self.s))     # 64 ch, 32 x 32
        h2 = self.l2(h1)                                     # 128 ch, 16 x 16
        h3 = self.l3(h2)                                     # 256 ch, 8 x 8
        return h1, h2, h3


def batched(fn, x, bs=512):
    return torch.cat([fn(x[i:i + bs]) for i in range(0, len(x), bs)])


# ------------------------------------------------------------------ feature-memory methods (no training loss)
def patchcore(bb, xn, xt):
    def emb(x):
        _, h2, h3 = bb(x)
        h = torch.cat([F.avg_pool2d(h2, 3, 1, 1), F.interpolate(F.avg_pool2d(h3, 3, 1, 1), size=16)], 1)
        return h.permute(0, 2, 3, 1).reshape(len(x), -1, h.shape[1])          # [N, 256, 384]
    bank = batched(lambda x: emb(x), xn).reshape(-1, 384)
    bank = bank[torch.randperm(len(bank), device=bank.device)[: max(1, len(bank) // 10)]]

    def score(x):
        e = emb(x)
        d = torch.cdist(e.reshape(-1, 384), bank).min(1).values.view(len(x), -1)
        return d.max(1).values
    return batched(score, xt, 64)


def padim(bb, xn, xt, d=100):
    g = torch.Generator(device="cpu").manual_seed(777)
    idx = torch.randperm(64 + 128 + 256, generator=g)[:d].to(xn.device)

    def emb(x):
        h1, h2, h3 = bb(x)
        h = torch.cat([F.avg_pool2d(h1, 2), h2, F.interpolate(h3, size=16)], 1)[:, idx]
        return h.flatten(2).permute(0, 2, 1)                                   # [N, 256, d]
    e = batched(emb, xn)
    mu = e.mean(0)
    xc = e - mu
    cov = torch.einsum("npi,npj->pij", xc, xc) / (len(e) - 1) + 0.01 * torch.eye(d, device=e.device)
    inv = torch.linalg.inv(cov)

    def score(x):
        z = emb(x) - mu
        return torch.einsum("npi,pij,npj->np", z, inv, z).clamp_min(0).sqrt().max(1).values
    return batched(score, xt)


# ------------------------------------------------------------------ trained methods
class Coupling(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c // 2, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        a, b = x.chunk(2, 1)
        s, t = self.net(a).chunk(2, 1)
        s = torch.tanh(s)
        return torch.cat([a, b * s.exp() + t], 1), s.flatten(1).sum(1)


class Flow(nn.Module):
    def __init__(self, c=128, k=4):
        super().__init__()
        self.blocks = nn.ModuleList([Coupling(c) for _ in range(k)])
        self.register_buffer("perm", torch.stack([torch.randperm(c) for _ in range(k)]))

    def forward(self, x):
        ld = torch.zeros(len(x), device=x.device)
        for b, p in zip(self.blocks, self.perm):
            x, l = b(x[:, p])
            ld = ld + l
        return x, ld


def pdn(cout=128):
    """EfficientAD patch description network (small), 64 px input -> cout x 16 x 16."""
    return nn.Sequential(nn.Conv2d(1, 64, 4, 2, 1), nn.ReLU(), nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
                         nn.Conv2d(128, 128, 3, 1, 1), nn.ReLU(), nn.Conv2d(128, cout, 3, 1, 1))


def ae(latent_ch=64):
    enc = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
                        nn.Conv2d(64, latent_ch, 4, 2, 1), nn.ReLU())
    dec = nn.Sequential(nn.ConvTranspose2d(latent_ch, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1),
                        nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh())
    return enc, dec


def synth_anomaly(x):
    """DRAEM-style: paste a random rectangle from another (shuffled) image; returns image, mask."""
    n, _, h, w = x.shape
    m = torch.zeros_like(x)
    for i in range(n):
        hh, ww = torch.randint(8, 32, (2,)).tolist()
        y0, x0 = torch.randint(0, h - hh, (1,)).item(), torch.randint(0, w - ww, (1,)).item()
        m[i, :, y0:y0 + hh, x0:x0 + ww] = 1
    src = x[torch.randperm(n, device=x.device)].flip(-1)
    keep = (torch.rand(n, 1, 1, 1, device=x.device) < 0.5).float()          # half the batch stays normal
    m = m * (1 - keep)
    return x * (1 - m) + src * m, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    seed_all()
    dev = device()
    data, meta = load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    normal_ids = torch.tensor([meta["classes"].index(c) for c in meta["normal_classes"]], device=dev)
    xn = xtr[torch.isin(ytr, normal_ids)]
    lab = (~torch.isin(yte, normal_ids)).long().cpu().numpy()
    run = Run(f"anom_{a.model}", "ANOM", "S-train" if a.model not in ("patchcore", "padim") else "S-fit",
              a.max_min)
    notes = NOTES[a.model] + f"; normal train {len(xn)}, test {len(xte)} ({int(lab.sum())} anomalies)"

    if a.model in ("patchcore", "padim"):
        try:
            bb = Backbone().to(dev)
        except Exception as e:                                                 # weights download failed
            return run.finish("blocked", f"backbone weights: {type(e).__name__}", notes=notes)
        fit = xn[torch.randperm(len(xn), device=dev)[:2000]]
        s = patchcore(bb, fit, xte) if a.model == "patchcore" else padim(bb, fit, xte)
        auc = auroc(s.float().cpu().numpy(), lab)
        ok = auc >= 0.6
        return run.finish("pass" if ok else "fail", "AUROC above 0.6" if ok else "AUROC below 0.6", "AUROC", auc,
                          0.5, notes)

    bb = None
    if a.model in ("fastflow", "efficientad"):
        try:
            bb = Backbone().to(dev)
        except Exception as e:
            return run.finish("blocked", f"backbone weights: {type(e).__name__}", notes=notes)

    if a.model == "fastflow":
        net = Flow().to(dev)
        params = net.parameters()

        def loss_fn(x):
            z, ld = net(bb(x)[1])
            return (0.5 * z.pow(2).flatten(1).sum(1) - ld).mean() / z[0].numel()

        def score(x):
            z, _ = net(bb(x)[1])
            return (0.5 * z.pow(2).sum(1)).flatten(1).max(1).values
    elif a.model == "efficientad":
        net = pdn().to(dev)
        params = net.parameters()

        def loss_fn(x):
            return F.mse_loss(net(x), bb(x)[1])

        def score(x):
            return (net(x) - bb(x)[1]).pow(2).mean(1).flatten(1).max(1).values
    elif a.model == "draem":
        enc, dec = ae()
        disc = nn.Sequential(nn.Conv2d(2, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(),
                             nn.Conv2d(64, 1, 3, 1, 1))
        net = nn.ModuleList([enc, dec, disc]).to(dev)
        params = net.parameters()

        def loss_fn(x):
            xa, m = synth_anomaly(x)
            rec = dec(enc(xa))
            seg = disc(torch.cat([xa, rec], 1))
            return F.mse_loss(rec, x) + F.binary_cross_entropy_with_logits(seg, m)

        def score(x):
            rec = dec(enc(x))
            return F.avg_pool2d(torch.sigmoid(disc(torch.cat([x, rec], 1))), 8).flatten(1).max(1).values
    elif a.model == "deepsvdd":
        net = nn.Sequential(nn.Conv2d(1, 32, 5, 2, 2, bias=False), nn.LeakyReLU(0.1),
                            nn.Conv2d(32, 64, 5, 2, 2, bias=False), nn.LeakyReLU(0.1),
                            nn.Conv2d(64, 128, 5, 2, 2, bias=False), nn.LeakyReLU(0.1),
                            nn.Flatten(), nn.Linear(128 * 8 * 8, 64, bias=False)).to(dev)
        params = net.parameters()
        with torch.no_grad():
            c = batched(net, xn).mean(0)
            c[(c.abs() < 0.01)] = 0.01

        def loss_fn(x):
            return (net(x) - c).pow(2).sum(1).mean()

        def score(x):
            return (net(x) - c).pow(2).sum(1)
    else:                                                                       # dagmm
        enc = nn.Sequential(nn.Flatten(), nn.Linear(4096, 256), nn.Tanh(), nn.Linear(256, 64), nn.Tanh(),
                            nn.Linear(64, 4))
        dec = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 256), nn.Tanh(), nn.Linear(256, 4096))
        est = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Dropout(0.5), nn.Linear(16, 4), nn.Softmax(1))
        net = nn.ModuleList([enc, dec, est]).to(dev)
        params = net.parameters()
        state = {}

        def zfeat(x):
            f = x.flatten(1)
            zc = enc(x)
            r = dec(zc)
            rel = (f - r).norm(dim=1) / f.norm(dim=1).clamp_min(1e-6)
            cos = F.cosine_similarity(f, r, dim=1)
            return torch.cat([zc, rel[:, None], cos[:, None]], 1), F.mse_loss(r, f)

        def energy(z, phi, mu, cov):
            k = cov.shape[0]
            cov = cov + 1e-3 * torch.eye(z.shape[1], device=z.device)
            d = z[:, None] - mu[None]
            inv = torch.linalg.inv(cov)
            e = -0.5 * torch.einsum("nki,kij,nkj->nk", d, inv, d)
            logdet = torch.logdet(2 * torch.pi * cov)
            return -torch.logsumexp(torch.log(phi + 1e-12)[None] + e - 0.5 * logdet[None], 1), \
                (1 / torch.diagonal(cov, dim1=1, dim2=2)).sum() / k

        def gmm(z, g):
            phi = g.mean(0)
            mu = (g.T @ z) / g.sum(0)[:, None]
            d = z[:, None] - mu[None]
            cov = torch.einsum("nk,nki,nkj->kij", g, d, d) / g.sum(0)[:, None, None]
            return phi, mu, cov

        def loss_fn(x):
            z, rec = zfeat(x)
            g = est(z)
            phi, mu, cov = gmm(z, g)
            state.update(phi=phi.detach(), mu=mu.detach(), cov=cov.detach())
            e, pen = energy(z, phi, mu, cov)
            return rec + 0.1 * e.mean() + 0.005 * pen

        def score(x):
            z, _ = zfeat(x)
            return energy(z, state["phi"], state["mu"], state["cov"])[0]

    opt = torch.optim.Adam(params, 1e-4 if a.model == "dagmm" else 1e-3,
                           weight_decay=1e-6 if a.model == "deepsvdd" else 0)
    net.train()
    for step in range(1, a.steps + 1):
        j = torch.randint(0, len(xn), (a.bs,), device=dev)
        loss = loss_fn(xn[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            run.log(step, stopped="time cap")
            break
    net.eval()
    if a.model == "dagmm":                                                      # GMM parameters from normal data
        with torch.no_grad():
            z = torch.cat([zfeat(xn[i:i + 2048])[0] for i in range(0, len(xn), 2048)])
            phi, mu, cov = gmm(z, est(z))
            state.update(phi=phi, mu=mu, cov=cov)
    with torch.no_grad():
        s = batched(score, xte)
    auc = auroc(s.float().cpu().numpy(), lab)
    conv = loss_decreased(run)
    ok = auc >= 0.6 and conv
    reason = "converged, AUROC above 0.6" if ok else ("loss did not decrease" if not conv else "AUROC below 0.6")
    run.finish("pass" if ok else "fail", reason, "AUROC", auc, 0.5, notes + f"; steps {step}")


if __name__ == "__main__":
    main()
