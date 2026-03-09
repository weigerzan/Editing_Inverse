import torch
from tqdm import tqdm
import torchvision.utils as tvu
import os
import numpy as np
import torch.optim as optim
import lpips
import torch.nn.functional as F


'''
Reproduction of "Solving Inverse Problems with Latent Diffusion Models via Hard Data Consistency".
https://arxiv.org/pdf/2307.08123
'''
@torch.autocast("cuda", dtype=torch.float16)
def resample(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, prompt=None, classes=None):
    N_timesteps = len(seq)
    bs = x.size(0)
    seq_next = [-1] + list(seq[:-1])
    seq_next_next = [-1, -1] + list(seq[:-2])
    alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
    xt = torch.randn_like(x)
    gamma = 40
    eta = 1.0
    inter_timesteps = 5
    cnt = -1
    for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
        t = (torch.ones(bs) * i).to(x.device)
        at = alphas_cumprod[i]
        at_next = alphas_cumprod[j]
        sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
        et = model.apply_model(xt, t, prompt=prompt)
        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
        x0_t_abaaba = (xt - et * (1 - at)) / at.sqrt()
        xt_next_prime = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t)
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            et = model.apply_model(xt_with_grad, t, prompt=prompt)
            x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
            pixels = model.decode_first_stage(x0_t)
            y0_pred = H_funcs.forward(pixels)
            loss = (y_0 - y0_pred).norm()
            grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
        print(grad.norm().item())
        xt_next = xt_next_prime - grad * lr * at
        if i < 667 and i > 0:
            index = len(seq) - cnt - 1
            if index % 10 == 0:
                # Copied from original code
                xt_temp = xt_next
                for k in range(index, max(index-inter_timesteps, 1)):
                    t = (torch.ones(n) * seq[k]).to(x.device)
                    at_temp = alphas_cumprod[seq[k-1]]
                    at_next_temp = alphas_cumprod[seq[k-2]]
                    sigma_temp = eta * ((1-at_next_temp)/(1-at_temp)).sqrt() * (1-at_temp/at_next_temp).sqrt()
                    et_temp = model.apply_model(xt_temp, t, prompt=prompt)
                    x0_t_temp = (xt_temp - et_temp * (1 - at_temp).sqrt()) / at_temp.sqrt()
                    xt_temp = at_next_temp.sqrt() * x0_t_temp + (1-at_next_temp - sigma_temp**2).sqrt() * et_temp + sigma_temp * torch.randn_like(x0_t_temp)
                if i > 333:
                    pixels = model.decode_first_stage(x0_t_abaaba)
                    with torch.enable_grad():
                        pixels_with_grad = pixels.clone().requires_grad_(True)
                        optimizer = optim.AdamW([pixels_with_grad], lr=1e-3)
                        for epoch in range(2000):
                            optimizer.zero_grad()
                            loss = (y_0-H_funcs.forward(pixels_with_grad)).norm()
                            loss.backward()
                            optimizer.step()
                            if loss.item() < 1e-4:
                                break # early stop
                    print(loss.item())
                    x0_t_hat = model.encode_first_stage(pixels_with_grad)
                else:
                    with torch.enable_grad():
                        x0_t_with_grad = x0_t_abaaba.clone().requires_grad_(True)
                        optimizer = optim.AdamW([x0_t_with_grad], lr=0.001)
                        for epoch in range(500):
                            optimizer.zero_grad()
                            pixels = model.decode_first_stage(x0_t_with_grad)
                            loss = (y_0-H_funcs.forward(pixels)).norm()
                            loss.backward()
                            optimizer.step()
                            if loss.item() < 1e-4:
                                break
                        print(loss.item())
                if sigma_t_square == 0:
                    var = torch.tensor(0)
                    mean = xt_next_prime
                else:
                    var = sigma_t_square * (1-at_next) / (sigma_t_square + 1 - at_next)
                    mean = (sigma_t_square * at_next.sqrt() * x0_t_with_grad.detach() + (1-at_next) * xt_next_prime) / (sigma_t_square + 1 - at_next)
                xt_next = mean + var.sqrt() * torch.randn_like(x)
        xt = xt_next
    # Last iter
    with torch.enable_grad():
        x0_t_with_grad = xt.clone().requires_grad_(True)
        optimizer = optim.AdamW([x0_t_with_grad], lr=0.001)
        for epoch in range(500):
            optimizer.zero_grad()
            pixels = model.decode_first_stage(x0_t_with_grad)
            loss = (y_0-H_funcs.forward(pixels)).norm()
            loss.backward()
            optimizer.step()
            if loss.item() < 1e-4:
                break
    pixels = model.decode_first_stage(x0_t_with_grad.detach())
    return pixels


'''
Reproduction of "Diffusion Posterior Sampling for General Noisy Inverse Problems". Adapted to latent space
https://arxiv.org/pdf/2209.14687
'''
@torch.autocast("cuda", dtype=torch.float16)
def latent_dps(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, prompt=None, classes=None):
    bs = x.size(0)
    seq_next = [-1] + list(seq[:-1])
    seq_next_next = [-1, -1] + list(seq[:-2])
    alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
    xt = torch.randn_like(x)
    eta = 1.0
    for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
        t = (torch.ones(bs) * i).to(x.device)
        at = alphas_cumprod[i]
        at_next = alphas_cumprod[j]
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            et = model.apply_model(xt_with_grad, t, prompt=prompt)
            x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
            pixels = model.decode_first_stage(x0_t)
            loss = (y_0 - H_funcs.forward(pixels)).norm()
            grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
        print(loss.item())
        sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
        xt_next = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t) - grad * lr * at
        xt = xt_next
    pixels = model.decode_first_stage(xt)
    return pixels


'''
Reproduction of "Iterative Reconstruction Based on Latent Diffusion Model for Sparse Data Reconstruction"
https://arxiv.org/pdf/2307.12070v1
'''
@torch.autocast("cuda", dtype=torch.float16)
def ldir(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, prompt=None, classes=None):
    bs = x.size(0)
    seq_next = [-1] + list(seq[:-1])
    alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
    xt = torch.randn_like(x)
    eta = 1.0
    cnt = 0
    for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
        t = (torch.ones(bs) * i).to(x.device)
        at = alphas_cumprod[i]
        at_next = alphas_cumprod[j]
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            et = model.apply_model(xt_with_grad, t, prompt=prompt)
            x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
            sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
            xt_next_par = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t)
            pixels = model.decode_first_stage(xt_next_par)
            loss = (y_0 - H_funcs.forward(pixels)).norm()
            grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
        print(loss.item())
        xt_next = xt_next_par - grad * lr * at
        xt = xt_next
    # Last iter
    with torch.enable_grad():
        x0_t_with_grad = xt.clone().requires_grad_(True)
        optimizer = optim.AdamW([x0_t_with_grad], lr=0.001)
        for epoch in range(500):
            optimizer.zero_grad()
            pixels = model.decode_first_stage(x0_t_with_grad)
            loss = (y_0-H_funcs.forward(pixels)).norm()
            loss.backward()
            optimizer.step()
            if loss.item() < 1e-4:
                break
    xt = x0_t_with_grad.detach()
    pixels = model.decode_first_stage(xt)
    return pixels


'''
Reproduction of "Beyond First-Order Tweedie: Solving Inverse Problems using Latent Diffusion"
https://arxiv.org/pdf/2312.00852
'''
@torch.autocast("cuda", dtype=torch.float16)
def stsl(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, stepsize=0.02, prompt=None, classes=None):
    # Basic configs
    bs = x.size(0)
    seq_next = [-1] + list(seq[:-1])
    alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
    xt = torch.randn_like(x)
    eta = 1.0
    d = x.shape[1] * x.shape[2] * x.shape[3]
    N = 2
    lam = 1.0
    K= 5
    nv = 2
    # Stage 1: DDIM inversion
    x0_inverse = model.encode_first_stage(H_funcs.H_pinv(y_0).view([1, 3, 512, 512]))
    xt = x0_inverse
    for i, j in tqdm(zip(seq_next, seq)):
        t = (torch.ones(n) * i).to(x.device)
        at = alphas_cumprod[i]
        at_next = alphas_cumprod[j]
        if i < 0:
            xt = at_next.sqrt() * xt + (1-at_next).sqrt() * torch.randn_like(x)
        else:
            et = model.apply_model(xt, t, prompt=prompt)
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            xt = at_next.sqrt() * x0_t + (1-at_next).sqrt() * et
    for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
        t = (torch.ones(bs) * i).to(x.device)
        at = alphas_cumprod[i]
        at_next = alphas_cumprod[j]
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            optimizer = optim.AdamW([xt_with_grad], lr=lr)
            for _ in range(K):
                optimizer.zero_grad()
                et = model.apply_model(xt_with_grad, t, prompt=prompt)
                s_t = et / (1-at).sqrt()
                x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
                pixels = model.decode_first_stage(x0_t)
                loss2 = None
                for _ in range(N):
                    random_noise = torch.randn_like(x)
                    xt_purt = xt_with_grad+random_noise
                    et_purt = model.apply_model(xt_purt, t, prompt=prompt)
                    s_t_purt = et_purt / (1-at).sqrt()
                    if loss2 is None:
                        loss2 = torch.sum(random_noise*(s_t_purt - s_t))
                    else:
                        loss2 += torch.sum(random_noise*(s_t_purt - s_t))
                loss1 = (y_0 - H_funcs.forward(pixels)).norm()
                (lam * loss1 + stepsize/d * loss2/N).backward()
                optimizer.step()
        et = model.apply_model(xt_with_grad.detach(), t, prompt=prompt)
        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
        sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
        xt_next = at_next.sqrt() * x0_t + (1-at_next-sigma**2).sqrt() * et + sigma * noise
        xt = xt_next
    pixels = model.decode_first_stage(xt)
    return pixels


'''
Reproduction of "Solving Linear Inverse Problems Provably via Posterior Sampling with Latent Diffusion Models"
https://arxiv.org/abs/2307.00619
'''
@torch.autocast("cuda", dtype=torch.float16)
def psld(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, lam, N, prompt=None, classes=None):
    bs = x.size(0)
    seq_next = [-1] + list(seq[:-1])
    alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
    xt = torch.randn_like(x)
    eta = 1.0
    cnt = 0
    for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
        t = (torch.ones(bs) * i).to(x.device)
        at = alphas_cumprod[i]
        at_next = alphas_cumprod[j] if j >= 0 else torch.tensor(1.0).cuda()
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            et = model.apply_model(xt_with_grad, t, prompt=prompt)
            x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
            pixels = model.decode_first_stage(x0_t)
            pixels_recon = H_funcs.proj(pixels.detach().clone(), y_0)
            loss2 = (x0_t - model.encode_first_stage(pixels_recon)).norm()
            loss1 = (y_0 - H_funcs.forward(pixels)).norm()
            grad = torch.autograd.grad(outputs=loss1 + loss2*lam, inputs=xt_with_grad)[0]
        sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
        xt_next = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t) - grad * lr * at
        xt = xt_next

    pixels = model.decode_first_stage(xt)
    return pixels


'''
Reproduction of "Improving Diffusion Inverse Problem Solving with Decoupled Noise Annealing".
https://arxiv.org/pdf/2407.01521
'''
@torch.autocast("cuda", dtype=torch.float16)
def daps_latent(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, prompt=None, classes=None):
    bs = x.shape[0]
    # Few step ODE solver
    def ode(xt, t, order=5):
        skip = t // (order - 1)
        if skip > 0:
            seq = range(0, t, skip)
        else:
            seq = [0]
        seq = list(seq)[1:] + [t]
        seq_next = [-1] + list(seq[:-1])
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(bs) * i).to(xt.device)
            next_t = (torch.ones(n) * j).to(xt.device)
            at = alphas_cumprod[i]
            at_next = alphas_cumprod[j]
            et = model.apply_model(xt, t, prompt=prompt)
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            x0_t = x0_t.clip(-1, 1)
            xt_next = at_next.sqrt() * x0_t + (1-at_next).sqrt() * et
            xt = xt_next
        return xt
    # Langevin Dynamics
    def langevin(x0, y_0, eta, at, N=100, sigma_0=0.01, nonlinear=True):
        with torch.enable_grad():
            rt = max((1-at).sqrt(), 1e-4)
            x0_variable = x0.detach().clone().requires_grad_()
            for _ in range(N):
                if sigma_0 == 0 and not nonlinear:
                    loss = torch.sum((H_funcs.forward(model.decode_first_stage(x0_variable))-y_0)**2)/eta/2
                else:
                    loss = (x0_variable - x0).norm() / (2*rt**2) + (H_funcs.forward(model.decode_first_stage(x0_variable))-y_0).norm() / (2*sigma_0**2)
                grad = torch.autograd.grad(outputs=loss, inputs=x0_variable)[0]
                x0_variable = x0_variable - eta * grad + (2*eta)**0.5 * torch.randn_like(x0)
        return x0_variable.detach()
    # Basic configs
    seq_next = [-1] + list(seq[:-1])
    alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
    xt = torch.randn_like(x)
    eta = 1.0
    eta0 = lr
    delta = 1e-2
    order = 5
    T = 1000
    for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
        cnt += 1
        t = (torch.ones(bs) * i).to(x.device)
        at = alphas_cumprod[i]
        at_next = alphas_cumprod[j]
        x0_t = ode(xt, i, order=5)
        eta = eta0 * (delta + i/T * (1-delta))
        x0_t_hat = langevin(x0_t, y_0, eta, at, sigma_0=0.01, nonlinear=True)
        xt_next = at_next.sqrt() * x0_t_hat + (1-at_next).sqrt() * torch.randn_like(x0_t_hat)
        xt = xt_next
    pixels = model.decode_first_stage(xt)
    return pixels


'''
Reproduction of "DCDP:Decoupled Data Consistency via Diffusion Purification for Solving General Inverse Problems".
https://arxiv.org/pdf/2403.06054v6
'''
@torch.autocast("cuda", dtype=torch.float16)
def dcdp_latent(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, optimize_iters=100, prompt=None, classes=None):
    bs = x.size(0)
    seq_next = [-1] + list(seq[:-1])
    alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
    xt = torch.randn_like(x) * (1 - alphas_cumprod[seq[-1]]).sqrt()
    for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
        t = (torch.ones(n) * i).to(x.device)
        at = alphas_cumprod[i]
        at_next = alphas_cumprod[j]
        et = model.apply_model(xt, t, prompt=prompt)
        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
        with torch.enable_grad():
            x0_t_with_grad = x0_t.clone().requires_grad_(True)
            optimizer = optim.AdamW([x0_t_with_grad], lr=lr)
            for epoch in range(optimize_iters):
                optimizer.zero_grad()
                pixels = model.decode_first_stage(x0_t_with_grad)
                loss = (y_0 - H_funcs.forward(pixels)).norm()
                loss.backward()
                optimizer.step()
        x0_t = model.encode_first_stage(model.decode_first_stage(x0_t_with_grad.detach()))
        xt_next = at_next.sqrt() * x0_t + (1-at_next).sqrt() * torch.randn_like(x0_t)
        xt = xt_next
    pixels = model.decode_first_stage(xt)
    return pixels


'''
Reproduction of "Rethinking Diffusion Posterior Sampling: From Conditional Score Estimator To Maximizing A Posterior".
https://arxiv.org/pdf/2501.18913
'''
@torch.autocast("cuda", dtype=torch.float16)
def dmap_latent(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N=2, prompt=None, classes=None):
    bs = x.size(0)
    d = x.shape[1] * x.shape[2] * x.shape[3]
    seq_next = [-1] + list(seq[:-1])
    seq_next_next = [-1, -1] + list(seq[:-2])
    alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
    xt = torch.randn_like(x)
    eta = 1.0
    for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
        t = (torch.ones(bs) * i).to(x.device)
        at = alphas_cumprod[i]
        at_next = alphas_cumprod[j]
        et = model.apply_model(xt, t, prompt=prompt)
        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
        sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
        xt_next = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t)
        mu_t = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et
        if j >= 0:
            for _ in range(N):
                with torch.enable_grad():
                    xt_with_grad = xt_next.clone().requires_grad_(True)
                    et = model.apply_model(xt_with_grad, t_next, prompt=prompt)
                    x0_t = (xt_with_grad - et * (1 - at_next).sqrt()) / at_next.sqrt()
                    pixels = model.decode_first_stage(x0_t)
                    loss = (y_0 - H_funcs.forward(pixels)).norm()
                    grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
                xt_next = xt_next - lr * grad * at_next
                xt_next = mu_t + (xt_next - mu_t) / (xt_next - mu_t).norm() * sigma * (d ** 0.5)
        xt = xt_next
    pixels = model.decode_first_stage(xt)
    return pixels


'''
Reproduction of "SITCOM: Step-wise Triple-Consistent Diffusion Sampling for Inverse Problems".
https://arxiv.org/pdf/2410.04479
'''
@torch.autocast("cuda", dtype=torch.float16)
def sitcom_latent(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, lam=0.0, optimize_iters=30, prompt=None, classes=None):
    bs = x.size(0)
    seq_next = [-1] + list(seq[:-1])
    alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
    xt = torch.randn_like(x)
    for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
        t = (torch.ones(bs) * i).to(x.device)
        at = alphas_cumprod[i]
        at_next = alphas_cumprod[j]
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            optimizer = optim.AdamW([xt_with_grad], lr=lr)
            for epoch in range(optimize_iters):
                optimizer.zero_grad()
                et = model.apply_model(xt_with_grad, t, prompt=prompt)
                x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
                pixels = model.decode_first_stage(x0_t)
                loss = (y_0 - H_funcs.forward(pixels)).norm() + lam * (xt_with_grad - xt).norm()
                loss.backward()
                optimizer.step()
        et = model.apply_model(xt_with_grad.detach(), t, prompt=prompt)
        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
        xt_next = at_next.sqrt() * x0_t + (1-at_next).sqrt() * torch.randn_like(x0_t)
        xt = xt_next
    pixels = model.decode_first_stage(xt)
    return pixels


'''
Our implementations of "Stage-wise Distortion–Perception Traversal in Zero-shot Inverse Problems with Diffusion Models".
Under review.
'''
@torch.autocast("cuda", dtype=torch.float16)
def lmap_rps(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, optimize_iters=200, vae_lr=0.5, w_prior=0.15, noise_t=50, renoise_t=100, lam=0.1, eta_min=1e-5, ps_method='latent_dps', stable=False, prompt=None, classes=None):
    img = H_funcs.H_pinv(y_0).view([1, 3, 512, 512])
    x0_init = model.encode_first_stage(img)
    bs = x.size(0)
    x0_preds = []
    xs = []
    w_prior_init = w_prior
    # Stage 1: Maximizing a Posterior
    with torch.enable_grad():
        x0_t_with_grad = x0_init.clone().requires_grad_(True)
        optimizer = optim.AdamW([x0_t_with_grad], lr=vae_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=optimize_iters, eta_min=eta_min)
        for steps_n in tqdm(range(optimize_iters)):
            optimizer.zero_grad()
            pixels = model.decode_first_stage(x0_t_with_grad)
            # Likelihood term
            loss_likelihood = torch.linalg.norm(y_0-H_funcs.forward(pixels))
            i = int(noise_t)
            t = (torch.ones(bs) * i).to(x.device)
            at = alphas_cumprod[i]
            xt_with_grad = at.sqrt() * x0_t_with_grad + (1-at).sqrt() * torch.randn_like(x0_t_with_grad)
            et = model.apply_model(xt_with_grad, t, prompt=prompt)
            # Prior term
            loss_prior = w_prior * torch.sum(et.detach() * x0_t_with_grad)
            (loss_likelihood + loss_prior).backward()
            loss.backward()
            optimizer.step()
            scheduler.step()
    x0_map = x0_t_with_grad.detach()
    # Stage 2: Renoised Posterior Sampling
    x0_t = x0_t_with_grad.detach()
    with torch.no_grad():
        seq_next = [-1] + list(seq[:-1])
        at_init = alphas_cumprod[int(renoise_t)-1] if renoise_t > 0 else torch.tensor(1.0).cuda()
        noise = torch.randn_like(x0_t)
        xt = at_init.sqrt() * x0_t + (1 - at_init).sqrt() * noise
        xt_map = at_init.sqrt() * x0_map + (1 - at_init).sqrt() * noise
        for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
            if i >= int(renoise_t):
                continue
            at = alphas_cumprod[i]
            at_next = alphas_cumprod[j] if j >= 0 else torch.tensor(1.0).to(x.device)
            if ps_method == 'latent_dcdp':
                t = (torch.ones(bs) * i).to(x.device)
                et = model.apply_model(xt, t, prompt=prompt)
                x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
                with torch.enable_grad():
                    x0_t_with_grad = x0_t.clone().requires_grad_(True)
                    optimizer = optim.AdamW([x0_t_with_grad], lr=0.1)
                    for epoch in range(100):
                        optimizer.zero_grad()
                        pixels = model.decode_first_stage(x0_t_with_grad)
                        loss = (y_0 - H_funcs.forward(pixels)).norm()
                        loss.backward()
                        optimizer.step()
                x0_t = x0_t_with_grad.detach()
                add_up = (1-at_next).sqrt() * torch.randn_like(x0_t)
                xt_next = at_next.sqrt() * x0_t + add_up
                xt = xt_next
            else:
                with torch.enable_grad():
                    xt_with_grad = xt.clone().requires_grad_(True)
                    t = (torch.ones(bs) * i).to(x.device)
                    et = model.apply_model(xt_with_grad, t, prompt=prompt)
                    x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
                    pixels = model.decode_first_stage(x0_t)
                    if ps_method == 'psld':
                        loss1 = (y_0 - H_funcs.forward(pixels) - sigma_0 * torch.randn_like(y_0)).norm()
                        pixels_recon = H_funcs.proj(pixels, y_0)
                        loss2 = torch.linalg.norm(x0_t - model.encode_first_stage(pixels_recon.detach())) ** 2.0
                        loss = loss1 + loss2*lam
                        grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
                    else: # Only support DPS
                        pixels = pixels.clamp(-1, 1)
                        loss = torch.linalg.norm(y_0 - H_funcs.forward(pixels))
                        grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
                eta = 1.0
                sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
                xt_next = at_next.sqrt() * x0_t_cfg + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t) - lr * grad * at
                xt = xt_next
    pixels = model.decode_first_stage(xt)
    return pixels
