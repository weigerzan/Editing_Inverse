import torch
from tqdm import tqdm
import torchvision.utils as tvu
import os
import numpy as np
import torch.optim as optim
import lpips
import torch.nn.functional as F


def vae(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, optimize_iters=200, vae_lr=0.5, w_prior=0.15, noise_t=50, renoise_t=100, lam=0.1, eta_min=1e-5, ps_method='latent_dps', stable=False, prompt=None, classes=None):
    # print(y_0.shape)
    img = H_funcs.H_pinv(y_0).view([1, 3, 512, 512])
    # img = y_0.view([1,3,512,512])
    # img = y_0.view([1,3,512,512])
    # img = F.interpolate(
    #     y_0,
    #     scale_factor=4,
    #     mode="bilinear",   # 或者 "nearest", "bicubic"
    #     align_corners=False
    # )
    # img = img + torch.randn_like(img) * 0.01
    # with torch.enable_grad():
    #     img_with_grad = img.clone().requires_grad_(True)
    #     optimizer = optim.AdamW([img_with_grad], lr=0.001)
    #     for _ in range(5):
    #         optimizer.zero_grad()
    #         loss = torch.mean((y_0 - H_funcs.forward(img_with_grad))**2) # MSE
    #         loss.backward()
    #         optimizer.step()
    #         # print(loss.item())
    # img = img_with_grad.detach()
    # print(img.shape)
    x0_init = model.encode_first_stage(img)
    pixels_recon = model.decode_first_stage(x0_init)
    dis = torch.mean((pixels_recon - img)**2).item()
    # print(dis)
    # for _ in range(10):
    #     x0_init = model.encode_first_stage(model.decode_first_stage(x0_init))
    # optimize_iters = 25 + max(int((dis-0.11)/0.0002), 0)
    # x0_init = torch.randn_like(x0_init)
    n = x.size(0)
    x0_preds = []
    xs = []
    # loss_fn_vgg = lpips.LPIPS(net='vgg').cuda()
    w_prior_init = w_prior
    with torch.enable_grad():
        x0_t_with_grad = x0_init.clone().requires_grad_(True)
        optimizer = optim.AdamW([x0_t_with_grad], lr=vae_lr)
        # optimizer = optim.SGD([x0_t_with_grad], lr=vae_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=optimize_iters, eta_min=eta_min)
        for steps_n in tqdm(range(optimize_iters)):
            optimizer.zero_grad()
            pixels = model.decode_first_stage(x0_t_with_grad)
            # print(x0_t_with_grad)
            if not stable:
                loss_likelihood = torch.sum((y_0-H_funcs.forward(pixels))**2) # MAP
            else:
                loss_likelihood = torch.linalg.norm(y_0-H_funcs.forward(pixels))
            # loss_likelihood = torch.sum(torch.abs(y_0-H_funcs.forward(pixels)))
            
            # if 
            # print(loss_likelihood.item() / (y_0.shape[0] * y_0.shape[1] * y_0.shape[2] * y_0.shape[3]))
            # if steps_n > 20 and loss_likelihood.item() / (y_0.shape[0] * y_0.shape[1] * y_0.shape[2] * y_0.shape[3]) < 0.0238:
            #     break
            # if steps_n <= 280:
            #     loss_prior = w_prior * torch.sum(x0_t_with_grad**2)
            # else:
            # i = 400 // (steps_n - 280)
            i = int(noise_t)
            # prior
            t = (torch.ones(n) * i).to(x.device)
            at = alphas_cumprod[i]
            # score
            # with torch.enable_grad():
            # xt_with_grad = xt.clone().requires_grad_(True)
            xt_with_grad = at.sqrt() * x0_t_with_grad + (1-at).sqrt() * torch.randn_like(x0_t_with_grad)
            et = model.apply_model(xt_with_grad, t, prompt=prompt)
            x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
            # loss_prior = w_prior * torch.sum((x0_t - x0_t_with_grad)**2)
            loss_prior = w_prior * torch.sum(et.detach() * x0_t_with_grad)
            # 
            # w_prior -= w_prior_init / optimize_iters
            loss = loss_likelihood + loss_prior
            # print(loss_likelihood / loss_prior)
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(
            #     [x0_t_with_grad],
            #     max_norm=1.0
            # )
            optimizer.step()
            scheduler.step()  # 在每次迭代后更新 lr
    x0_map = x0_t_with_grad.detach()
    # 接一个PSLD或DPS
    x0_t = x0_t_with_grad.detach()
    # for _ in range(5):
    #     x0_t = model.encode_first_stage(model.decode_first_stage(x0_t))
    # eta = 0.005
    # for _ in range(2):
    #     with torch.enable_grad():
    #         x0_t_with_grad = x0_t.clone().requires_grad_(True)
    #         pixels = model.decode_first_stage(x0_t_with_grad)
    #         loss_likelihood = torch.sum((y_0-H_funcs.forward(pixels))**2) # MAP
    #         i = int(noise_t)
    #         # prior
    #         t = (torch.ones(n) * i).to(x.device)
    #         at = alphas_cumprod[i]
    #         # score
    #         xt_with_grad = at.sqrt() * x0_t_with_grad + (1-at).sqrt() * torch.randn_like(x0_t_with_grad)
    #         et = model.apply_model(xt_with_grad, t, prompt=prompt)
    #         x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
    #         loss_prior = w_prior * torch.sum(et.detach() * x0_t_with_grad)
    #         loss = loss_likelihood + loss_prior
    #         grad = torch.autograd.grad(outputs=loss, inputs=x0_t_with_grad)[0]
    #     x0_t = x0_t - eta * grad + (2 * eta) ** 0.5 * torch.randn_like(x0_t)

    with torch.no_grad():
        # x0_t += 0.2 * torch.randn_like(x0_t)
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        # seq_next_next = [-1, -1] + list(seq[:-2])
        # t = (torch.ones(n) * int(renoise_t)).to(x.device)
        # if renoise_t > 0:
        at_init = alphas_cumprod[int(renoise_t)-1] if renoise_t > 0 else torch.tensor(1.0).cuda()
        noise = torch.randn_like(x0_t)
        xt = at_init.sqrt() * x0_t + (1 - at_init).sqrt() * noise
        xt_map = at_init.sqrt() * x0_map + (1 - at_init).sqrt() * noise

        # xt = noise
        
        for i, j in tqdm(zip(reversed(seq), reversed(seq_next))):
            if i >= int(renoise_t):
                continue
            
            at = alphas_cumprod[i]
            at_next = alphas_cumprod[j]
            if j < 0:
                at_next = torch.tensor(1.0).cuda()
            # at_next_next = alphas_cumprod[j_next]
            # score
            if ps_method == 'latent_dcdp':
                t = (torch.ones(n) * i).to(x.device)
                # at = alphas_cumprod[i]
                # at_next = alphas_cumprod[j] if j >= 0 else
                et = model.apply_model(xt, t, prompt=prompt)
                x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
                with torch.enable_grad():
                    x0_t_with_grad = x0_t.clone().requires_grad_(True)
                    optimizer = optim.AdamW([x0_t_with_grad], lr=0.1)
                    for epoch in range(100):
                        optimizer.zero_grad()
                        pixels = model.decode_first_stage(x0_t_with_grad)
                        loss = torch.sum((y_0 - H_funcs.forward(pixels))**2)
                        # loss_likelihood = torch.sum((y_0-H_funcs.forward(pixels))**2) # MAP
                        # xt_with_grad = at.sqrt() * x0_t_with_grad + (1-at).sqrt() * torch.randn_like(x0_t_with_grad)
                        # et = model.apply_model(xt_with_grad, t, prompt=prompt)
                        # x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
                        # loss_prior = w_prior * torch.sum(et.detach() * x0_t_with_grad)
                        # loss = loss_likelihood + loss_prior
                        loss.backward()
                        optimizer.step()
                x0_t = x0_t_with_grad.detach()
                # re-encode
                # x0_t = model.encode_first_stage(model.decode_first_stage(x0_t))
                add_up = (1-at_next).sqrt() * torch.randn_like(x0_t)
                xt_next = at_next.sqrt() * x0_t + add_up
                xt = xt_next
            else:
                with torch.enable_grad():
                    xt_with_grad = xt.clone().requires_grad_(True)

                    # x_input = torch.cat((xt_with_grad, xt_map), dim=0)
                    # t = (torch.ones(n*2) * i).to(x.device)
                    # et = model.apply_model(x_input, t, prompt=prompt)
                    # et1, et2 = et[:n], et[n:]
                    t = (torch.ones(n) * i).to(x.device)
                    et = model.apply_model(xt_with_grad, t, prompt=prompt)
                    et1 = et
                    et2 = (xt_with_grad - at.sqrt() * x0_map) / (1 - at).sqrt()
                    # et = et1 + 0.1 * (et1 - et2)

                    x0_t = (xt_with_grad - et1 * (1 - at).sqrt()) / at.sqrt()
                    et_cfg = et1 + 0.0 * (et1 - et2)
                    x0_t_cfg = (xt_with_grad - et_cfg * (1 - at).sqrt()) / at.sqrt()
                    # pixels = model.decode_first_stage(x0_t)
                    pixels = model.decode_first_stage(x0_t_cfg)
                    # 原始代码里加了一步噪声
                    if ps_method == 'psld':
                        loss1 =torch.linalg.norm(y_0 - H_funcs.forward(pixels) - sigma_0 * torch.randn_like(y_0)) ** 2.0

                        pixels_recon = H_funcs.proj(pixels, y_0)
                        loss2 = torch.linalg.norm(x0_t - model.encode_first_stage(pixels_recon.detach())) ** 2.0
                        loss = loss1 + loss2*lam
                        # loss = loss / loss.item() * loss1.item()
                        # print(loss.item())
                        grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0] * at
                        # grad = grad

                    else:
                        # DPS
                        # loss = torch.sum((y_0 - H_funcs.forward(pixels))**2)
                        pixels = pixels.clamp(-1, 1)
                        if not stable:
                            loss = torch.linalg.norm(y_0 - H_funcs.forward(pixels)) ** 2.0
                        else:
                            loss = torch.linalg.norm(y_0 - H_funcs.forward(pixels))
                        # loss = torch.sum(torch.abs(y_0 - H_funcs.forward(pixels)))
                        # x0_t = model.encode_first_stage(pixels)
                        # loss = torch.linalg.norm(y_0 - H_funcs.forward(pixels)) ** 2.0
                        
                        grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0] * at
                    # xt_with_grad.grad.zero_()
                # xt_next_prime = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
                # undapte x0_t
                # cnt += 1
                alpha_t_bar = at
                alpha_t_next_bar = at_next
                alpha_t = alpha_t_bar/alpha_t_next_bar
                beta_t = 1-alpha_t
                noise = torch.randn_like(x)
                # xt = alpha_t.sqrt() * (1-alpha_t_next_bar)/(1-alpha_t_bar) * xt + alpha_t_next_bar.sqrt() * beta_t / (1-alpha_t_bar) * x0_t - grad / norm
                # DDPM update
                eta = 1.0
                sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
                # sigma = eta * (1-at_next).sqrt()
                # xt_next = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t) - grad * lr * at
                # xt_next = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t) - grad * lr
                # xt_next = beta_t * at_next.sqrt() / (1-at) * x0_t + (1 - at_next) / (1 - at) * alpha_t.sqrt() * xt + sigma * torch.randn_like(x0_t) - lr * grad
                noise = torch.randn_like(x0_t)
                # xt_next = beta_t * at_next.sqrt() / (1-at) * x0_t_cfg + (1 - at_next) / (1 - at) * alpha_t.sqrt() * xt + sigma * noise - lr * grad
                xt_next = at_next.sqrt() * x0_t_cfg + (1-at_next - sigma**2).sqrt() * et + sigma * noise - lr * grad
                # xt_next = mean + var.sqrt() * torch.randn_like(x)

                # xt_map_next = beta_t * at_next.sqrt() / (1-at) * x0_map + (1 - at_next) / (1 - at) * alpha_t.sqrt() * xt + sigma * torch.randn_like(x0_t) - lr * grad
                xt_map_next = beta_t * at_next.sqrt() / (1-at) * x0_map + (1 - at_next) / (1 - at) * alpha_t.sqrt() * xt + sigma * noise - lr * grad
                xt_map = xt_map_next
                xt = xt_next
        # for _ in range(50):
        #     with torch.enable_grad():
        #         xt = xt.clone().requires_grad_(True)
        #         pixels = model.decode_first_stage(xt)
        #         # pixels = img.clone().requires_grad_(True)
        #         # pixels = model.decode_first_stage(x0_t)
        #         loss = torch.linalg.norm(y_0 - H_funcs.forward(pixels)) ** 2.0
        #         grad = torch.autograd.grad(outputs=loss, inputs=xt)[0]
        #         xt = xt.detach() - lr * grad 
    img = model.decode_first_stage(xt)
    # for _ in range(1):
    #     with torch.enable_grad():
    #         pixels = img.clone().requires_grad_(True)
    #         # pixels = model.decode_first_stage(x0_t)
    #         loss = torch.linalg.norm(y_0 - H_funcs.forward(pixels)) ** 2.0
    #         grad = torch.autograd.grad(outputs=loss, inputs=pixels)[0]
    #         img = img - lr * grad
    x0_preds.append(img.to('cpu'))
    xs.append(img.to('cpu'))

    return xs, x0_preds


'''
Reproduction of "Solving Inverse Problems with Latent Diffusion Models via Hard Data Consistency".
https://arxiv.org/pdf/2307.08123
'''
@torch.autocast("cuda", dtype=torch.bfloat16)
def resample(x, seq, model, H_funcs, y_0, sigma_0, lr, N, prompt=None, classes=None):
    # basic coefficients
    seq_len = len(seq)
    xt = torch.randn([x.shape(0), model.latent_c, model.latent_h, model.latent_w]).to(x.device)
    gamma = 40
    eta = 1.0
    inter_timesteps = 5
    x0_preds = []
    xs = []
    cnt = -1
    for n in tqdm(seq):
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            noise_pred, timestep, next_timestep = model.apply_model(xt_with_grad, n, prompt=prompt)
            x0_t = xt + (1.0 - timestep) * noise_pred
            pixels = model.decode_first_stage(x0_t)
            y0_pred = H_funcs.forward(pixels)
            loss = (y_0 - y0_pred).norm()
            grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
            grad = grad
        print(grad.norm().item())
        xt_next_prime = xt + (next_timestep - timestep) * noise_pred.detach() - grad * lr * timestep
        xt_next = xt_next_prime
        cnt += 1
        if n > seq_len * 1/3 and n < seq_len - 1:
            # copy from official code
            xt_temp = xt_next
            # only perform optimization every 1 steps
            if n % 1 == 0:
                if n < seq_len * 2/3:
                    # pixel space optimization
                    pixels = model.decode_first_stage(x0_t.detach())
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
                        x0_t_with_grad = x0_t.detach().clone().requires_grad_(True)
                        optimizer = optim.AdamW([x0_t_with_grad], lr=1e-3)
                        for epoch in range(500):
                            # latent space optimization
                            optimizer.zero_grad()
                            pixels = model.decode_first_stage(x0_t_with_grad)
                            loss = (y_0-H_funcs.forward(pixels)).norm()
                            loss.backward()
                            optimizer.step()
                            if loss.item() < 1e-4:
                                break # early stop
                        print(loss.item())
                    # resample
                    x0_t_hat = x0_t_with_grad.detach()
                sigma_t_square = gamma * (1-next_timestep)/timestep * (1-timestep/next_timestep)
                if sigma_t_square == 0:
                    std = torch.tensor(0)
                    mean = xt_next_prime
                else:
                    std = sigma_t_square.sqrt() * (1-next_timestep) / (sigma_t_square + 1 - next_timestep)
                    mean = (sigma_t_square.sqrt() * next_timestep * x0_t_hat + (1-next_timestep) * xt_next_prime) / (sigma_t_square + 1 - next_timestep)
                xt_next = mean + std * torch.randn_like(xt)
        xt = xt_next
    # last iteration optimization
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
    x0_t = xt_next = pixels
    x0_preds.append(x0_t.to('cpu'))
    xs.append(xt_next.to('cpu'))
    return xs, x0_preds


'''
Reproduction of "Diffusion Posterior Sampling for General Noisy Inverse Problems"
https://arxiv.org/pdf/2209.14687
'''
@torch.autocast("cuda", dtype=torch.bfloat16)
def latent_dps(x, seq, model, H_funcs, y_0, sigma_0, lr, N, prompt=None, classes=None):
    seq_len = len(seq)
    xt = torch.randn([x.shape[0], model.latent_c, model.latent_h, model.latent_w]).to(x.device)
    x0_preds = []
    xs = []
    for n in tqdm(seq):
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            noise_pred, timestep, next_timestep = model.apply_model(xt_with_grad, n, prompt=prompt)
            x0_t = xt_with_grad + (1.0 - timestep) * noise_pred
            pixels = model.decode_first_stage(x0_t)
            loss = (y_0 - H_funcs.forward(pixels)).norm()
            grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
        print(loss.item())
        xt_next = xt + (next_timestep - timestep) * noise_pred - grad * lr * timestep
        xt = xt_next.detach()
        pixels = model.decode_first_stage(xt)
        x0_t = xt_next = pixels
        x0_preds.append(x0_t.to('cpu'))
        xs.append(xt_next.to('cpu'))
    return xs, x0_preds


'''
Reproduction of "Iterative Reconstruction Based on Latent Diffusion Model for Sparse Data Reconstruction"
https://arxiv.org/pdf/2307.12070v1
'''
@torch.autocast("cuda", dtype=torch.bfloat16)
def ldir(x, seq, model, H_funcs, y_0, sigma_0, lr, N, prompt=None, classes=None):
    xt = torch.randn([x.shape[0], model.latent_c, model.latent_h, model.latent_w]).to(x.device)
    x0_preds = []
    xs = []
    for n in tqdm(seq):
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            noise_pred, timestep, next_timestep = model.apply_model(xt_with_grad, n, prompt=prompt)
            x0_t = xt_with_grad + (1.0 - timestep) * noise_pred
            xt_next_par = xt + (next_timestep - timestep) * noise_pred
            pixels = model.decode_first_stage(xt_next_par)
            loss = (y_0 - H_funcs.forward(pixels)).norm()
            grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
            print(loss.item())
        xt_next = xt_next_par - grad * lr * timestep
        xt = xt_next
    pixels = model.decode_first_stage(xt.detach())
    x0_t = xt_next = pixels
    x0_preds.append(x0_t.to('cpu'))
    xs.append(xt_next.to('cpu'))
    return xs, x0_preds


'''
Reproduction of "Beyond First-Order Tweedie: Solving Inverse Problems using Latent Diffusion"
https://arxiv.org/pdf/2312.00852
'''
@torch.autocast("cuda", dtype=torch.bfloat16)
def stsl(x, seq, model, H_funcs, y_0, sigma_0, lr, N, stepsize=0.02, prompt=None, classes=None):
    xt = torch.randn([x.shape[0], model.latent_c, model.latent_h, model.latent_w]).to(x.device)
    # Basic configs
    d = x.shape[1] * x.shape[2] * x.shape[3]
    N = 2
    lam = 1.0
    K= 5
    nv = 2
    x0_preds = []
    xs = []
    # Stage 1: DDIM inversion
    x0_inverse = model.encode_first_stage(H_funcs.H_pinv(y_0).view(*x.shape))
    minimal_timestep = model.get_minimal_timestep(x0_inverse)
    xt = x0_inverse * minimal_timestep + (1 - minimal_timestep) * torch.randn_like(x0_inverse)
    for n in tqdm(reversed(seq)):
        noise_pred, timestep, next_timestep = model.apply_model_ddim_inversion(xt, n, prompt=prompt)
        xt = xt + (next_timestep - timestep) * noise_pred
    # Stage 2: Posterior Sampling with Second-Order Tweedie
    for n in tqdm(seq):
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            optimizer = optim.Adam([xt_with_grad], lr=lr)
            for _ in range(K):
                optimizer.zero_grad()
                noise_pred, timestep, next_timestep = model.apply_model(xt_with_grad, n, prompt=prompt)
                s_t = noise_pred / (1-timestep)
                x0_t = xt_with_grad + (1.0 - timestep) * noise_pred
                pixels = model.decode_first_stage(x0_t)
                # Jacobian-vector product
                loss2 = None
                for _ in range(N):
                    random_noise = torch.randn_like(x)
                    xt_purt = xt_with_grad + random_noise
                    noise_purt, _, _ = model.apply_model(xt_purt, n, prompt=prompt)
                    s_t_purt = noise_purt / (1-timestep)
                    if loss2 is None:
                        loss2 = torch.sum(random_noise*(s_t_purt - s_t))
                    else:
                        loss2 += torch.sum(random_noise*(s_t_purt - s_t))
                # Data fidelity
                loss1 = torch.sum((y_0 - H_funcs.forward(pixels))**2)
                loss = lam * loss1 + stepsize/d * loss2/N
                loss.backward()
                optimizer.step()
        xt = xt_with_grad.detach()
        # Flow update
        noise_pred, timestep, next_timestep = model.apply_model(xt, n, prompt=prompt)
        xt_next = xt + (1 - timestep) * noise_pred
        xt = xt_next
    pixels = model.decode_first_stage(xt)
    x0_t = xt_next = pixels
    x0_preds.append(x0_t.to('cpu'))
    xs.append(xt_next.to('cpu'))
    return xs, x0_preds


'''
Reproduction of "Solving Linear Inverse Problems Provably via Posterior Sampling with Latent Diffusion Models"
https://arxiv.org/abs/2307.00619
'''
@torch.autocast("cuda", dtype=torch.bfloat16)
def psld(x, seq, model, H_funcs, y_0, sigma_0, lr, lam, N, prompt=None, classes=None):
    xt = torch.randn([x.shape[0], model.latent_c, model.latent_h, model.latent_w]).to(x.device)
    x0_preds = []
    xs = []
    for n in tqdm(seq):
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            et = model.apply_model(xt_with_grad, t, prompt=prompt)
            x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
            pixels = model.decode_first_stage(x0_t)
            # 原始代码里加了一步噪声
            # predicted_y0 = H_funcs.forward(pixels)
            # loss1 = torch.linalg.norm(y_0 - predicted_y0 - sigma_0 * torch.randn_like(y_0))
            pixels_recon = H_funcs.proj(pixels.detach().clone(), y_0)
            loss2 = torch.linalg.norm(x0_t - model.encode_first_stage(pixels_recon.detach()))

            loss1 = torch.linalg.norm(y_0 - H_funcs.forward(pixels))


            loss = loss1 + loss2*lam
            # loss = loss1
            # loss = loss2
            # loss = loss / loss.item() * loss1.item()
            # print(loss.item())
            grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
            grad = grad
            # xt_with_grad.grad.zero_()
        # xt_next_prime = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
        # undapte x0_t
        cnt += 1
        alpha_t_bar = at
        alpha_t_next_bar = at_next
        alpha_t = alpha_t_bar/alpha_t_next_bar
        beta_t = 1-alpha_t
        noise = torch.randn_like(x)
        # xt = alpha_t.sqrt() * (1-alpha_t_next_bar)/(1-alpha_t_bar) * xt + alpha_t_next_bar.sqrt() * beta_t / (1-alpha_t_bar) * x0_t - grad / norm
        # DDPM update
        sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
        xt_next = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t) - grad * lr * at
        # xt_next = mean + var.sqrt() * torch.randn_like(x)
        xt = xt_next

    pixels = model.decode_first_stage(xt)
    x0_t = xt_next = pixels
    x0_preds.append(x0_t.to('cpu')) 
    xs.append(xt_next.to('cpu'))

    return xs, x0_preds

def daps_latent(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, prompt=None, classes=None):
    def ode(xt, t, order=5):
        # 5步ddim求x0
        n = xt.shape[0]
        skip = t // (order - 1)
        if skip > 0:
            seq = range(0, t, skip)
        else:
            seq = [0]
        # print(list(seq))
        # print(seq)
        seq = list(seq)[1:] + [t]
        seq_next = [-1] + list(seq[:-1])
        # b = self.betas
        for i, j in zip(reversed(seq), reversed(seq_next)):
            # steps.append(i)
            t = (torch.ones(n) * i).to(xt.device)
            next_t = (torch.ones(n) * j).to(xt.device)
            # at = compute_alpha(b, t.long())
            # at_next = compute_alpha(b, next_t.long())
            at = alphas_cumprod[i]
            at_next = alphas_cumprod[j]
            et = model.apply_model(xt, t, prompt=prompt)
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            x0_t = x0_t.clip(-1, 1)
            xt_next = at_next.sqrt() * x0_t + (1-at_next).sqrt() * et
            xt = xt_next
            # print(xt.norm())
        return xt
    def langevin(x0, y_0, eta, at, N=100, sigma_0=0.01, nonlinear=True):
        with torch.enable_grad():
            rt = max((1-at).sqrt(), 1e-4)
            # sigma_0 = self.sigma_0
            # sigma_0 = 0.12
            x0_variable = x0.detach().clone().requires_grad_()
            for _ in range(N):
                # loss = torch.sum((x0_variable - x0)**2) / (2*rt**2) + torch.sum((self.H_funcs.H(x0_variable)-y_0)**2) / (2*sigma_0**2)
                # error = y_0 - self.H_funcs.H(x0_t)
                if sigma_0 == 0 and not nonlinear:
                    loss = torch.sum((H_funcs.forward(model.decode_first_stage(x0_variable))-y_0)**2)/eta/2
                    # loss = torch.sum((x0_variable - x0)**2) / (2*rt**2) + torch.sum((self.H_funcs.H(x0_variable)-y_0)**2) / (2*sigma_0**2)
                # elif at[0,0,0,0] == 1:
                #     loss = torch.sum((x0_variable - x0)**2)/eta/2
                else:
                    # loss = torch.sum((x0_variable - x0)**2) / (2*rt**2) + torch.sum((H_funcs.forward(model.decode_first_stage(x0_variable))-y_0)**2) / (2*sigma_0**2)
                    loss = (x0_variable - x0).norm() / (2*rt**2) + (H_funcs.forward(model.decode_first_stage(x0_variable))-y_0).norm() / (2*sigma_0**2)
                    # loss = torch.sum((x0_variable - x0)**2) * (2*sigma_0**2) / (2*rt**2) + torch.sum((self.H_funcs.H(x0_variable)-y_0)**2)
                print(loss.item())
                grad = torch.autograd.grad(outputs=loss, inputs=x0_variable)[0]
                x0_variable = x0_variable - eta * grad + (2*eta)**0.5 * torch.randn_like(x0)
                # print(x0_variable.norm())
        return x0_variable.detach()
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        seq_next_next = [-1, -1] + list(seq[:-2])
        alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
        xt = torch.randn_like(x)
        eta = 1.0
        x0_preds = []
        xs = []
        cnt = 0
        eta0 = lr
        delta = 1e-2
        order = 5
        T = 1000
        cnt = 0
        for i, j, j_next in tqdm(zip(reversed(seq), reversed(seq_next), reversed(seq_next_next))):
            cnt += 1
            t = (torch.ones(n) * i).to(x.device)
            at = alphas_cumprod[i]
            at_next = alphas_cumprod[j]
            x0_t = ode(xt, int(t[0]), order=5)
            eta = eta0 * (delta + t[0]/T * (1-delta))
            # eta = at[0,0,0,0]
            x0_t_hat = langevin(x0_t, y_0, eta, at, sigma_0=0.01, nonlinear=True)
            x0_t = x0_t_hat
            add_up = (1-at_next).sqrt() * torch.randn_like(x0_t)
            xt_next = at_next.sqrt() * x0_t + add_up
            xt = xt_next

        pixels = model.decode_first_stage(xt)
        x0_t = xt_next = pixels
        x0_preds.append(x0_t.to('cpu')) 
        xs.append(xt_next.to('cpu'))

    return xs, x0_preds


def dcdp_latent(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, optimize_iters=100, prompt=None, classes=None):
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        seq_next_next = [-1, -1] + list(seq[:-2])
        alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
        xt = torch.randn_like(x) * (1 - alphas_cumprod[seq[-1]]).sqrt()
        eta = 1.0
        x0_preds = []
        xs = []
        cnt = 0
        for i, j, j_next in tqdm(zip(reversed(seq), reversed(seq_next), reversed(seq_next_next))):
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
                    loss = torch.sum((y_0 - H_funcs.forward(pixels))**2)
                    loss.backward()
                    optimizer.step()
            x0_t = x0_t_with_grad.detach()
            # re-encode
            x0_t = model.encode_first_stage(model.decode_first_stage(x0_t))
            add_up = (1-at_next).sqrt() * torch.randn_like(x0_t)
            xt_next = at_next.sqrt() * x0_t + add_up
            xt = xt_next

        pixels = model.decode_first_stage(xt)
        x0_t = xt_next = pixels
        x0_preds.append(x0_t.to('cpu')) 
        xs.append(xt_next.to('cpu'))

    return xs, x0_preds


def dmap_latent(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N=2, prompt=None, classes=None):
    with torch.no_grad():
        n = x.size(0)
        d = x.size(1) * x.size(2) * x.size(3)
        seq_next = [-1] + list(seq[:-1])
        seq_next_next = [-1, -1] + list(seq[:-2])
        alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
        xt = torch.randn_like(x)
        gamma = 40
        eta = 1.0
        x0_preds = []
        xs = []
        # print(xt.shape)
        # print(alphas_cumprod)
        # lr = 0.1
        cnt = 0
        for i, j, j_next in tqdm(zip(reversed(seq), reversed(seq_next), reversed(seq_next_next))):
            t = (torch.ones(n) * i).to(x.device)
            t_next = (torch.ones(n) * j).to(x.device)
            at = alphas_cumprod[i]
            at_next = alphas_cumprod[j]
            at_next_next = alphas_cumprod[j_next]
            # score
            et = model.apply_model(xt, t, prompt=prompt)
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            # DDPM update
            sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
            xt_next = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t)
            # xt_next = mean + var.sqrt() * torch.randn_like(x)
            # xt = xt_next
            mu_t = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et
            if j >= 0:
                for _ in range(N):
                    with torch.enable_grad():
                        xt_with_grad = xt_next.clone().requires_grad_(True)
                        et = model.apply_model(xt_with_grad, t_next, prompt=prompt)
                        x0_t = (xt_with_grad - et * (1 - at_next).sqrt()) / at_next.sqrt()
                        pixels = model.decode_first_stage(x0_t)
                        loss = torch.norm(y_0 - H_funcs.forward(pixels))
                        grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
                        # grad = grad
                    xt_next = xt_next - lr * grad * at_next
                    xt_next = mu_t + (xt_next - mu_t) / torch.norm(xt_next - mu_t) * sigma * (d ** 0.5)
            xt = xt_next

        pixels = model.decode_first_stage(xt)
        x0_t = xt_next = pixels
        x0_preds.append(x0_t.to('cpu'))
        xs.append(xt_next.to('cpu'))

    return xs, x0_preds

def sitcom_latent(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, optimize_iters=30, prompt=None, classes=None):
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        seq_next_next = [-1, -1] + list(seq[:-2])
        alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).cuda()))
        xt = torch.randn_like(x) * (1 - alphas_cumprod[seq[-1]]).sqrt()
        eta = 1.0
        x0_preds = []
        xs = []
        cnt = 0
        lam = 0.0
        for i, j, j_next in tqdm(zip(reversed(seq), reversed(seq_next), reversed(seq_next_next))):
            t = (torch.ones(n) * i).to(x.device)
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
                    # loss = torch.sum((y_0 - H_funcs.forward(pixels))**2) + lam * torch.sum((xt_with_grad - xt)**2)
                    loss = (y_0 - H_funcs.forward(pixels)).norm() + lam * (xt_with_grad - xt).norm()
                    # print(loss.item())
                    
                    loss.backward()
                    optimizer.step()
            xt = xt_with_grad.detach()
            et = model.apply_model(xt, t, prompt=prompt)
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            add_up = (1-at_next).sqrt() * torch.randn_like(x0_t)
            xt_next = at_next.sqrt() * x0_t + add_up
            xt = xt_next

        pixels = model.decode_first_stage(xt)
        x0_t = xt_next = pixels
        x0_preds.append(x0_t.to('cpu')) 
        xs.append(xt_next.to('cpu'))

    return xs, x0_preds