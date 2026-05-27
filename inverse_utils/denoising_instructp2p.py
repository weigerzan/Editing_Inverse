import torch
from tqdm import tqdm
import torchvision.utils as tvu
import os
import numpy as np
import torch.optim as optim
import lpips
import torch.nn.functional as F


'''
Simple implementation of DPS with InstructP2P.
'''
@torch.autocast("cuda", dtype=torch.float16)
def simple_edit(x, seq, model, alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, prompt=None, classes=None):
    bs = x.size(0)
    seq_next = torch.cat([seq[1:], torch.tensor([seq[-1]]).to(seq.device)])
    alphas_cumprod = torch.cat((alphas_cumprod, torch.tensor([1.0]).to(alphas_cumprod.device)))
    # xt = torch.randn_like(x)
    xt = x
    # print(xt)
    eta = 1.0
    # prompt = ['this is a photo with title: ' + prompt[0] + ', restore this image']
    prompt = ['ignore the reference image, generate a image titled: ' + prompt[0]]
    pixels = None
    refimg = H_funcs.H_pinv(y_0).view(-1, 3, 512, 512)
    for t, t_next in tqdm(zip(seq, seq_next)):
        t = (torch.ones(bs) * t.cpu()).to(x.device)
        at = alphas_cumprod[round(t.item())]
        at_next = alphas_cumprod[round(t_next.item())]
        with torch.enable_grad():
            xt_with_grad = xt.clone().requires_grad_(True)
            # refimg = y_0.view(-1, 3, 512, 512) if pixels is None else pixels.detach().view(-1, 3, 512, 512)
            et = model.apply_model(xt_with_grad, t, refimg=refimg, prompt=prompt, text_cfg=1.1, img_cfg=1.1)
            x0_t = (xt_with_grad - et * (1 - at).sqrt()) / at.sqrt()
            pixels = model.decode_first_stage(x0_t)
            # refimg = pixels.detach()
            loss = (y_0 - H_funcs.forward(pixels)).norm()
            grad = torch.autograd.grad(outputs=loss, inputs=xt_with_grad)[0]
            # print(grad)
        print(loss.item())
        print(t, t_next)
        sigma = eta * ((1-at_next)/(1-at)).sqrt() * (1-at/at_next).sqrt()
        xt_next = at_next.sqrt() * x0_t + (1-at_next - sigma**2).sqrt() * et + sigma * torch.randn_like(x0_t) - grad * lr * at
        xt = xt_next
    pixels = model.decode_first_stage(xt)
    return pixels.cpu()