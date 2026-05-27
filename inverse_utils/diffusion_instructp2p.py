import os
import logging
import time
import glob
from typing import Any, Callable, Dict, List, Optional, Union
import argparse
import random
import yaml

from skimage.metrics import structural_similarity as ssim
import numpy as np
import tqdm
import torch
import torch.utils.data as data
import torchvision.transforms as T

from datasets import get_dataset, data_transform, inverse_data_transform
from inverse_utils.denoising_instructp2p import simple_edit
import lpips

import torchvision.utils as tvu
from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler
import torchvision.transforms as T

class InstructPix2Pix(torch.nn.Module):
    def __init__(self, model_id: str="/nas/datasets/zjw/pretrained/models--timbrooks--instruct-pix2pix/snapshots/31519b5cb02a7fd89b906d88731cd4d6a7bbf88d/", device: torch.device=torch.device("cuda")):
        super().__init__()
        self.device = device
        self.model_id = model_id
        self.pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            safety_checker=None
        ).to(device)
        self.scheduler = EulerAncestralDiscreteScheduler.from_config(self.pipe.scheduler.config)
        self.alphas_cumprod = self.pipe.scheduler.alphas_cumprod
        self.unet = self.pipe.unet
        self.vae = self.pipe.vae
        self.unet.eval()
        self.vae.eval()
        self.tokenizer = self.pipe.tokenizer
        self.text_encoder = self.pipe.text_encoder
    
    def set_timesteps(self, num_inference_steps: int):
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)
        self.timesteps = self.pipe.scheduler.timesteps

    def prepare_latents(self, refimg: torch.Tensor) -> torch.Tensor:
        image_latents = self.pipe.prepare_image_latents(refimg, 1, 1, torch.float16, self.device, True,)
        height, width = image_latents.shape[-2:]
        height = height * self.pipe.vae_scale_factor
        width = width * self.pipe.vae_scale_factor
        num_channels_latents = self.pipe.vae.config.latent_channels
        latents = self.pipe.prepare_latents(
            1 ,
            num_channels_latents,
            height,
            width,
            torch.float16,
            self.device,
            None,
            None,
        )
        # important: rescale original latents
        latents = latents * self.alphas_cumprod[round(self.timesteps[0].item())] ** 0.5
        print('Rescale latents by sqrt(alpha_cumprod[t]) = ', self.alphas_cumprod[round(self.timesteps[0].item())].sqrt().item())
        return latents

    @torch.autocast("cuda", dtype=torch.float16)
    def apply_model(self, z_t: torch.Tensor, t: torch.Tensor, refimg: torch.Tensor, prompt: str, 
                        text_cfg: float = 7.5, img_cfg: float = 1.5, negative_prompt: Optional[str] = None) -> torch.Tensor:
        # 1. Define call parameters
        do_classifier_free_guidance = text_cfg > 1.0 and img_cfg >= 1.0
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = 1
        num_images_per_prompt = 1
        # 2. Encode input prompt
        prompt_embeds = self.pipe._encode_prompt(
            prompt,
            self.device,
            num_images_per_prompt=num_images_per_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
            negative_prompt=negative_prompt,
            prompt_embeds=None,
            negative_prompt_embeds=None,
        )
        # 3. Preprocess image
        # image = self.pipe.image_processor.preprocess(refimg)
        image = refimg
        # print(image, image.max(), image.min(), image.shape)
        # 4. Prepare Image latents
        image_latents = self.pipe.prepare_image_latents(
            image,
            batch_size,
            num_images_per_prompt,
            prompt_embeds.dtype,
            self.device,
            do_classifier_free_guidance,
        )
        # 5. Check that shapes of latents and image match the UNet channels
        num_channels_image = image_latents.shape[1]

        # 6. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
        extra_step_kwargs = self.pipe.prepare_extra_step_kwargs(None, 0.0)
        # 6.1 Add image embeds for IP-Adapter
        added_cond_kwargs = None
        # 7. Calculate score
        latent_model_input = torch.cat([z_t] * 3) if do_classifier_free_guidance else z_t
        # concat latents, image_latents in the channel dimension
        # scaled_latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)
        # scaled_latent_model_input = torch.cat([scaled_latent_model_input, image_latents], dim=1)
        latent_model_input = torch.cat([latent_model_input, image_latents], dim=1)
        # predict the noise residual
        noise_pred = self.pipe.unet(
            latent_model_input,
            t,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs=added_cond_kwargs,
            cross_attention_kwargs=None,
            return_dict=False,
        )[0]
        # perform guidance
        if do_classifier_free_guidance:
            noise_pred_text, noise_pred_image, noise_pred_uncond = noise_pred.chunk(3)
            noise_pred = (
                noise_pred_uncond
                + text_cfg * (noise_pred_text - noise_pred_image)
                + img_cfg * (noise_pred_image - noise_pred_uncond)
            )
        return noise_pred
    
    @torch.autocast("cuda", dtype=torch.float16)
    def encode_first_stage(self, x):
        latent = self.vae.encode(x).latent_dist.sample() * self.vae.config.scaling_factor
        return latent
    
    @torch.autocast("cuda", dtype=torch.float16)
    def decode_first_stage(self, z):
        recon_img = self.vae.decode(z / self.vae.config.scaling_factor).sample
        return recon_img


class Diffusion(object):
    def __init__(self, args, config, device=None):
        self.args = args
        self.config = config
        self.config.data.image_size = 512  # for coco
        if device is None:
            device = (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        self.device = device

    def sample(self):
        model = InstructPix2Pix(model_id="/nas/datasets/zjw/pretrained/models--timbrooks--instruct-pix2pix/snapshots/31519b5cb02a7fd89b906d88731cd4d6a7bbf88d/", device="cuda")
        self.alphas_cumprod = model.alphas_cumprod.cuda()
        self.num_timesteps = len(self.alphas_cumprod)
        self.sample_sequence(model)

    @torch.no_grad()
    def sample_sequence(self, model, cls_fn=None):
        args, config = self.args, self.config
        from datasets.laion import LAION
        test_dataset = LAION(data_root="/nas/datasets/zjw/Edit_inverse/Laion_512_100imgs")     
        if args.subset_start >= 0 and args.subset_end > 0:
            assert args.subset_end > args.subset_start
            test_dataset = torch.utils.data.Subset(test_dataset, range(args.subset_start, args.subset_end))
        else:
            args.subset_start = 0
            args.subset_end = len(test_dataset)
        print(f'Dataset has size {len(test_dataset)}')    
        def seed_worker(worker_id):
            worker_seed = args.seed % 2**32
            np.random.seed(worker_seed)
            random.seed(worker_seed)
        g = torch.Generator()
        g.manual_seed(args.seed)
        val_loader = data.DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=4,
            worker_init_fn=seed_worker,
            generator=g,
        )
        deg = args.deg
        H_funcs = None        
        if 'sr' in deg:
            if deg[:10] == 'sr_bicubic':
                factor = int(deg[10:])
                from obs_functions.Hfuncs import SRConv
                def bicubic_kernel(x, a=-0.5):
                    if abs(x) <= 1:
                        return (a + 2)*abs(x)**3 - (a + 3)*abs(x)**2 + 1
                    elif 1 < abs(x) and abs(x) < 2:
                        return a*abs(x)**3 - 5*a*abs(x)**2 + 8*a*abs(x) - 4*a
                    else:
                        return 0
                k = np.zeros((factor * 4))
                for i in range(factor * 4):
                    x = (1/factor)*(i- np.floor(factor*4/2) +0.5)
                    k[i] = bicubic_kernel(x)
                k = k / np.sum(k)
                kernel = torch.from_numpy(k).float().to(self.device)
                H_funcs = SRConv(kernel / kernel.sum(), \
                                self.config.data.channels, self.config.data.image_size, self.device, stride = factor)
            else:
                # Super-Resolution
                blur_by = int(deg[2:])
                from obs_functions.Hfuncs import SuperResolution
                H_funcs = SuperResolution(config.data.channels, config.data.image_size, blur_by, self.device)
        elif 'inp' in deg:
            # Random inpainting
            missing_r = torch.randperm(config.data.image_size**2)[:config.data.image_size**2 // 2].to(self.device).long()
            from obs_functions.Hfuncs import Inpainting
            H_funcs = Inpainting(config.data.channels, config.data.image_size, missing_r, self.device)
        elif deg == 'deblur_aniso':
            from obs_functions.Hfuncs import Deblurring2D
            sigma = 20
            pdf = lambda x: torch.exp(torch.Tensor([-0.5 * (x/sigma)**2]))
            kernel2 = torch.Tensor([pdf(-4), pdf(-3), pdf(-2), pdf(-1), pdf(0), pdf(1), pdf(2), pdf(3), pdf(4)]).to(self.device)
            sigma = 1
            pdf = lambda x: torch.exp(torch.Tensor([-0.5 * (x/sigma)**2]))
            kernel1 = torch.Tensor([pdf(-4), pdf(-3), pdf(-2), pdf(-1), pdf(0), pdf(1), pdf(2), pdf(3), pdf(4)]).to(self.device)
            H_funcs = Deblurring2D(kernel1 / kernel1.sum(), kernel2 / kernel2.sum(), self.config.data.channels, self.config.data.image_size, self.device)
        elif 'cs' in deg:
            compress_by = int(deg[2:])
            from obs_functions.Hfuncs import WalshHadamardCS
            H_funcs = WalshHadamardCS(self.config.data.channels, self.config.data.image_size, compress_by, torch.randperm(self.config.data.image_size**2, device=self.device), self.device)
        elif deg == 'deblur_gaussian_61':
            from obs_functions.Hfuncs import GaussianBlurOperator
            H_funcs = GaussianBlurOperator(kernel_size=61, intensity=3.0, device=self.device)
        elif 'deblur_gauss' in deg:
            # Gaussian Deblurring
            from obs_functions.Hfuncs import Deblurring
            sigma = 10
            pdf = lambda x: torch.exp(torch.Tensor([-0.5 * (x/sigma)**2]))
            kernel = torch.Tensor([pdf(-2), pdf(-1), pdf(0), pdf(1), pdf(2)]).to(self.device)
            H_funcs = Deblurring(kernel / kernel.sum(), config.data.channels, self.config.data.image_size, self.device)
        elif deg == 'denoise':
            from obs_functions.Hfuncs import Denoising
            H_funcs = Denoising(config.data.channels, config.data.image_size, self.device)
        elif 'phase' in deg:
            # Phase Retrieval
            from obs_functions.Hfuncs import PhaseRetrievalOperator
            H_funcs = PhaseRetrievalOperator(oversample=2.0, device=self.device)
        elif 'hdr' in deg:
            # HDR
            from obs_functions.Hfuncs import HDR
            H_funcs = HDR()
        elif deg == 'deblur_nonlinear':
            from obs_functions.Hfuncs import NonlinearBlurOperator
            H_funcs = NonlinearBlurOperator(self.device, opt_yml_path='./bkse/options/generate_blur/default.yml')   
        else:
            print("ERROR: degradation type not supported")
            quit()

        # for linear observations
        args.sigma_0 = 2 * args.sigma_0 #to account for scaling to [-1,1]
        sigma_0 = args.sigma_0
        print(f'Start from {args.subset_start}')
        idx_init = idx_so_far = args.subset_start
        avg_psnr = 0.0
        avg_ssim = 0.0
        avg_lpips = 0.0
        avg_rmse = 0.0
        pbar = tqdm.tqdm(val_loader)
        loss_fn_vgg = lpips.LPIPS(net='vgg').cuda()
        for batch in pbar:
            x_orig = batch['image']
            prompt = batch['caption']
            x_orig = x_orig.to(self.device)
            x_orig = data_transform(self.config, x_orig)
            latent = model.encode_first_stage(x_orig)
            # # for Debug
            # recon = model.decode_first_stage(latent)
            # print(torch.norm(recon - x_orig) / torch.norm(x_orig))
            # recon = recon.detach().cpu()
            # # 取第一个样本
            # img_tensor = recon[0]
            # # 将 [-1,1] -> [0,1]
            # img_tensor = (img_tensor + 1.0) / 2.0
            # img_tensor = torch.clamp(img_tensor, 0.0, 1.0)
            # # 转成 PIL.Image
            # to_pil = T.ToPILImage()
            # img = to_pil(img_tensor)
            # # 保存
            # os.makedirs("output", exist_ok=True)
            # img.save("output/recon.png")
            # print("图片已保存到 output/recon.png")
            y_0 = H_funcs.forward(x_orig)
            y_0 = y_0 + sigma_0 * torch.randn_like(y_0)
            y_pinv = H_funcs.H_pinv(y_0).view(y_0.shape[0], config.data.channels, self.config.data.image_size, self.config.data.image_size)
            for i in range(len(y_0)):
                tvu.save_image(
                    inverse_data_transform(config, y_pinv[i]), os.path.join(self.args.image_folder, f"y0_{idx_so_far + i}.png")
                )
                tvu.save_image(
                    inverse_data_transform(config, x_orig[i]), os.path.join(self.args.image_folder, f"orig_{idx_so_far + i}.png")
                )
            # prepare timesteps
            model.set_timesteps(args.timesteps)
            # prepare latents
            x = model.prepare_latents(refimg = y_pinv)
            x = self.sample_image(x, model, H_funcs, y_0, sigma_0, lr=args.lr, N=args.N, optimize_iters=args.optimize_iters, vae_lr=args.vae_lr, w_prior=args.w_prior, noise_t=args.noise_t, lam=args.lam, renoise_t=args.renoise_t, eta_min=args.eta_min, ps_method=args.ps_method, stable=args.stable, last=False, prompt=prompt, classes=None)
            assert x.shape[0] == 1, "Only support batch size 1"
            x = inverse_data_transform(config, x)
            tvu.save_image(
                x, os.path.join(self.args.image_folder, f"recon_{idx_so_far}.png")
            )
            orig = inverse_data_transform(config, x_orig[0])
            mse = torch.mean((x.to(self.device) - orig) ** 2)
            psnr = 10 * torch.log10(1 / mse)
            if torch.isnan(psnr):
                pass
            else:
                avg_psnr += psnr
                print(x.shape, orig.shape)
                avg_ssim += ssim(x[0].numpy(), orig.cpu().numpy(), data_range=x.numpy().max() - x.numpy().min(), channel_axis=0)
                LPIPS = loss_fn_vgg(2*orig-1.0, 2*torch.tensor(x).to(torch.float32).cuda()-1.0)
                avg_lpips += LPIPS[0,0,0,0]
                avg_rmse += mse.sqrt()
            idx_so_far += y_0.shape[0]
            pbar.set_description("PSNR:{}, SSIM:{}, LPIPS:{}, RMSE:{}".format(avg_psnr / (idx_so_far - idx_init), avg_ssim / (idx_so_far - idx_init), avg_lpips / (idx_so_far - idx_init), avg_rmse / (idx_so_far - idx_init)))
        avg_psnr = avg_psnr / (idx_so_far - idx_init)
        avg_ssim = avg_ssim / (idx_so_far - idx_init)
        avg_lpips = avg_lpips / (idx_so_far - idx_init)
        print("Total Average PSNR: %.2f, Total Average SSIM: %.4f, Total Average LPIPS: %.4f" % (avg_psnr, avg_ssim, avg_lpips))
        print("Number of samples: %d" % (idx_so_far - idx_init))

    def sample_image(self, x, model, H_funcs, y_0, sigma_0, lr, N, optimize_iters=200, vae_lr=0.5, w_prior=0.15, noise_t=50, renoise_t=100, lam=1.0, eta_min=1e-5, ps_method='latent_dps', stable=False, last=True, prompt=None, classes=None):
        seq = model.timesteps
        # print('Sampling timesteps: ', seq)
        start = time.time()
        if self.args.algo == 'simple_edit':
            x = simple_edit(x, seq, model, self.alphas_cumprod, H_funcs, y_0, sigma_0, lr, N, prompt=prompt, classes=None)
        return x