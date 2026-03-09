import os
import logging
import time
import glob
from typing import Any, Callable, Dict, List, Optional, Union
import time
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
from inverse_utils.denoising import resample, latent_dps, psld, stsl, ldir, vae, daps_latent, dcdp_latent, dmap_latent, sitcom_latent
import lpips

import torchvision.utils as tvu
from pipelines.ZImagePipeline import ZImagePipeline
from pipelines.transformer_z_image import ZImageTransformer2DModel
import copy


class Z_Image:
    def __init__(self, model_id: str="/nas/datasets/zjw/pretrained/models--Tongyi-MAI--Z-Image/snapshots/04cc4abb7c5069926f75c9bfde9ef43d49423021/", device: str="cuda", img_size: int=1024):
        self.device = device
        self.model_id = model_id
        self.img_size = img_size
        # -------------------------
        # Pipeline
        # -------------------------
        self.pipe = ZImagePipeline.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            safety_checker=None,
            local_files_only=True,
        ).to(device)
        origin_transformer = copy.deepcopy(self.pipe.transformer)
        self.pipe.transformer = ZImageTransformer2DModel().to(device).to(torch.bfloat16)
        print("Loading transformer weights...")
        self.pipe.transformer.load_state_dict(origin_transformer.state_dict())
        del origin_transformer
        self.pipe.transformer.gradient_checkpointing = True
        self.pipe.model.requires_grad_ = False
        self.pipe.vae.requires_grad_ = False
        self.height = self.width = self.img_size

    def prepare_basic_configs(self, img: torch.Tensor, num_inference_steps: int=50) -> None:
        self.num_channels_latents = self.pipe.transformer.in_channels
        self.width, self.height = img.shape[2], img.shape[3]
        latents = self.pipe.prepare_latents(
            1,
            self.num_channels_latents,
            img.shape[2],
            img.shape[3],
            torch.bfloat16,
            self.device,
            generator=None,
        )
        self.latent_c, self.latent_w, self.latent_h = latents.shape[1], latents.shape[2], latents.shape[3]
        image_seq_len = (latents.shape[2] // 2) * (latents.shape[3] // 2)
        # Prepare timesteps
        mu = self.calculate_shift(
            image_seq_len,
            self.pipe.scheduler.config.get("base_image_seq_len", 256),
            self.pipe.scheduler.config.get("max_image_seq_len", 4096),
            self.pipe.scheduler.config.get("base_shift", 0.5),
            self.pipe.scheduler.config.get("max_shift", 1.15),
        )
        self.pipe.scheduler.sigma_min = 0.0
        scheduler_kwargs = {"mu": mu}
        timesteps, num_inference_steps = self.retrieve_timesteps(
            self.pipe.scheduler,
            num_inference_steps,
            self.device,
            sigmas=None,
            **scheduler_kwargs,
        )
        self.timesteps = timesteps
        self.num_inference_steps = num_inference_steps

    # Copied from diffusers.pipelines.flux.pipeline_flux.calculate_shift
    def calculate_shift(
        self,
        image_seq_len: int,
        base_seq_len: int = 256,
        max_seq_len: int = 4096,
        base_shift: float = 0.5,
        max_shift: float = 1.15,
    ):
        m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
        b = base_shift - m * base_seq_len
        mu = image_seq_len * m + b
        return mu

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
    def retrieve_timesteps(
        self, 
        scheduler,
        num_inference_steps: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        timesteps: Optional[List[int]] = None,
        sigmas: Optional[List[float]] = None,
        **kwargs,
    ):
        r"""
        Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
        custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

        Args:
            scheduler (`SchedulerMixin`):
                The scheduler to get timesteps from.
            num_inference_steps (`int`):
                The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
                must be `None`.
            device (`str` or `torch.device`, *optional*):
                The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
            timesteps (`List[int]`, *optional*):
                Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
                `num_inference_steps` and `sigmas` must be `None`.
            sigmas (`List[float]`, *optional*):
                Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
                `num_inference_steps` and `timesteps` must be `None`.

        Returns:
            `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
            second element is the number of inference steps.
        """
        if timesteps is not None and sigmas is not None:
            raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
        if timesteps is not None:
            accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
            if not accepts_timesteps:
                raise ValueError(
                    f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                    f" timestep schedules. Please check whether you are using the correct scheduler."
                )
            scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
            timesteps = scheduler.timesteps
            num_inference_steps = len(timesteps)
        elif sigmas is not None:
            accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
            if not accept_sigmas:
                raise ValueError(
                    f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                    f" sigmas schedules. Please check whether you are using the correct scheduler."
                )
            scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
            timesteps = scheduler.timesteps
            num_inference_steps = len(timesteps)
        else:
            scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
            timesteps = scheduler.timesteps
        return timesteps, num_inference_steps

    @torch.autocast("cuda", dtype=torch.bfloat16)
    def apply_model(self, z_t: torch.Tensor, n: int, prompt: str, negative_prompt: str="", cfg: int=1.5):
        assert n < self.num_inference_steps, "n must be less than the total number of inference steps"
        timestep = self.timesteps[n]
        next_timestep = self.timesteps[n+1] if n < len(self.timesteps) - 1 else torch.tensor(0).to(timestep.device)
        timestep = (1000 - timestep.expand(z_t.shape[0])) / 1000
        next_timestep = (1000 - next_timestep.expand(z_t.shape[0])) / 1000
        actual_batch_size = z_t.shape[0]
        (
            prompt_embeds,
            negative_prompt_embeds,
        ) = self.pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=True,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            device=self.device,
            max_sequence_length=512,
        )
        apply_cfg = cfg > 1.0
        current_guidance_scale = cfg - 1.0
        if apply_cfg:
            latents_typed = z_t.to(self.pipe.transformer.dtype)
            latent_model_input = latents_typed.repeat(2, 1, 1, 1)
            prompt_embeds_model_input = prompt_embeds + negative_prompt_embeds
            timestep_model_input = timestep.repeat(2)
        else:
            latent_model_input = z_t.to(self.pipe.transformer.dtype)
            prompt_embeds_model_input = prompt_embeds
            timestep_model_input = timestep
        latent_model_input = latent_model_input.unsqueeze(2)
        latent_model_input_list = list(latent_model_input.unbind(dim=0))
        model_out_list = self.pipe.transformer(
            latent_model_input_list, timestep_model_input, prompt_embeds_model_input, return_dict=False)[0]
        if apply_cfg:
            # Perform CFG
            pos_out = model_out_list[:actual_batch_size]
            neg_out = model_out_list[actual_batch_size:]
            noise_pred = []
            for j in range(actual_batch_size):
                pos = pos_out[j].float()
                neg = neg_out[j].float()
                pred = pos + current_guidance_scale * (pos - neg)
                noise_pred.append(pred)
            noise_pred = torch.stack(noise_pred, dim=0)
        else:
            noise_pred = torch.stack([t.float() for t in model_out_list], dim=0)
        noise_pred = noise_pred.squeeze(2)
        return noise_pred, timestep, next_timestep

    @torch.autocast("cuda", dtype=torch.bfloat16)
    def apply_model_ddim_inversion(self, z_t: torch.Tensor, n: int, prompt: str, negative_prompt: str="", cfg: int=1.0):
        assert n < self.num_inference_steps, "n must be less than the total number of inference steps"
        timestep = self.timesteps[n]
        next_timestep = self.timesteps[n-1] if n > 0 else torch.tensor(1000.0).to(timestep.device)
        timestep = (1000 - timestep.expand(z_t.shape[0])) / 1000
        next_timestep = (1000 - next_timestep.expand(z_t.shape[0])) / 1000
        actual_batch_size = z_t.shape[0]
        (
            prompt_embeds,
            negative_prompt_embeds,
        ) = self.pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=True,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            device=self.device,
            max_sequence_length=512,
        )
        apply_cfg = cfg > 1.0
        current_guidance_scale = cfg - 1.0
        if apply_cfg:
            latents_typed = z_t.to(self.pipe.transformer.dtype)
            latent_model_input = latents_typed.repeat(2, 1, 1, 1)
            prompt_embeds_model_input = prompt_embeds + negative_prompt_embeds
            timestep_model_input = timestep.repeat(2)
        else:
            latent_model_input = z_t.to(self.pipe.transformer.dtype)
            prompt_embeds_model_input = prompt_embeds
            timestep_model_input = timestep
        latent_model_input = latent_model_input.unsqueeze(2)
        latent_model_input_list = list(latent_model_input.unbind(dim=0))
        model_out_list = self.pipe.transformer(
            latent_model_input_list, timestep_model_input, prompt_embeds_model_input, return_dict=False)[0]
        if apply_cfg:
            # Perform CFG
            pos_out = model_out_list[:actual_batch_size]
            neg_out = model_out_list[actual_batch_size:]
            noise_pred = []
            for j in range(actual_batch_size):
                pos = pos_out[j].float()
                neg = neg_out[j].float()
                pred = pos + current_guidance_scale * (pos - neg)
                noise_pred.append(pred)
            noise_pred = torch.stack(noise_pred, dim=0)
        else:
            noise_pred = torch.stack([t.float() for t in model_out_list], dim=0)
        noise_pred = noise_pred.squeeze(2)
        return noise_pred, timestep, next_timestep

    @staticmethod
    def get_minimal_timestep(self, z_t: torch.tensor) -> torch.Tensor:
        minimal_timestep = self.timesteps[-1]
        minimal_timestep = (1000 - minimal_timestep.expand(z_t.shape[0])) / 1000
        return minimal_timestep

    @torch.autocast("cuda", dtype=torch.bfloat16)
    def encode_first_stage(self, x):
        # latent = self.pipe.vae.encode(x).latent_dist.sample() # TODO: not sure
        latent = (self.pipe.vae.encode(x).latent_dist.sample() - self.pipe.vae.config.shift_factor) * self.pipe.vae.config.scaling_factor
        return latent
    
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def decode_first_stage(self, z):
        z = z.to(self.pipe.vae.dtype)
        z = (z / self.pipe.vae.config.scaling_factor) + self.pipe.vae.config.shift_factor
        recon_img = self.pipe.vae.decode(z, return_dict=False)[0]
        return recon_img


class Diffusion(object):
    def __init__(self, args: argparse.Namespace, config: dict, device: torch.device=None):
        self.args = args
        self.config = config
        self.config.data.image_size = 1024  # for LAION
        if device is None:
            device = (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        self.device = device

    def sample(self):
        model = Z_Image(model_id="/nas/datasets/zjw/pretrained/models--Tongyi-MAI--Z-Image/snapshots/04cc4abb7c5069926f75c9bfde9ef43d49423021/", device="cuda", img_size=self.config.data.image_size)
        self.sample_sequence(model)

    def sample_sequence(self, model: Z_Image):
        args, config = self.args, self.config
        from datasets.laion import LAION
        test_dataset = LAION(data_root="/nas/datasets/zjw/Edit_inverse/Laion_1k_100imgs")
        device_count = torch.cuda.device_count()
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
        if 'sr' in deg or 'inp' in deg or 'deblur_gauss' in deg:
            args.sigma_0 = 2 * args.sigma_0 #to account for scaling to [-1,1]
        sigma_0 = args.sigma_0
        print(f'Start from {args.subset_start}')
        idx_init = args.subset_start
        idx_so_far = args.subset_start
        avg_psnr = 0.0
        avg_ssim = 0.0
        avg_lpips = 0.0
        avg_rmse = 0.0
        pbar = tqdm.tqdm(val_loader)
        loss_fn_vgg = lpips.LPIPS(net='vgg').cuda()
        with torch.no_grad():
            for batch in pbar:
                x_orig = batch['image']
                prompt = batch['caption']
                x_orig = x_orig.to(self.device)
                x_orig = data_transform(self.config, x_orig)
                # # Debug
                latent = model.encode_first_stage(x_orig)
                recon = model.decode_first_stage(latent)
                recon = recon.detach().cpu()
                # 取第一个样本
                img_tensor = recon[0]
                # 将 [-1,1] -> [0,1]
                img_tensor = (img_tensor + 1.0) / 2.0
                img_tensor = torch.clamp(img_tensor, 0.0, 1.0)
                # 转成 PIL.Image
                to_pil = T.ToPILImage()
                img = to_pil(img_tensor.to(torch.float32).cpu())
                # 保存
                os.makedirs("output", exist_ok=True)
                img.save("output/recon.png")
                print("图片已保存到 output/recon.png")
                y_0 = H_funcs.forward(x_orig)
                y_0 = y_0 + sigma_0 * torch.randn_like(y_0)
                y_pinv = H_funcs.H_pinv(y_0).view(y_0.shape[0], config.data.channels, self.config.data.image_size, self.config.data.image_size)
                tvu.save_image(
                    inverse_data_transform(config, y_pinv[0]), os.path.join(self.args.image_folder, f"y0_{idx_so_far}.png")
                )
                tvu.save_image(
                    inverse_data_transform(config, x_orig[0]), os.path.join(self.args.image_folder, f"orig_{idx_so_far}.png")
                )
                ##Begin DDIM
                x = torch.randn_like(x_orig, device=self.device)
                with torch.no_grad():
                    x = self.sample_image(x, model, H_funcs, y_0, sigma_0, lr=args.lr, N=args.N, optimize_iters=args.optimize_iters, vae_lr=args.vae_lr, w_prior=args.w_prior, noise_t=args.noise_t, lam=args.lam, renoise_t=args.renoise_t, eta_min=args.eta_min, ps_method=args.ps_method, stable=args.stable, last=True, prompt=prompt, classes=None)
                assert x.shape[0] == 1, "Batch size must be 1 for saving images"
                x = x[0]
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
                    avg_ssim += ssim(x.numpy(), orig.cpu().numpy(), data_range=x.numpy().max() - x.numpy().min(), channel_axis=0)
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
        # prepare basic configs for z_image
        model.prepare_basic_configs(x, num_inference_steps=self.args.timesteps)
        seq = range(0, self.args.timesteps)
        start = time.time()
        if self.args.algo == 'resample':
            x = resample(x, seq, model, H_funcs, y_0, sigma_0, lr, N, prompt=prompt)
        elif self.args.algo == 'latent_dps':
            x = latent_dps(x, seq, model, H_funcs, y_0, sigma_0, lr, N, prompt=prompt, classes=classes)
        elif self.args.algo == 'psld':
            x = psld(x, seq, model, H_funcs, y_0, sigma_0, lr, lam, N, prompt=prompt, classes=classes)
        elif self.args.algo == 'stsl':
            x = stsl(x, seq, model, H_funcs, y_0, sigma_0, lr, N, stepsize=lam, prompt=prompt, classes=classes)
        elif self.args.algo == 'ldir':
            x = ldir(x, seq, model, H_funcs, y_0, sigma_0, lr, N, prompt=prompt, classes=classes)
        elif self.args.algo == 'daps':
            x = daps_latent(x, seq, model, H_funcs, y_0, sigma_0, lr, N, prompt=prompt, classes=classes)
        elif self.args.algo == 'dcdp':
            skip = 400 // self.args.timesteps
            seq = range(0, 400, skip)
            x = dcdp_latent(x, seq, model, H_funcs, y_0, sigma_0, lr, N, optimize_iters=optimize_iters, prompt=prompt, classes=classes)
        elif self.args.algo == 'dmap':
            x = dmap_latent(x, seq, model, H_funcs, y_0, sigma_0, lr, N, prompt=prompt, classes=classes)
        elif self.args.algo == 'sitcom':
            x = sitcom_latent(x, seq, model, H_funcs, y_0, sigma_0, lr, N, optimize_iters=optimize_iters, prompt=prompt, classes=classes)
        elif self.args.algo == 'vae' or 'vae' in self.args.algo:
            x = vae(x, seq, model, H_funcs, y_0, sigma_0, lr, N, optimize_iters=optimize_iters, vae_lr=vae_lr, w_prior=w_prior, noise_t=noise_t, renoise_t=renoise_t, lam=lam, ps_method=ps_method, eta_min=eta_min, stable=stable, prompt=prompt, classes=classes)
        if last:
            x = x[0][-1].to(torch.float32)
        else:
            xs, x0_preds = x
            xs = [x_i.to(torch.float32) for x_i in xs]
            x0_preds = [x0_pred.to(torch.float32) for x0_pred in x0_preds]
            x = (xs, x0_preds)
        end = time.time()
        return x