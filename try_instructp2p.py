import PIL
from PIL import Image
import requests
import torch
from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler
from diffusers.pipelines.stable_diffusion import StableDiffusionPipelineOutput
from einops import rearrange
import numpy as np

def reproduce_pipeline(pipe, prompt, image, num_inference_steps=100, guidance_scale=7.5, 
                    image_guidance_scale=1.5, eta=0.0, negative_prompt=None, device='cuda'):
    do_classifier_free_guidance = guidance_scale > 1.0 and image_guidance_scale >= 1.0
    if image is None:
        raise ValueError("`image` input cannot be undefined.")

    # 1. Define call parameters
    if prompt is not None and isinstance(prompt, str):
        batch_size = 1
    elif prompt is not None and isinstance(prompt, list):
        batch_size = len(prompt)
    else:
        batch_size = prompt_embeds.shape[0]

    num_images_per_prompt = 1
    # 2. Encode input prompt
    prompt_embeds = pipe._encode_prompt(
        prompt,
        device,
        num_images_per_prompt=num_images_per_prompt,
        do_classifier_free_guidance=do_classifier_free_guidance,
        negative_prompt=negative_prompt,
        prompt_embeds=None,
        negative_prompt_embeds=None,
    )
    # 3. Preprocess image
    image = pipe.image_processor.preprocess(image)
    # print(image, image.max(), image.min(), image.shape)
    # 4. set timesteps
    pipe.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    # 5. Prepare Image latents
    image_latents = pipe.prepare_image_latents(
        image,
        batch_size,
        num_images_per_prompt,
        prompt_embeds.dtype,
        device,
        do_classifier_free_guidance,
    )

    height, width = image_latents.shape[-2:]
    height = height * pipe.vae_scale_factor
    width = width * pipe.vae_scale_factor

    # 6. Prepare latent variables
    num_channels_latents = pipe.vae.config.latent_channels
    latents = pipe.prepare_latents(
        batch_size * num_images_per_prompt,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        device,
        None,
        None,
    )

    # 7. Check that shapes of latents and image match the UNet channels
    num_channels_image = image_latents.shape[1]

    # 8. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
    extra_step_kwargs = pipe.prepare_extra_step_kwargs(None, eta)

    # 8.1 Add image embeds for IP-Adapter
    added_cond_kwargs = None

    # 9. Denoising loop
    num_warmup_steps = len(timesteps) - num_inference_steps * pipe.scheduler.order
    pipe._num_timesteps = len(timesteps)
    print(timesteps)
    alphas_cumprod = pipe.scheduler.alphas_cumprod
    print(alphas_cumprod)
    latents = latents * 0.0047**0.5
    with pipe.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            # Expand the latents if we are doing classifier free guidance.
            # The latents are expanded 3 times because for pix2pix the guidance\
            # is applied for both the text and the input image.
            t_next = timesteps[i+1] if i < len(timesteps) - 1 else torch.tensor(0.0)
            at = alphas_cumprod[round(t.item())]
            at_next = alphas_cumprod[round(t_next.item())] if i < len(timesteps) - 1 else torch.tensor(1.0)
            latent_model_input = torch.cat([latents] * 3) if do_classifier_free_guidance else latents

            # concat latents, image_latents in the channel dimension
            # scaled_latent_model_input = pipe.scheduler.scale_model_input(latent_model_input, t)
            # scaled_latent_model_input = torch.cat([scaled_latent_model_input, image_latents], dim=1)
            scaled_latent_model_input = latent_model_input
            scaled_latent_model_input = torch.cat([scaled_latent_model_input, image_latents], dim=1)

            # predict the noise residual
            noise_pred = pipe.unet(
                scaled_latent_model_input,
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
                    + guidance_scale * (noise_pred_text - noise_pred_image)
                    + image_guidance_scale * (noise_pred_image - noise_pred_uncond)
                )

            # compute the previous noisy sample x_t -> x_t-1
            _ = pipe.scheduler.step(noise_pred, t, latents, **extra_step_kwargs, return_dict=False)[0]
            x0_pred = (latents - (1-at).sqrt() * noise_pred) / at.sqrt()
            latents = at_next.sqrt() * x0_pred + (1 - at_next).sqrt() * noise_pred
            # latents = latents + noise_pred * ((1-at_next).sqrt()/at_next.sqrt() - (1-at).sqrt()/at.sqrt())
            # pipe.scheduler.step()
            # 1. compute predicted original sample (x_0) from sigma-scaled predicted noise
            latents = latents.detach().clone()
            progress_bar.update()
    if True:
        image = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
        has_nsfw_concept = None
    else:
        image = latents
        has_nsfw_concept = None

    if has_nsfw_concept is None:
        do_denormalize = [True] * image.shape[0]
    else:
        do_denormalize = [not has_nsfw for has_nsfw in has_nsfw_concept]

    # image = pipe.image_processor.postprocess(image.detach(), output_type='PIL', do_denormalize=do_denormalize)


    # Offload all models
    pipe.maybe_free_model_hooks()
    return StableDiffusionPipelineOutput(images=image, nsfw_content_detected=has_nsfw_concept)


def main():
    model_id = "timbrooks/instruct-pix2pix"
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained('/nas/datasets/zjw/pretrained/models--timbrooks--instruct-pix2pix/snapshots/31519b5cb02a7fd89b906d88731cd4d6a7bbf88d/', torch_dtype=torch.float16, safety_checker=None)
    pipe.to("cuda")
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    # url = "https://raw.githubusercontent.com/timothybrooks/instruct-pix2pix/main/imgs/example.jpg"
    # def download_image(url):
    #     image = PIL.Image.open(requests.get(url, stream=True).raw)
    #     image = PIL.ImageOps.exif_transpose(image)
    #     image = image.convert("RGB")
    #     return image
    # image = download_image(url)
    image = PIL.Image.open("/nas/datasets/zjw/Edit_inverse/Laion_512_100imgs/images/0000.png").convert("RGB")

    prompt = "keep the img as is, but improve its quality and make it more clear"
    # prompt = 'turn the red pants to green'
    # images = pipe(prompt, image=image, num_inference_steps=100, image_guidance_scale=1).images
    images = reproduce_pipeline(pipe, prompt, image, num_inference_steps=100, guidance_scale=7.5, 
                    image_guidance_scale=1.5, negative_prompt=None, device='cuda').images
    print(images.shape)
    image = rearrange(images[0], 'c h w -> h w c') / 2.0 + 0.5
    image = ((image.detach().cpu().numpy()) * 255).clip(0, 255).round().astype(np.uint8)
    image = Image.fromarray(image)

    image.save("output.jpg")

if __name__ == '__main__':
    main()