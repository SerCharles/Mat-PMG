# Copyright 2023 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
import warnings
from typing import Callable, List, Optional, Union

import PIL
import torch
import torchvision.transforms.functional as TF
from packaging import version
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer, Dinov2Config, Dinov2Model

from diffusers.configuration_utils import FrozenDict
from diffusers.image_processor import VaeImageProcessor
from diffusers.models import AutoencoderKL, UNet2DConditionModel
from diffusers.schedulers import KarrasDiffusionSchedulers
from diffusers.utils import deprecate, logging
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.pipelines.stable_diffusion import StableDiffusionPipelineOutput
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from einops import rearrange, repeat

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class IDArbDiffusionPipeline(DiffusionPipeline):
    r"""
    Pipeline to generate image variations from an input image using Stable Diffusion.

    This model inherits from [`DiffusionPipeline`]. Check the superclass documentation for the generic methods
    implemented for all pipelines (downloading, saving, running on a particular device, etc.).

    Args:
        vae ([`AutoencoderKL`]):
            Variational Auto-Encoder (VAE) model to encode and decode images to and from latent representations.
        image_encoder ([`~transformers.CLIPVisionModelWithProjection`]):
            Frozen CLIP image-encoder ([clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14)).
        text_encoder ([`~transformers.CLIPTextModel`]):
            Frozen text-encoder ([clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14)).
        tokenizer ([`~transformers.CLIPTokenizer`]):
            A `CLIPTokenizer` to tokenize text.
        unet ([`UNet2DConditionModel`]):
            A `UNet2DConditionModel` to denoise the encoded image latents.
        scheduler ([`SchedulerMixin`]):
            A scheduler to be used in combination with `unet` to denoise the encoded image latents. Can be one of
            [`DDIMScheduler`], [`LMSDiscreteScheduler`], or [`PNDMScheduler`].
        safety_checker ([`StableDiffusionSafetyChecker`]):
            Classification module that estimates whether generated images could be considered offensive or harmful.
            Please refer to the [model card](https://huggingface.co/runwayml/stable-diffusion-v1-5) for more details
            about a model's potential harms.
        feature_extractor ([`~transformers.CLIPImageProcessor`]):
            A `CLIPImageProcessor` to extract features from generated images; used as inputs to the `safety_checker`.
    """
    # TODO: feature_extractor is required to encode images (if they are in PIL format),
    # we should give a descriptive message if the pipeline doesn't have one.
    _optional_components = ["safety_checker"]

    def __init__(
        self,
        vae: AutoencoderKL,
        text_encoder: CLIPTextModel,
        tokenizer: CLIPTokenizer,
        unet: UNet2DConditionModel,
        scheduler: KarrasDiffusionSchedulers,
        safety_checker: StableDiffusionSafetyChecker,
        feature_extractor: CLIPImageProcessor,
        requires_safety_checker: bool = True,
        camera_embedding_type: str = 'e_de_da_sincos',
        num_domains: int = 3,
        additional_configs = None,
        dino_model = None
    ):
        super().__init__()

        
        if safety_checker is None and requires_safety_checker:
            logger.warn(
                f"You have disabled the safety checker for {self.__class__} by passing `safety_checker=None`. Ensure"
                " that you abide to the conditions of the Stable Diffusion license and do not expose unfiltered"
                " results in services or applications open to the public. Both the diffusers team and Hugging Face"
                " strongly recommend to keep the safety filter enabled in all public facing circumstances, disabling"
                " it only for use-cases that involve analyzing network behavior or auditing its results. For more"
                " information, please have a look at https://github.com/huggingface/diffusers/pull/254 ."
            )

        if safety_checker is not None and feature_extractor is None:
            raise ValueError(
                "Make sure to define a feature extractor when loading {self.__class__} if you want to use the safety"
                " checker. If you do not want to use the safety checker, you can pass `'safety_checker=None'` instead."
            )

        is_unet_version_less_0_9_0 = hasattr(unet.config, "_diffusers_version") and version.parse(
            version.parse(unet.config._diffusers_version).base_version
        ) < version.parse("0.9.0.dev0")
        is_unet_sample_size_less_64 = hasattr(unet.config, "sample_size") and unet.config.sample_size < 64
        if is_unet_version_less_0_9_0 and is_unet_sample_size_less_64:
            deprecation_message = (
                "The configuration file of the unet has set the default `sample_size` to smaller than"
                " 64 which seems highly unlikely .If you're checkpoint is a fine-tuned version of any of the"
                " following: \n- CompVis/stable-diffusion-v1-4 \n- CompVis/stable-diffusion-v1-3 \n-"
                " CompVis/stable-diffusion-v1-2 \n- CompVis/stable-diffusion-v1-1 \n- runwayml/stable-diffusion-v1-5"
                " \n- runwayml/stable-diffusion-inpainting \n you should change 'sample_size' to 64 in the"
                " configuration file. Please make sure to update the config accordingly as leaving `sample_size=32`"
                " in the config might lead to incorrect results in future versions. If you have downloaded this"
                " checkpoint from the Hugging Face Hub, it would be very nice if you could open a Pull request for"
                " the `unet/config.json` file"
            )
            deprecate("sample_size<64", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(unet.config)
            new_config["sample_size"] = 64
            unet._internal_dict = FrozenDict(new_config)

        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            safety_checker=safety_checker,
            feature_extractor=feature_extractor,
            dino_model=dino_model
        )
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor)
        self.register_to_config(requires_safety_checker=requires_safety_checker)

        self.camera_embedding_type: str = camera_embedding_type
        self.num_domains: int = num_domains

        self.text_embeddings_dict = self.prepare_text_embeddings()
        #self.dino_model = dino_model
        self.cfg = additional_configs


    def _encode_image(self, image_pil, device, num_images_per_prompt, do_classifier_free_guidance, Nd):
        dtype = self.vae.dtype

        image_pt = self.feature_extractor(images=image_pil, return_tensors="pt").pixel_values
        image_pt = image_pt.to(device=device, dtype=dtype)

        image_pt = torch.stack([TF.to_tensor(img) for img in image_pil], dim=0).to(device).to(dtype)
        image_pt = image_pt * 2.0 - 1.0
        image_latents = self.vae.encode(image_pt).latent_dist.mode() * self.vae.config.scaling_factor
  
        image_latents = image_latents.repeat(num_images_per_prompt, 1, 1, 1)
        image_latents = image_latents.repeat_interleave(Nd, dim=0)

        if do_classifier_free_guidance:
            image_latents = torch.cat([torch.zeros_like(image_latents), image_latents])

        return image_latents




    def expand_nd(self, data, nd):
        if data is None:
            return None
        data = data.unsqueeze(1)
        repeat_dim = [1] * len(data.shape)
        repeat_dim[1] = nd
        data = data.repeat(repeat_dim)
        data = data.flatten(0, 1)
        return data

    def encode_text_prompts(self, tokenizer, text_encoder, text_prompts, B, Nv, device, dtype):
        '''
        一切text prompt的编码
        如果输入的是part-wise编码，那么是B*Nv*K，是长度为K的数组
        如果是整体编码，那么是B*Nv,是单一list
        '''
        if text_prompts is None:
            return None
        
        hidden_states = []
        for idx_b in range(B):
            for idx_v in range(Nv):
                desc_list = text_prompts[idx_b][idx_v] #K
                if not isinstance(desc_list, list):
                    desc_list = [desc_list]
                assert len(desc_list) > 0
                with torch.no_grad():
                    desc_tokens = tokenizer(desc_list, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids
                    desc_tokens = desc_tokens.to(device)
                    desc_hidden_states = text_encoder(desc_tokens, return_dict=False)[0] #K * 77 * 1024
                    hidden_states.append(desc_hidden_states)
        hidden_states = torch.stack(hidden_states, dim=0).to(dtype) #(N * V, K, 77, 1024)
        return hidden_states 

    def dinov2_encode_images(self, dino_model, images, masks, B, Nv, device, dtype):
        #images: B * Nv * 3 * H * W
        #masks: B * Nv * 1 * H * W
        if images is None or masks is None or dino_model is None: 
            return None
        images = images.flatten(0, 1) #(B * Nv) * 3 * H * W
        masks = masks.flatten(2, 4).flatten(0, 1) == 0 #(B * Nv), (H * W)
        images = images.to(dtype).to(device)
        features = dino_model(images).last_hidden_state[:,1:,:] #(B * Nv) * (H * W) * C
        for j in range(B * Nv):
            features[j, masks[j], :] = 0 
        features = features.to(device).to(dtype)
        return features #(B * Nv) * (H * W) * C

    def get_part_dino_features(self, dino_features, part_masks, dtype):
        #dino_features: #(B * Nv) * (32 * 32) * C 
        #part_masks: #(B * Nv) * K * (32 * 32)
        if dino_features is None or part_masks is None:
            return None
        K = part_masks.shape[1]
        part_dino_features = []
        for i in range(K): 
            part_feature = dino_features * part_masks[:, i, :, None] 
            part_dino_features.append(part_feature.unsqueeze(1))
        part_dino_features = torch.cat(part_dino_features, dim=1) #(B * Nv) * K * (32 * 32) * C
        part_dino_features = part_dino_features.to(dtype)
        return part_dino_features


    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.run_safety_checker
    def run_safety_checker(self, image, device, dtype):
        if self.safety_checker is None:
            has_nsfw_concept = None
        else:
            if torch.is_tensor(image):
                feature_extractor_input = self.image_processor.postprocess(image, output_type="pil")
            else:
                feature_extractor_input = self.image_processor.numpy_to_pil(image)
            safety_checker_input = self.feature_extractor(feature_extractor_input, return_tensors="pt").to(device)
            image, has_nsfw_concept = self.safety_checker(
                images=image, clip_input=safety_checker_input.pixel_values.to(dtype)
            )
        return image, has_nsfw_concept

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.decode_latents
    def decode_latents(self, latents):
        warnings.warn(
            "The decode_latents method is deprecated and will be removed in a future version. Please"
            " use VaeImageProcessor instead",
            FutureWarning,
        )
        latents = 1 / self.vae.config.scaling_factor * latents
        image = self.vae.decode(latents, return_dict=False)[0]
        image = (image / 2 + 0.5).clamp(0, 1)
        # we always cast to float32 as this does not cause significant overhead and is compatible with bfloat16
        image = image.cpu().permute(0, 2, 3, 1).float().numpy()
        return image

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.prepare_extra_step_kwargs
    def prepare_extra_step_kwargs(self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta corresponds to η in DDIM paper: https://arxiv.org/abs/2010.02502
        # and should be between [0, 1]

        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())
        extra_step_kwargs = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator
        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    def check_inputs(self, image, height, width, callback_steps):
        if (
            not isinstance(image, torch.Tensor)
            and not isinstance(image, PIL.Image.Image)
            and not isinstance(image, list)
        ):
            raise ValueError(
                "`image` has to be of type `torch.FloatTensor` or `PIL.Image.Image` or `List[PIL.Image.Image]` but is"
                f" {type(image)}"
            )

        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        if (callback_steps is None) or (
            callback_steps is not None and (not isinstance(callback_steps, int) or callback_steps <= 0)
        ):
            raise ValueError(
                f"`callback_steps` has to be a positive integer but is {callback_steps} of type"
                f" {type(callback_steps)}."
            )

    # Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.StableDiffusionPipeline.prepare_latents
    def prepare_latents(self, batch_size, num_channels_latents, height, width, dtype, device, generator, latents=None):
        shape = (batch_size, num_channels_latents, height // self.vae_scale_factor, width // self.vae_scale_factor)
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device)

        # scale the initial noise by the standard deviation required by the scheduler
        latents = latents * self.scheduler.init_noise_sigma
        return latents

    @torch.no_grad()
    def prepare_text_embeddings(self):
        task_prompts = ['albedo', 'normal', 'metallic and roughness', 'metallic', 'roughness', 'llm annotated metallic and roughness']
        input_ids = self.tokenizer(task_prompts, max_length=self.tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids
        input_ids = input_ids.to(self.text_encoder.device)
        text_embeddings_dict = self.text_encoder(input_ids, return_dict=False)[0]
        return text_embeddings_dict
    
    def to(self, *args, **kwargs):
        self.text_embeddings_dict = self.text_embeddings_dict.to(*args, **kwargs)
        super().to(*args, **kwargs)

    @torch.no_grad()
    def __call__(
        self,
        image: Union[List[PIL.Image.Image], torch.FloatTensor],
        task_ids: torch.LongTensor,
        num_views: int = 1,
        cam_pose: Optional[torch.FloatTensor] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        num_images_per_prompt: Optional[int] = 1,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.FloatTensor] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: int = 1,
        normal_cond: Optional[Union[List[PIL.Image.Image], torch.FloatTensor]] = None,
        additional_data: Optional[dict] = None,
    ):
        r"""
        The call function to the pipeline for generation.

        Args:
            image (`PIL.Image.Image` or `List[PIL.Image.Image]` or `torch.FloatTensor`):
                Image or images to guide image generation. If you provide a tensor, it needs to be compatible with
                [`CLIPImageProcessor`](https://huggingface.co/lambdalabs/sd-image-variations-diffusers/blob/main/feature_extractor/preprocessor_config.json).
            height (`int`, *optional*, defaults to `self.unet.config.sample_size * self.vae_scale_factor`):
                The height in pixels of the generated image.
            width (`int`, *optional*, defaults to `self.unet.config.sample_size * self.vae_scale_factor`):
                The width in pixels of the generated image.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference. This parameter is modulated by `strength`.
            guidance_scale (`float`, *optional*, defaults to 7.5):
                A higher guidance scale value encourages the model to generate images closely linked to the text
                `prompt` at the expense of lower image quality. Guidance scale is enabled when `guidance_scale > 1`.
            num_images_per_prompt (`int`, *optional*, defaults to 1):
                The number of images to generate per prompt.
            eta (`float`, *optional*, defaults to 0.0):
                Corresponds to parameter eta (η) from the [DDIM](https://arxiv.org/abs/2010.02502) paper. Only applies
                to the [`~schedulers.DDIMScheduler`], and is ignored in other schedulers.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            latents (`torch.FloatTensor`, *optional*):
                Pre-generated noisy latents sampled from a Gaussian distribution, to be used as inputs for image
                generation. Can be used to tweak the same generation with different prompts. If not provided, a latents
                tensor is generated by sampling using the supplied random `generator`.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] instead of a
                plain tuple.
            callback (`Callable`, *optional*):
                A function that calls every `callback_steps` steps during inference. The function is called with the
                following arguments: `callback(step: int, timestep: int, latents: torch.FloatTensor)`.
            callback_steps (`int`, *optional*, defaults to 1):
                The frequency at which the `callback` function is called. If not specified, the callback is called at
                every step.

        Returns:
            [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] is returned,
                otherwise a `tuple` is returned where the first element is a list with the generated images and the
                second element is a list of `bool`s indicating whether the corresponding generated image contains
                "not-safe-for-work" (nsfw) content.

        Examples:

        ```py
        from diffusers import StableDiffusionImageVariationPipeline
        from PIL import Image
        from io import BytesIO
        import requests

        pipe = StableDiffusionImageVariationPipeline.from_pretrained(
            "lambdalabs/sd-image-variations-diffusers", revision="v2.0"
        )
        pipe = pipe.to("cuda")

        url = "https://lh3.googleusercontent.com/y-iFOHfLTwkuQSUegpwDdgKmOjRSTvPxat63dQLB25xkTs4lhIbRUFeNBWZzYf370g=s1200"

        response = requests.get(url)
        image = Image.open(BytesIO(response.content)).convert("RGB")

        out = pipe(image, num_images_per_prompt=3, guidance_scale=15)
        out["images"][0].save("result.jpg")
        ```
        """
        # 0. Default height and width to unet
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(image, height, width, callback_steps)
        if num_images_per_prompt > 1:
            raise NotImplementedError("num_images_per_prompt > 1 is not supported yet.")

        # 2. Define call parameters
        if isinstance(image, list):
            batch_size = len(image)
        elif isinstance(image, torch.Tensor):
            batch_size = image.shape[0]
            # assert batch_size >= self.num_views and batch_size % self.num_views == 0
        elif isinstance(image, PIL.Image.Image):
            raise NotImplementedError
            image = [image]*self.num_views*2
            batch_size = self.num_views*2
    
        device = self._execution_device
        dtype = self.vae.dtype
        # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
        # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
        # corresponds to doing no classifier free guidance.
        do_classifier_free_guidance = guidance_scale != 1.0

        # 3. Encode input image and llm mr
        Nd = self.num_domains
        if isinstance(image, list):
            image_pil = image
        elif isinstance(image, torch.Tensor):
            image_pil = [TF.to_pil_image(image[i]) for i in range(image.shape[0])]
        image_latents = self._encode_image(image_pil, device, num_images_per_prompt, do_classifier_free_guidance, Nd)
        
        #读取llm标注相关的数据
        llm_total_hidden_states = None 
        llm_feature_hidden_states = None 
        llm_color_hidden_states = None 
        llm_mr_hidden_states = None 
        llm_part_hidden_states = None
        llm_part_masks = None
        dino_feature_total = None 
        llm_mrs_stack = None 
        small_mrs_stack = None
        mask_maps = None
        batch = additional_data
        if self.cfg is not None and batch is not None: 
            #imgs_in, imgs_out, task_ids, cam_pose = batch['imgs_in'], batch['imgs_out'], batch['task_ids'], batch['pose']
            img_masks_pooled = batch['llm_mask_pooled']
            B, Nv = img_masks_pooled.shape[:2]
            #imgs_out = batch['imgs_out']
            #B, Nv, Nd = imgs_out.shape[:3] # batch_size, num_views, num_domains
            
            llm_total_descs = batch['total_descs'] #(N, V, 77, 1024)
            llm_feature_descs = batch['feature_descs']  #(N, V, K, 77, 1024)
            llm_color_descs = batch['color_descs'] #(N, V, K, 77, 1024)
            llm_mr_descs = batch['mr_descs'] #(N, V, K, 77, 1024) 
            llm_part_descs = batch['part_descs'] #(N, V, K, 77, 1024)
            llm_part_masks = batch['llm_part_masks_pooled'] #(N, V, K, 1, H // 8, W // 8) 
            llm_mrs = batch['llm_mr']
            dino_images = batch['dino_images']
            
            llm_mrs = batch['llm_mr']
            llm_mrs_mask = batch['llm_mask']
            small_mrs = batch['small_mr']
            small_mrs_mask = batch['small_mr_mask']
            mask_label_map = batch['mask_label_maps']

            #特征处理           
            if self.cfg['use_text_prompt'] and llm_total_descs is not None:
                llm_total_hidden_states = self.encode_text_prompts(self.tokenizer, self.text_encoder, llm_total_descs, B, Nv, device, dtype)
                llm_total_hidden_states = llm_total_hidden_states.repeat(1, Nd, 1, 1)
                llm_total_hidden_states = llm_total_hidden_states.flatten(0, 1).to(dtype).to(device) #(B * Nv * Nd) * 77 * 1024
            if self.cfg['use_part_prompt'] and llm_feature_descs is not None:
                llm_feature_hidden_states = self.encode_text_prompts(self.tokenizer, self.text_encoder, llm_feature_descs, B, Nv, device, dtype).to(dtype).to(device)
            if self.cfg['use_part_color'] and llm_color_descs is not None:
                llm_color_hidden_states = self.encode_text_prompts(self.tokenizer, self.text_encoder, llm_color_descs, B, Nv, device, dtype).to(dtype).to(device)
            if self.cfg['use_part_mr'] and llm_mr_descs is not None:
                llm_mr_hidden_states = self.encode_text_prompts(self.tokenizer, self.text_encoder, llm_mr_descs, B, Nv, device, dtype)
            if self.cfg['use_part_all'] and llm_part_descs is not None:
                llm_part_hidden_states = self.encode_text_prompts(self.tokenizer, self.text_encoder, llm_part_descs, B, Nv, device, dtype).to(dtype).to(device)
            if self.cfg['use_part_prompt'] or self.cfg['use_part_color'] or self.cfg['use_part_mr'] or self.cfg['use_inject_image_feature'] or self.cfg['use_part_all']: 
                if not llm_part_masks is None:
                    llm_part_masks = llm_part_masks.flatten(0, 1) #(N * V, K, 32, 32)
                    llm_part_masks = llm_part_masks.view(llm_part_masks.shape[0], llm_part_masks.shape[1], -1) #(N * V, K, 1024)
                    llm_part_masks = llm_part_masks.to(dtype).to(device) #(N * V, K, 1024)
            if self.cfg['use_image_feature'] or self.cfg['use_inject_image_feature']: 
                if not dino_images is None:
                    dino_feature_total = self.dinov2_encode_images(self.dino_model, dino_images, img_masks_pooled, B, Nv, device, dtype).to(dtype).to(device)
                    if self.cfg['use_inject_image_feature']: 
                        dino_feature_part = self.get_part_dino_features(dino_feature_total, llm_part_masks, dtype).to(dtype).to(device)
                    
            if self.cfg['use_image_feature'] or self.cfg['use_inject_image_feature']:
                if not dino_images is None:
                    dino_feature_total = self.dinov2_encode_images(self.dino_model, dino_images, img_masks_pooled, B, Nv, device, dtype)
                    dino_feature_total = dino_feature_total.permute(0, 2, 1).to(dtype).to(device) #(B * Nv) * 768 * 1024

            if self.cfg['use_llm_mr']: 
                if not llm_mrs is None and not llm_mrs_mask is None:
                    llm_mrs_stack = torch.cat([llm_mrs, llm_mrs_mask], dim=2) #(N, V, 4, H, W)
                    llm_mrs_stack  = llm_mrs_stack.flatten(0, 1).to(dtype).to(device) #(B * Nv) * 3 * H * W
            if self.cfg['use_small_mr']:
                if not small_mrs is None and not small_mrs_mask is None:
                    small_mrs_stack = torch.cat([small_mrs, small_mrs_mask], dim=2) #(N, V, 4, h, w)
                    small_mrs_stack = small_mrs_stack.flatten(0, 1).to(dtype).to(device) #(B * Nv) * 3 * h * w
            if self.cfg['use_mask_map']:
                if not mask_label_map is None:
                    mask_maps = mask_label_map.flatten(0, 1).to(dtype).to(device) #(B * Nv) * 1 * H * W

            llm_feature_hidden_states = self.expand_nd(llm_feature_hidden_states, Nd)
            llm_color_hidden_states = self.expand_nd(llm_color_hidden_states, Nd)
            llm_mr_hidden_states = self.expand_nd(llm_mr_hidden_states, Nd)
            llm_part_hidden_states = self.expand_nd(llm_part_hidden_states, Nd)
            llm_part_masks = self.expand_nd(llm_part_masks, Nd)
            dino_feature_total = self.expand_nd(dino_feature_total, Nd)
            llm_mrs_stack = self.expand_nd(llm_mrs_stack, Nd)
            small_mrs_stack = self.expand_nd(small_mrs_stack, Nd)
            mask_maps = self.expand_nd(mask_maps, Nd)
            
            additional_data = {
                'llm_total_hidden_states': llm_total_hidden_states, #(B * Nv * Nd) * 77 * 1024
                'llm_feature_hidden_states': llm_feature_hidden_states, #(B * Nv * Nd) * K * 77 * 1024
                'llm_color_hidden_states': llm_color_hidden_states, #(B * Nv * Nd) * K * 77 * 1024
                'llm_mr_hidden_states' : llm_mr_hidden_states,  #(B * Nv * Nd) * K * 77 * 1024
                'llm_part_hidden_states' : llm_part_hidden_states, #(B * Nv * Nd) * K * 77 * 1024
                'llm_part_masks' : llm_part_masks, #(B * Nv * Nd) * K * 1024
                'llm_mr' : llm_mrs_stack, #(B * Nv * Nd) * 4 * h * w
                'small_mr': small_mrs_stack, #(B * Nv * Nd) * 4 * h * w
                'dino_feature_total' : dino_feature_total, #(B * Nv * Nd) * 768 * 1024
                'mask_map': mask_maps #(B * Nv * Nd) * 3 * H * W
            }



        text_embeddings = self.text_embeddings_dict[task_ids]
        if do_classifier_free_guidance:
            text_embeddings = torch.cat([text_embeddings, text_embeddings])

        if normal_cond is not None:
            if isinstance(normal_cond, list):
                normal_cond_pil = normal_cond
            elif isinstance(normal_cond, torch.Tensor):
                normal_cond_pil = [TF.to_pil_image(normal_cond[i]) for i in range(normal_cond.shape[0])]
            _, image_latents = self._encode_image(normal_cond_pil, device, num_images_per_prompt, do_classifier_free_guidance)

        # prepare camera embedding
        pose = cam_pose
        class_labels = None
        if do_classifier_free_guidance:
            pose = torch.cat([pose] * 2)
        
        # 4. Prepare timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 5. Prepare latent variables
        num_channels_latents = self.unet.config.out_channels
        latents = self.prepare_latents(
            batch_size * num_images_per_prompt * self.num_domains,
            num_channels_latents,
            height,
            width,
            text_embeddings.dtype,
            device,
            generator,
            latents,
        )
        
        # 6. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        # 7. Denoising loop
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                # expand the latents if we are doing classifier free guidance
                latent_model_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents
                latent_model_input = torch.cat([
                    latent_model_input, image_latents
                ], dim=1)
                latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
                

                #pose=pose.to(dtype)
                # predict the noise residual
                noise_pred = self.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=text_embeddings,
                    num_views=num_views,
                    pose=pose,
                    class_labels=class_labels, 
                    additional_data=additional_data
                ).sample

                # perform guidance
                if do_classifier_free_guidance:
                    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)


                # compute the previous noisy sample x_t -> x_t-1
                latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs).prev_sample

                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()
                    if callback is not None and i % callback_steps == 0:
                        callback(i, t, latents)




        if not output_type == "latent":
            if num_channels_latents == 8:
                latents = torch.cat([latents[:, :4], latents[:, 4:]], dim=0)
            image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False)[0]
            image, has_nsfw_concept = self.run_safety_checker(image, device, text_embeddings.dtype)
        else:
            image = latents
            has_nsfw_concept = None

        if has_nsfw_concept is None:
            do_denormalize = [True] * image.shape[0]
        else:
            do_denormalize = [not has_nsfw for has_nsfw in has_nsfw_concept]

        image = self.image_processor.postprocess(image, output_type=output_type, do_denormalize=do_denormalize)

        if not return_dict:
            return (image, has_nsfw_concept)

        return StableDiffusionPipelineOutput(images=image, nsfw_content_detected=has_nsfw_concept)
    
