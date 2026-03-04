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
from cgitb import small
from dataclasses import dataclass
from typing import Any, Dict, Optional
from math import *
import torch
import torch.nn.functional as F
from torch import nn

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.embeddings import ImagePositionalEmbeddings
from diffusers.utils import BaseOutput, deprecate
from diffusers.utils.torch_utils import maybe_allow_in_graph
from diffusers.models.attention import FeedForward, AdaLayerNorm, AdaLayerNormZero, Attention
from diffusers.models.embeddings import PatchEmbed
from diffusers.models.lora import LoRACompatibleConv, LoRACompatibleLinear
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils.import_utils import is_xformers_available
from idarbdiffusion.models.image_encoders import UnetWrapper
from torch.cuda.amp import autocast

from einops import rearrange, repeat


if is_xformers_available():
    import xformers
    import xformers.ops
else:
    xformers = None

def my_repeat(tensor, num_repeats):
    """
    Repeat a tensor along a given dimension
    """
    if len(tensor.shape) == 3:
        return repeat(tensor,  "b d c -> (b v) d c", v=num_repeats)
    elif len(tensor.shape) == 4:
        return repeat(tensor,  "a b d c -> (a v) b d c", v=num_repeats)


@dataclass
class TransformerDR2DModelOutput(BaseOutput):
    """
    The output of [`Transformer2DModel`].

    Args:
        sample (`torch.FloatTensor` of shape `(batch_size, num_channels, height, width)` or `(batch size, num_vector_embeds - 1, num_latent_pixels)` if [`Transformer2DModel`] is discrete):
            The hidden states output conditioned on the `encoder_hidden_states` input. If discrete, returns probability
            distributions for the unnoised latent pixels.
    """

    sample: torch.FloatTensor


class TransformerDR2DModel(ModelMixin, ConfigMixin):
    """
    A 2D Transformer model for image-like data.

    Parameters:
        num_attention_heads (`int`, *optional*, defaults to 16): The number of heads to use for multi-head attention.
        attention_head_dim (`int`, *optional*, defaults to 88): The number of channels in each head.
        in_channels (`int`, *optional*):
            The number of channels in the input and output (specify if the input is **continuous**).
        num_layers (`int`, *optional*, defaults to 1): The number of layers of Transformer blocks to use.
        dropout (`float`, *optional*, defaults to 0.0): The dropout probability to use.
        cross_attention_dim (`int`, *optional*): The number of `encoder_hidden_states` dimensions to use.
        sample_size (`int`, *optional*): The width of the latent images (specify if the input is **discrete**).
            This is fixed during training since it is used to learn a number of position embeddings.
        num_vector_embeds (`int`, *optional*):
            The number of classes of the vector embeddings of the latent pixels (specify if the input is **discrete**).
            Includes the class for the masked latent pixel.
        activation_fn (`str`, *optional*, defaults to `"geglu"`): Activation function to use in feed-forward.
        num_embeds_ada_norm ( `int`, *optional*):
            The number of diffusion steps used during training. Pass if at least one of the norm_layers is
            `AdaLayerNorm`. This is fixed during training since it is used to learn a number of embeddings that are
            added to the hidden states.

            During inference, you can denoise for up to but not more steps than `num_embeds_ada_norm`.
        attention_bias (`bool`, *optional*):
            Configure if the `TransformerBlocks` attention should contain a bias parameter.
    """

    @register_to_config
    def __init__(
        self,
        num_domains: int,
        num_attention_heads: int = 16,
        attention_head_dim: int = 88,
        in_channels: Optional[int] = None,
        out_channels: Optional[int] = None,
        num_layers: int = 1,
        dropout: float = 0.0,
        norm_num_groups: int = 32,
        cross_attention_dim: Optional[int] = None,
        attention_bias: bool = False,
        sample_size: Optional[int] = None,
        num_vector_embeds: Optional[int] = None,
        patch_size: Optional[int] = None,
        activation_fn: str = "geglu",
        num_embeds_ada_norm: Optional[int] = None,
        use_linear_projection: bool = False,
        only_cross_attention: bool = False,
        upcast_attention: bool = False,
        norm_type: str = "layer_norm",
        norm_elementwise_affine: bool = True,
        attn1_cd: bool = False,
        attn_mid_cv: bool = False,
        additional_kwargs: Optional[dict] = None,
    ):
        super().__init__()

        self.additional_kwargs = additional_kwargs

        self.use_linear_projection = use_linear_projection
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        inner_dim = num_attention_heads * attention_head_dim

        # 1. Transformer2DModel can process both standard continuous images of shape `(batch_size, num_channels, width, height)` as well as quantized image embeddings of shape `(batch_size, num_image_vectors)`
        # Define whether input is continuous or discrete depending on configuration
        self.is_input_continuous = (in_channels is not None) and (patch_size is None)
        self.is_input_vectorized = num_vector_embeds is not None
        self.is_input_patches = in_channels is not None and patch_size is not None

        if norm_type == "layer_norm" and num_embeds_ada_norm is not None:
            deprecation_message = (
                f"The configuration file of this model: {self.__class__} is outdated. `norm_type` is either not set or"
                " incorrectly set to `'layer_norm'`.Make sure to set `norm_type` to `'ada_norm'` in the config."
                " Please make sure to update the config accordingly as leaving `norm_type` might led to incorrect"
                " results in future versions. If you have downloaded this checkpoint from the Hugging Face Hub, it"
                " would be very nice if you could open a Pull request for the `transformer/config.json` file"
            )
            deprecate("norm_type!=num_embeds_ada_norm", "1.0.0", deprecation_message, standard_warn=False)
            norm_type = "ada_norm"

        if self.is_input_continuous and self.is_input_vectorized:
            raise ValueError(
                f"Cannot define both `in_channels`: {in_channels} and `num_vector_embeds`: {num_vector_embeds}. Make"
                " sure that either `in_channels` or `num_vector_embeds` is None."
            )
        elif self.is_input_vectorized and self.is_input_patches:
            raise ValueError(
                f"Cannot define both `num_vector_embeds`: {num_vector_embeds} and `patch_size`: {patch_size}. Make"
                " sure that either `num_vector_embeds` or `num_patches` is None."
            )
        elif not self.is_input_continuous and not self.is_input_vectorized and not self.is_input_patches:
            raise ValueError(
                f"Has to define `in_channels`: {in_channels}, `num_vector_embeds`: {num_vector_embeds}, or patch_size:"
                f" {patch_size}. Make sure that `in_channels`, `num_vector_embeds` or `num_patches` is not None."
            )

        # 2. Define input layers
        if self.is_input_continuous:
            self.in_channels = in_channels

            self.norm = torch.nn.GroupNorm(num_groups=norm_num_groups, num_channels=in_channels, eps=1e-6, affine=True)
            if use_linear_projection:
                self.proj_in = LoRACompatibleLinear(in_channels, inner_dim)
            else:
                self.proj_in = LoRACompatibleConv(in_channels, inner_dim, kernel_size=1, stride=1, padding=0)
        elif self.is_input_vectorized:
            assert sample_size is not None, "Transformer2DModel over discrete input must provide sample_size"
            assert num_vector_embeds is not None, "Transformer2DModel over discrete input must provide num_embed"

            self.height = sample_size
            self.width = sample_size
            self.num_vector_embeds = num_vector_embeds
            self.num_latent_pixels = self.height * self.width

            self.latent_image_embedding = ImagePositionalEmbeddings(
                num_embed=num_vector_embeds, embed_dim=inner_dim, height=self.height, width=self.width
            )
        elif self.is_input_patches:
            assert sample_size is not None, "Transformer2DModel over patched input must provide sample_size"

            self.height = sample_size
            self.width = sample_size

            self.patch_size = patch_size
            self.pos_embed = PatchEmbed(
                height=sample_size,
                width=sample_size,
                patch_size=patch_size,
                in_channels=in_channels,
                embed_dim=inner_dim,
            )

        # 3. Define transformers blocks
        self.transformer_blocks = nn.ModuleList(
            [
                LLMDRTransformerBlock(
                    inner_dim,
                    num_attention_heads,
                    attention_head_dim,
                    num_domains,
                    dropout=dropout,
                    cross_attention_dim=cross_attention_dim,
                    activation_fn=activation_fn,
                    num_embeds_ada_norm=num_embeds_ada_norm,
                    attention_bias=attention_bias,
                    only_cross_attention=only_cross_attention,
                    upcast_attention=upcast_attention,
                    norm_type=norm_type,
                    norm_elementwise_affine=norm_elementwise_affine,
                    attn1_cd=attn1_cd,
                    attn_mid_cv=attn_mid_cv,
                    additional_kwargs=additional_kwargs,
                )
                for d in range(num_layers)
            ]
        )

        # 4. Define output layers
        self.out_channels = in_channels if out_channels is None else out_channels
        if self.is_input_continuous:
            # TODO: should use out_channels for continuous projections
            if use_linear_projection:
                self.proj_out = LoRACompatibleLinear(inner_dim, in_channels)
            else:
                self.proj_out = LoRACompatibleConv(inner_dim, in_channels, kernel_size=1, stride=1, padding=0)
        elif self.is_input_vectorized:
            self.norm_out = nn.LayerNorm(inner_dim)
            self.out = nn.Linear(inner_dim, self.num_vector_embeds - 1)
        elif self.is_input_patches:
            self.norm_out = nn.LayerNorm(inner_dim, elementwise_affine=False, eps=1e-6)
            self.proj_out_1 = nn.Linear(inner_dim, 2 * inner_dim)
            self.proj_out_2 = nn.Linear(inner_dim, patch_size * patch_size * self.out_channels)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        pose: Optional[torch.FloatTensor] = None,
        num_views: int = None,
        timestep: Optional[torch.LongTensor] = None,
        class_labels: Optional[torch.LongTensor] = None,
        cross_attention_kwargs: Dict[str, Any] = None,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        additional_data: Optional[dict] = None
    ):
        """
        The [`Transformer2DModel`] forward method.

        Args:
            hidden_states (`torch.LongTensor` of shape `(batch size, num latent pixels)` if discrete, `torch.FloatTensor` of shape `(batch size, channel, height, width)` if continuous):
                Input `hidden_states`.
            encoder_hidden_states ( `torch.FloatTensor` of shape `(batch size, sequence len, embed dims)`, *optional*):
                Conditional embeddings for cross attention layer. If not given, cross-attention defaults to
                self-attention.
            timestep ( `torch.LongTensor`, *optional*):
                Used to indicate denoising step. Optional timestep to be applied as an embedding in `AdaLayerNorm`.
            class_labels ( `torch.LongTensor` of shape `(batch size, num classes)`, *optional*):
                Used to indicate class labels conditioning. Optional class labels to be applied as an embedding in
                `AdaLayerZeroNorm`.
            encoder_attention_mask ( `torch.Tensor`, *optional*):
                Cross-attention mask applied to `encoder_hidden_states`. Two formats supported:

                    * Mask `(batch, sequence_length)` True = keep, False = discard.
                    * Bias `(batch, 1, sequence_length)` 0 = keep, -10000 = discard.

                If `ndim == 2`: will be interpreted as a mask, then converted into a bias consistent with the format
                above. This bias will be added to the cross-attention scores.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.unet_2d_condition.UNet2DConditionOutput`] instead of a plain
                tuple.

        Returns:
            If `return_dict` is True, an [`~models.transformer_2d.Transformer2DModelOutput`] is returned, otherwise a
            `tuple` where the first element is the sample tensor.
        """
        # ensure attention_mask is a bias, and give it a singleton query_tokens dimension.
        #   we may have done this conversion already, e.g. if we came here via UNet2DConditionModel#forward.
        #   we can tell by counting dims; if ndim == 2: it's a mask rather than a bias.
        # expects mask of shape:
        #   [batch, key_tokens]
        # adds singleton query_tokens dimension:
        #   [batch,                    1, key_tokens]
        # this helps to broadcast it as a bias over attention scores, which will be in one of the following shapes:
        #   [batch,  heads, query_tokens, key_tokens] (e.g. torch sdp attn)
        #   [batch * heads, query_tokens, key_tokens] (e.g. xformers or classic attn)
        if attention_mask is not None and attention_mask.ndim == 2:
            # assume that mask is expressed as:
            #   (1 = keep,      0 = discard)
            # convert mask into a bias that can be added to attention scores:
            #       (keep = +0,     discard = -10000.0)
            attention_mask = (1 - attention_mask.to(hidden_states.dtype)) * -10000.0
            attention_mask = attention_mask.unsqueeze(1)

        # convert encoder_attention_mask to a bias the same way we do for attention_mask
        if encoder_attention_mask is not None and encoder_attention_mask.ndim == 2:
            encoder_attention_mask = (1 - encoder_attention_mask.to(hidden_states.dtype)) * -10000.0
            encoder_attention_mask = encoder_attention_mask.unsqueeze(1)

        # 1. Input
        if self.is_input_continuous:
            batch, _, height, width = hidden_states.shape
            residual = hidden_states

            hidden_states = self.norm(hidden_states)
            if not self.use_linear_projection:
                hidden_states = self.proj_in(hidden_states)
                inner_dim = hidden_states.shape[1]
                hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(batch, height * width, inner_dim)
            else:
                inner_dim = hidden_states.shape[1]
                hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(batch, height * width, inner_dim)
                hidden_states = self.proj_in(hidden_states)
        elif self.is_input_vectorized:
            hidden_states = self.latent_image_embedding(hidden_states)
        elif self.is_input_patches:
            hidden_states = self.pos_embed(hidden_states)

        # 2. Blocks
        for block in self.transformer_blocks:
            hidden_states = block(
                hidden_states,
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                num_views=num_views,
                posemb=pose,
                encoder_attention_mask=encoder_attention_mask,
                timestep=timestep,
                cross_attention_kwargs=cross_attention_kwargs,
                class_labels=class_labels,
                additional_data=additional_data
            )

        # 3. Output
        if self.is_input_continuous:
            if not self.use_linear_projection:
                hidden_states = hidden_states.reshape(batch, height, width, inner_dim).permute(0, 3, 1, 2).contiguous()
                hidden_states = self.proj_out(hidden_states)
            else:
                hidden_states = self.proj_out(hidden_states)
                hidden_states = hidden_states.reshape(batch, height, width, inner_dim).permute(0, 3, 1, 2).contiguous()

            output = hidden_states + residual
        elif self.is_input_vectorized:
            hidden_states = self.norm_out(hidden_states)
            logits = self.out(hidden_states)
            # (batch, self.num_vector_embeds - 1, self.num_latent_pixels)
            logits = logits.permute(0, 2, 1)

            # log(p(x_0))
            output = F.log_softmax(logits.double(), dim=1).float()
        elif self.is_input_patches:
            # TODO: cleanup!
            conditioning = self.transformer_blocks[0].norm1.emb(
                timestep, class_labels, hidden_dtype=hidden_states.dtype
            )
            shift, scale = self.proj_out_1(F.silu(conditioning)).chunk(2, dim=1)
            hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
            hidden_states = self.proj_out_2(hidden_states)

            # unpatchify
            height = width = int(hidden_states.shape[1] ** 0.5)
            hidden_states = hidden_states.reshape(
                shape=(-1, height, width, self.patch_size, self.patch_size, self.out_channels)
            )
            hidden_states = torch.einsum("nhwpqc->nchpwq", hidden_states)
            output = hidden_states.reshape(
                shape=(-1, self.out_channels, height * self.patch_size, width * self.patch_size)
            )

        if not return_dict:
            return (output,)

        return TransformerDR2DModelOutput(sample=output)


@maybe_allow_in_graph
class BasicDRTransformerBlock(nn.Module):
    r"""
    A basic Transformer block.

    Parameters:
        dim (`int`): The number of channels in the input and output.
        num_attention_heads (`int`): The number of heads to use for multi-head attention.
        attention_head_dim (`int`): The number of channels in each head.
        dropout (`float`, *optional*, defaults to 0.0): The dropout probability to use.
        cross_attention_dim (`int`, *optional*): The size of the encoder_hidden_states vector for cross attention.
        only_cross_attention (`bool`, *optional*):
            Whether to use only cross-attention layers. In this case two cross attention layers are used.
        double_self_attention (`bool`, *optional*):
            Whether to use two self-attention layers. In this case no cross attention layers are used.
        activation_fn (`str`, *optional*, defaults to `"geglu"`): Activation function to be used in feed-forward.
        num_embeds_ada_norm (:
            obj: `int`, *optional*): The number of diffusion steps used during training. See `Transformer2DModel`.
        attention_bias (:
            obj: `bool`, *optional*, defaults to `False`): Configure if the attentions should contain a bias parameter.
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        num_domains: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        num_embeds_ada_norm: Optional[int] = None,
        attention_bias: bool = False,
        only_cross_attention: bool = False,
        double_self_attention: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",
        final_dropout: bool = False,
        attn1_cd: bool = False,
        attn_mid_cv: bool = False,
    ):
        super().__init__()
        self.only_cross_attention = only_cross_attention

        self.attn1_cd = attn1_cd
        self.attn_mid_cv = attn_mid_cv

        self.use_ada_layer_norm_zero = (num_embeds_ada_norm is not None) and norm_type == "ada_norm_zero"
        self.use_ada_layer_norm = (num_embeds_ada_norm is not None) and norm_type == "ada_norm"

        if norm_type in ("ada_norm", "ada_norm_zero") and num_embeds_ada_norm is None:
            raise ValueError(
                f"`norm_type` is set to {norm_type}, but `num_embeds_ada_norm` is not defined. Please make sure to"
                f" define `num_embeds_ada_norm` if setting `norm_type` to {norm_type}."
            )

        # Define 3 blocks. Each block has its own normalization layer.
        # 1. Self-Attn --> Joint-Domain-Attn
        if self.use_ada_layer_norm:
            self.norm1 = AdaLayerNorm(dim, num_embeds_ada_norm)
        elif self.use_ada_layer_norm_zero:
            self.norm1 = AdaLayerNormZero(dim, num_embeds_ada_norm)
        else:
            self.norm1 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine)

        if self.attn1_cd:
            self.attn1 = CustomJointAttention(
                query_dim=dim,
                heads=num_attention_heads,
                dim_head=attention_head_dim,
                dropout=dropout,
                bias=attention_bias,
                cross_attention_dim=cross_attention_dim if only_cross_attention else None,
                upcast_attention=upcast_attention,
            )
        else:
            self.attn1 = Attention(
                query_dim=dim,
                heads=num_attention_heads,
                dim_head=attention_head_dim,
                dropout=dropout,
                bias=attention_bias,
                cross_attention_dim=cross_attention_dim if only_cross_attention else None,
                upcast_attention=upcast_attention
            )
        
        # Add multi-view attention
        if self.attn_mid_cv:
            self.attn_mv = CustomJointAttention(
                query_dim=dim,
                heads=num_attention_heads,
                dim_head=attention_head_dim,
                dropout=dropout,
                bias=attention_bias,
                cross_attention_dim=cross_attention_dim if only_cross_attention else None,
                upcast_attention=upcast_attention,
            )
            self.norm_mv = (
                AdaLayerNorm(dim, num_embeds_ada_norm)
                if self.use_ada_layer_norm
                else nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine)
            )
            nn.init.zeros_(self.attn_mv.to_out[0].weight.data)
            nn.init.zeros_(self.attn_mv.to_out[0].bias.data)

        # 2. Cross-Attn
        if cross_attention_dim is not None or double_self_attention:
            # We currently only use AdaLayerNormZero for self attention where there will only be one attention block.
            # I.e. the number of returned modulation chunks from AdaLayerZero would not make sense if returned during
            # the second cross attention block.
            self.norm2 = (
                AdaLayerNorm(dim, num_embeds_ada_norm)
                if self.use_ada_layer_norm
                else nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine)
            )
            self.attn2 = Attention(
                query_dim=dim,
                cross_attention_dim=cross_attention_dim if not double_self_attention else None,
                heads=num_attention_heads,
                dim_head=attention_head_dim,
                dropout=dropout,
                bias=attention_bias,
                upcast_attention=upcast_attention,
            )  # is self-attn if encoder_hidden_states is none
        else:
            self.norm2 = None
            self.attn2 = None

        # 3. Feed-forward
        self.norm3 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine)
        self.ff = FeedForward(dim, dropout=dropout, activation_fn=activation_fn, final_dropout=final_dropout)

        # let chunk size default to None
        self._chunk_size = None
        self._chunk_dim = 0

        self.num_domains = num_domains

    def set_chunk_feed_forward(self, chunk_size: Optional[int], dim: int):
        # Sets chunk feed-forward
        self._chunk_size = chunk_size
        self._chunk_dim = dim

    def forward(
        self,
        hidden_states: torch.FloatTensor,
        attention_mask: Optional[torch.FloatTensor] = None,
        encoder_hidden_states: Optional[torch.FloatTensor] = None,
        encoder_attention_mask: Optional[torch.FloatTensor] = None,
        timestep: Optional[torch.LongTensor] = None,
        cross_attention_kwargs: Dict[str, Any] = None,
        class_labels: Optional[torch.LongTensor] = None,
        posemb: Optional[torch.FloatTensor] = None,
        num_views: Optional[int] = None,
    ):
        assert attention_mask is None # not supported yet
        # Notice that normalization is always applied before the real computation in the following blocks.
        # 1. Self-Attention
        if self.use_ada_layer_norm:
            norm_hidden_states = self.norm1(hidden_states, timestep)
        elif self.use_ada_layer_norm_zero:
            norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(
                hidden_states, timestep, class_labels, hidden_dtype=hidden_states.dtype
            )
        else:
            norm_hidden_states = self.norm1(hidden_states)

        cross_attention_kwargs = cross_attention_kwargs if cross_attention_kwargs is not None else {}

        if self.attn1_cd:
            attn_output = self.attn1(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                attention_mask=attention_mask,
                num_d=self.num_domains,
                num_v=num_views,
                cd_attn=True,
                cv_attn=False,
                **cross_attention_kwargs,
            )
        else:
            attn_output = self.attn1(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                attention_mask=attention_mask,
                **cross_attention_kwargs,
            )

        if self.use_ada_layer_norm_zero:
            attn_output = gate_msa.unsqueeze(1) * attn_output
        hidden_states = attn_output + hidden_states

        # Multi-view attention
        if self.attn_mid_cv:
            norm_hidden_states = (
                self.norm_mv(hidden_states, timestep) if self.use_ada_layer_norm else self.norm_mv(hidden_states)
            )
            attn_output = self.attn_mv(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                attention_mask=attention_mask,
                num_d=self.num_domains,
                num_v=num_views,
                cd_attn=False,
                cv_attn=True,
                posemb=posemb,
                **cross_attention_kwargs,
            )
            hidden_states = attn_output + hidden_states 

        # 2. Cross-Attention
        if self.attn2 is not None:
            norm_hidden_states = (
                self.norm2(hidden_states, timestep) if self.use_ada_layer_norm else self.norm2(hidden_states)
            )

            attn_output = self.attn2(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                **cross_attention_kwargs,
            )
            hidden_states = attn_output + hidden_states

        # 3. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)

        if self.use_ada_layer_norm_zero:
            norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]

        if self._chunk_size is not None:
            # "feed_forward_chunk_size" can be used to save memory
            if norm_hidden_states.shape[self._chunk_dim] % self._chunk_size != 0:
                raise ValueError(
                    f"`hidden_states` dimension to be chunked: {norm_hidden_states.shape[self._chunk_dim]} has to be divisible by chunk size: {self._chunk_size}. Make sure to set an appropriate `chunk_size` when calling `unet.enable_forward_chunking`."
                )

            num_chunks = norm_hidden_states.shape[self._chunk_dim] // self._chunk_size
            ff_output = torch.cat(
                [self.ff(hid_slice) for hid_slice in norm_hidden_states.chunk(num_chunks, dim=self._chunk_dim)],
                dim=self._chunk_dim,
            )
        else:
            ff_output = self.ff(norm_hidden_states)

        if self.use_ada_layer_norm_zero:
            ff_output = gate_mlp.unsqueeze(1) * ff_output

        hidden_states = ff_output + hidden_states

        return hidden_states

# 4DoF CaPE
def rotate_every_two(x):
    x = rearrange(x, '... (d j) -> ... d j', j=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, '... d j -> ... (d j)')

def cape(x, p):
    d, l, n = x.shape[-1], p.shape[-2], p.shape[-1]
    assert d % (2 * n) == 0
    m = repeat(p, 'b l n -> b l (n k)', k=d // n)
    return m

def cape_embed(p1, p2, qq, kk):
    """
    Embed camera position encoding into attention map
    Args:
        p1: query pose  b, l_q, pose_dim
        p2: key pose    b, l_k, pose_dim
        qq: query feature map   b, l_q, feature_dim
        kk: key feature map    b, l_k, feature_dim

    Returns: cape embedded attention map    b, l_q, l_k

    """
    assert p1.shape[-1] == p2.shape[-1]
    assert qq.shape[-1] == kk.shape[-1]
    assert p1.shape[0] == p2.shape[0] == qq.shape[0] == kk.shape[0]
    assert p1.shape[1] == qq.shape[1]
    assert p2.shape[1] == kk.shape[1]

    m1 = cape(qq, p1)
    m2 = cape(kk, p2)

    q = (qq * m1.cos()) + (rotate_every_two(qq) * m1.sin())
    k = (kk * m2.cos()) + (rotate_every_two(kk) * m2.sin())

    return q, k


class CustomJointAttention(Attention):
    def set_use_memory_efficient_attention_xformers(
        self, use_memory_efficient_attention_xformers: bool, *args, **kwargs
    ):
        processor = XFormersJointAttnProcessor()
        self.set_processor(processor)
        # print("using xformers attention processor")


class XFormersJointAttnProcessor:
    r"""
    Default processor for performing attention-related computations.
    """

    def __call__(
        self,
        attn: Attention,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        num_d=3,
        num_v=1,
        cd_attn=False,
        cv_attn=False,
        posemb=None,
    ):
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        if cd_attn:
            hidden_states = rearrange(hidden_states, '(b t) l c -> b (t l) c', t=num_d).contiguous()
        if cv_attn:
            hidden_states = rearrange(hidden_states, '(b m t) l c -> (b t) (m l) c', t=num_d, m=num_v).contiguous()
            # assert posemb is None

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        # from yuancheng; here attention_mask is None
        if attention_mask is not None:
            # expand our mask's singleton query_tokens dimension:
            #   [batch*heads,            1, key_tokens] ->
            #   [batch*heads, query_tokens, key_tokens]
            # so that it can be added as a bias onto the attention scores that xformers computes:
            #   [batch*heads, query_tokens, key_tokens]
            # we do this explicitly because xformers doesn't broadcast the singleton dimension for us.
            _, query_tokens, _ = hidden_states.shape
            attention_mask = attention_mask.expand(-1, query_tokens, -1)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        if posemb is not None:
            posemb = repeat(posemb, 'b t d -> (b m) (t l) d', l=query.shape[1]//num_v, m=num_d)
            query, key = cape_embed(posemb, posemb, query, key)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        hidden_states = xformers.ops.memory_efficient_attention(query, key, value, attn_bias=attention_mask)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if cd_attn:
            hidden_states = rearrange(hidden_states, 'b (t l) c -> (b t) l c', t=num_d).contiguous()
        if cv_attn:
            hidden_states = rearrange(hidden_states, '(b t) (m l) c -> (b m t) l c', t=num_d, m=num_v).contiguous()

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor
        
        return hidden_states


def get_kwargs(d):
    use_image_feature = d.get('use_image_feature', False)
    use_text_prompt = d.get('use_text_prompt', False)
    use_part_prompt = d.get('use_part_prompt', False)
    use_part_color = d.get('use_part_color', False)
    use_part_mr = d.get('use_part_mr', False)
    use_part_all = d.get('use_part_all', False)
    use_inject_image_feature = d.get('use_inject_image_feature', False)
    use_llm_mr = d.get('use_llm_mr', False)
    use_small_mr = d.get('use_small_mr', False)
    use_mask_map = d.get('use_mask_map', False)
    return  use_image_feature, use_text_prompt, use_part_prompt, use_part_color, use_part_mr, use_part_all, use_inject_image_feature, use_llm_mr, use_small_mr, use_mask_map
    
def get_feature(d):
    llm_total_hidden_states = d.get('llm_total_hidden_states', None) #(B * Nv * Nd) * 77 * 1024
    llm_feature_hidden_states = d.get('llm_feature_hidden_states', None) #(B * Nv * Nd) * K * 77 * 1024
    llm_color_hidden_states = d.get('llm_color_hidden_states', None) #(B * Nv * Nd) * K * 77 * 1024
    llm_mr_hidden_states = d.get('llm_mr_hidden_states', None)  #(B * Nv * Nd) * K * 77 * 1024
    llm_part_hidden_states = d.get('llm_part_hidden_states', None)  #(B * Nv * Nd) * K * 77 * 1024
    llm_part_masks = d.get('llm_part_masks', None) 
    llm_mr_encodings = d.get('llm_mr_encodings', None) 
    small_mr_encodings = d.get('small_mr_encodings', None) #(B * Nv * Nd) * 4 * 1024
    dino_feature_total = d.get('dino_feature_total', None) #(B * Nv * Nd) * 768 * 1024
    dino_feature_inject = d.get('dino_feature_inject', None) #(B * Nv * Nd) * 768 * 1024
    mask_map_encodings = d.get('mask_map_encodings', None) #(B * Nv * Nd) * 1 * H * W
    return llm_total_hidden_states, llm_feature_hidden_states, llm_color_hidden_states, llm_mr_hidden_states, llm_part_hidden_states, llm_part_masks, llm_mr_encodings, small_mr_encodings, dino_feature_total, dino_feature_inject, mask_map_encodings
    


@maybe_allow_in_graph
class LLMDRTransformerBlock(BasicDRTransformerBlock):
    """
    完全不修改原始网络（设置num_domains=3和原版一样），只增加新模块+在处理的时候和原版不一样
    use_attn_llm_mr:
        如果是0，完全不输入llm新增特征，也没有相应模块
        如果是2，有llm特征和模块，但是新llm_lr只和预测lr分支求解
        如果是4，有llm特征和模块，新llm_lr和三个分支都self attention
    use_attn_mask: 是否引入文本特征+masked cross attention
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        num_domains: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        num_embeds_ada_norm: Optional[int] = None,
        attention_bias: bool = False,
        only_cross_attention: bool = False,
        double_self_attention: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",
        final_dropout: bool = False,
        attn1_cd: bool = False,
        attn_mid_cv: bool = False,
        additional_kwargs: Optional[dict] = None
    ):
        self.additional_kwargs = additional_kwargs

        super().__init__(dim=dim, 
                         num_attention_heads=num_attention_heads,
                         attention_head_dim=attention_head_dim,
                         num_domains=num_domains,
                         dropout=dropout,
                         cross_attention_dim=cross_attention_dim,
                         activation_fn=activation_fn,
                         num_embeds_ada_norm=num_embeds_ada_norm,
                         attention_bias=attention_bias,
                         only_cross_attention=only_cross_attention,
                         double_self_attention=double_self_attention,
                         upcast_attention=upcast_attention,
                         norm_elementwise_affine=norm_elementwise_affine,
                         norm_type=norm_type,
                         final_dropout=final_dropout,
                         attn1_cd=attn1_cd,
                         attn_mid_cv=attn_mid_cv
                         )
        
        self.use_image_feature, self.use_text_prompt, self.use_part_prompt, self.use_part_color, self.use_part_mr, self.use_part_all, self.use_inject_image_feature, self.use_llm_mr, self.use_small_mr, self.use_mask_map = get_kwargs(additional_kwargs)


        
        #整体文本描述
        if self.use_text_prompt:
            self.attn_text_total = Attention(
                    query_dim=dim,
                    cross_attention_dim=cross_attention_dim if not double_self_attention else None,
                    heads=num_attention_heads,
                    dim_head=attention_head_dim,
                    dropout=dropout,
                    bias=attention_bias,
                    upcast_attention=upcast_attention,
                )
        
        #分part的文本描述
        if self.use_part_prompt:
            self.attn_text_part = CustomMaskedAttention(
                    query_dim=dim,
                    cross_attention_dim=cross_attention_dim if not double_self_attention else None,
                    heads=num_attention_heads,
                    dim_head=attention_head_dim,
                    dropout=dropout,
                    bias=attention_bias,
                    upcast_attention=upcast_attention,
                )  
        
        #分part的颜色描述
        if self.use_part_color:
            self.attn_color_part = CustomMaskedAttention(
                    query_dim=dim,
                    cross_attention_dim=cross_attention_dim if not double_self_attention else None,
                    heads=num_attention_heads,
                    dim_head=attention_head_dim,
                    dropout=dropout,
                    bias=attention_bias,
                    upcast_attention=upcast_attention,
                )  
        
        #分part的mr描述
        if self.use_part_mr:
            self.attn_mr_part = CustomMaskedAttention(
                    query_dim=dim,
                    cross_attention_dim=cross_attention_dim if not double_self_attention else None,
                    heads=num_attention_heads,
                    dim_head=attention_head_dim,
                    dropout=dropout,
                    bias=attention_bias,
                    upcast_attention=upcast_attention,
                )  
        #分part的全部描述
        if self.use_part_all:
            self.attn_all_part = CustomMaskedAttention(
                    query_dim=dim,
                    cross_attention_dim=cross_attention_dim if not double_self_attention else None,
                    heads=num_attention_heads,
                    dim_head=attention_head_dim,
                    dropout=dropout,
                    bias=attention_bias,
                    upcast_attention=upcast_attention,
                )

        #dinov2整体特征
        if self.use_image_feature:
            self.resampler_dino = Resampler(dim=1024, num_queries=77)
            #self.resampler_dino = LinearProjector(in_channels=768, out_seq_len=77, out_dim=1024)
            self.attn_dino = Attention(
                    query_dim=dim,
                    cross_attention_dim=cross_attention_dim if not double_self_attention else None,
                    heads=num_attention_heads,
                    dim_head=attention_head_dim,
                    dropout=dropout,
                    bias=attention_bias,
                    upcast_attention=upcast_attention,
                )

        #分part的dino特征
        if self.use_inject_image_feature:
            self.wrapper_inject_dino = UnetWrapper(dim=dim) 
        #大模型预测的mr
        if self.use_llm_mr: 
            self.wrapper_llm_mr = UnetWrapper(dim=dim)
        #小模型预测的mr
        if self.use_small_mr:
            self.wrapper_small_mr = UnetWrapper(dim=dim)
        #mask map特征
        if self.use_mask_map:
            self.wrapper_mask_map = UnetWrapper(dim=dim)


            
    def forward(
        self,
        hidden_states: torch.FloatTensor,
        attention_mask: Optional[torch.FloatTensor] = None,
        encoder_hidden_states: Optional[torch.FloatTensor] = None,
        encoder_attention_mask: Optional[torch.FloatTensor] = None,
        timestep: Optional[torch.LongTensor] = None,
        cross_attention_kwargs: Dict[str, Any] = None,
        class_labels: Optional[torch.LongTensor] = None,
        posemb: Optional[torch.FloatTensor] = None,
        num_views: Optional[int] = None,
        additional_data: Optional[dict] = None
    ):
        
        llm_total_hidden_states, llm_feature_hidden_states, llm_color_hidden_states, llm_mr_hidden_states, llm_part_hidden_states, llm_part_masks, llm_mr_encodings, small_mr_encodings, dino_feature_total, dino_feature_inject, mask_map_encodings = get_feature(additional_data)

        #上来先注入dino，mr特征 
        seq_dict = {1024:0, 256:1, 64:2, 16:3}
        seq_len = hidden_states.shape[1] 
        inject_id = seq_dict[seq_len]
        if self.use_inject_image_feature and dino_feature_inject is not None: 
            dino_inject_output = self.wrapper_inject_dino(dino_feature_inject[inject_id])
        else: 
            dino_inject_output = None 
        if self.use_llm_mr and llm_mr_encodings is not None: 
            llm_mr_output = self.wrapper_llm_mr(llm_mr_encodings[inject_id])
        else: 
            llm_mr_output = None
        if self.use_small_mr and small_mr_encodings is not None:
            small_mr_output = self.wrapper_small_mr(small_mr_encodings[inject_id])     
        else: 
            small_mr_output = None   
        if self.use_mask_map and mask_map_encodings is not None:
            mask_map_output = self.wrapper_mask_map(mask_map_encodings[inject_id])     
        else: 
            mask_map_output = None

        if dino_inject_output is not None:
            hidden_states = hidden_states + dino_inject_output
        if llm_mr_output is not None:
            hidden_states = hidden_states + llm_mr_output
        if small_mr_output is not None:
            hidden_states = hidden_states + small_mr_output
        if mask_map_output is not None:
            hidden_states = hidden_states + mask_map_output
        
        #原版网络，一开始先不改
        assert attention_mask is None # not supported yet
        # Notice that normalization is always applied before the real computation in the following blocks.
        # 1. Self-Attention
        if self.use_ada_layer_norm:
            norm_hidden_states = self.norm1(hidden_states, timestep)
        elif self.use_ada_layer_norm_zero:
            norm_hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(
                hidden_states, timestep, class_labels, hidden_dtype=hidden_states.dtype
            )
        else:
            norm_hidden_states = self.norm1(hidden_states)

        cross_attention_kwargs = cross_attention_kwargs if cross_attention_kwargs is not None else {}

        if self.attn1_cd:
            attn_output = self.attn1(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                attention_mask=attention_mask,
                num_d=self.num_domains,
                num_v=num_views,
                cd_attn=True,
                cv_attn=False,
                **cross_attention_kwargs,
            )
        else:
            attn_output = self.attn1(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                attention_mask=attention_mask,
                **cross_attention_kwargs,
            )

        if self.use_ada_layer_norm_zero:
            attn_output = gate_msa.unsqueeze(1) * attn_output
        hidden_states = attn_output + hidden_states

        # Multi-view attention
        if self.attn_mid_cv:
            norm_hidden_states = (
                self.norm_mv(hidden_states, timestep) if self.use_ada_layer_norm else self.norm_mv(hidden_states)
            )
            attn_output = self.attn_mv(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states if self.only_cross_attention else None,
                attention_mask=attention_mask,
                num_d=self.num_domains,
                num_v=num_views,
                cd_attn=False,
                cv_attn=True,
                posemb=posemb,
                **cross_attention_kwargs,
            )
            hidden_states = attn_output + hidden_states 



        # 2. Cross-Attention，和我的masked cross attention并行处理
        if self.attn2 is not None:
            norm_hidden_states = (
                self.norm2(hidden_states, timestep) if self.use_ada_layer_norm else self.norm2(hidden_states)
            )

            attn2_output = self.attn2(
                norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                **cross_attention_kwargs,
            )
            

            if self.use_text_prompt and llm_total_hidden_states is not None: 
                attn_text_output = self.attn_text_total(norm_hidden_states,
                                   encoder_hidden_states=llm_total_hidden_states,
                                   attention_mask=encoder_attention_mask,
                                   **cross_attention_kwargs,)
            else: 
                attn_text_output = None 
            
            if self.use_part_prompt and llm_feature_hidden_states is not None:
                attn_text_part_output = self.attn_text_part(norm_hidden_states,
                                      encoder_hidden_states=encoder_hidden_states,
                                      attention_mask=encoder_attention_mask,
                                      masked_encoder_hidden_states=llm_feature_hidden_states, 
                                      masked_encoder_masks=llm_part_masks,
                                      **cross_attention_kwargs)
            else: 
                attn_text_part_output = None 
            
            if self.use_part_color and llm_color_hidden_states is not None:
                attn_color_part_output = self.attn_color_part(norm_hidden_states,
                                      encoder_hidden_states=encoder_hidden_states,
                                      attention_mask=encoder_attention_mask,
                                      masked_encoder_hidden_states=llm_color_hidden_states, 
                                      masked_encoder_masks=llm_part_masks,
                                      **cross_attention_kwargs)
            else: 
                attn_color_part_output = None 
            
            if self.use_part_mr and llm_mr_hidden_states is not None: 
                attn_mr_part_output = self.attn_mr_part(norm_hidden_states,
                                      encoder_hidden_states=encoder_hidden_states,
                                      attention_mask=encoder_attention_mask,
                                      masked_encoder_hidden_states=llm_mr_hidden_states, 
                                      masked_encoder_masks=llm_part_masks,
                                      **cross_attention_kwargs)
            else: 
                attn_mr_part_output = None
            if self.use_part_all and llm_part_hidden_states is not None: 
                attn_all_part_output = self.attn_all_part(norm_hidden_states,
                                      encoder_hidden_states=encoder_hidden_states,
                                      attention_mask=encoder_attention_mask,
                                      masked_encoder_hidden_states=llm_part_hidden_states, 
                                      masked_encoder_masks=llm_part_masks,
                                      **cross_attention_kwargs)
            else:
                attn_all_part_output = None

            if self.use_image_feature and dino_feature_total is not None: 
                #dino_feature_total = dino_feature_total.view(dino_feature_total.shape[0], dino_feature_total.shape[1], 32, 32)
                resampled_img_fea = self.resampler_dino(dino_feature_total)
                attn_dino_output = self.attn_dino(norm_hidden_states,
                                   encoder_hidden_states=resampled_img_fea,
                                   attention_mask=encoder_attention_mask,
                                   **cross_attention_kwargs,)
            else: 
                attn_dino_output = None 
                

            hidden_states = hidden_states + attn2_output 
            if not attn_text_output is None: 
                hidden_states += attn_text_output 
            if not attn_text_part_output is None:
                hidden_states += attn_text_part_output 
            if not attn_color_part_output is None:
                hidden_states += attn_color_part_output 
            if not attn_mr_part_output is None: 
                hidden_states += attn_mr_part_output 
            if not attn_all_part_output is None:
                hidden_states += attn_all_part_output
            if not attn_dino_output is None: 
                hidden_states += attn_dino_output 



        # 3. Feed-forward
        norm_hidden_states = self.norm3(hidden_states)

        if self.use_ada_layer_norm_zero:
            norm_hidden_states = norm_hidden_states * (1 + scale_mlp[:, None]) + shift_mlp[:, None]

        if self._chunk_size is not None:
            # "feed_forward_chunk_size" can be used to save memory
            if norm_hidden_states.shape[self._chunk_dim] % self._chunk_size != 0:
                raise ValueError(
                    f"`hidden_states` dimension to be chunked: {norm_hidden_states.shape[self._chunk_dim]} has to be divisible by chunk size: {self._chunk_size}. Make sure to set an appropriate `chunk_size` when calling `unet.enable_forward_chunking`."
                )

            num_chunks = norm_hidden_states.shape[self._chunk_dim] // self._chunk_size
            ff_output = torch.cat(
                [self.ff(hid_slice) for hid_slice in norm_hidden_states.chunk(num_chunks, dim=self._chunk_dim)],
                dim=self._chunk_dim,
            )
        else:
            ff_output = self.ff(norm_hidden_states)

        if self.use_ada_layer_norm_zero:
            ff_output = gate_mlp.unsqueeze(1) * ff_output

        hidden_states = ff_output + hidden_states

        return hidden_states






class CustomMaskedAttention(Attention):
    def set_use_memory_efficient_attention_xformers(
        self, use_memory_efficient_attention_xformers: bool, *args, **kwargs
    ):
        processor = XFormersMaskedAttnProcessor()
        self.set_processor(processor)
        # print("using xformers attention processor")


class XFormersMaskedAttnProcessor:
    r"""
    Processor for implementing memory efficient attention using xFormers, allowing masked attention.

    Args:
        attention_op (`Callable`, *optional*, defaults to `None`):
            The base
            [operator](https://facebookresearch.github.io/xformers/components/ops.html#xformers.ops.AttentionOpBase) to
            use as the attention operator. It is recommended to set to `None`, and allow xFormers to choose the best
            operator.
    """


    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        masked_encoder_hidden_states: Optional[torch.Tensor] = None, 
        masked_encoder_masks: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        '''
        hidden states参数:(B*Nv, H*W, C1)
        encoder_hidden_states参数:(B*Nv, C2, H*W)
        masked_encoder_hidden_states参数:(B*Nv, K, C2, H*W)
        masked_encoder_masks参数:(B*Nv, K, H*W)
        '''
        def pool_mask(mask, image_feature_shape):
            old_shape = int(sqrt(mask.shape[-1]))
            new_shape = int(sqrt(image_feature_shape)) 
            if old_shape == new_shape:
                return mask
            B, K, _ = mask.shape
            mask = mask.view(B * K, 1, old_shape, old_shape).float() 
            mask = F.interpolate(mask, size=(new_shape, new_shape), mode="bilinear") #B*K, 1, new, new
            mask = mask.view(B, K, new_shape * new_shape)
            return mask
        image_feature_shape = hidden_states.shape[1]
        masked_encoder_masks = pool_mask(masked_encoder_masks, image_feature_shape) #(B*Nv, K, H*W)
        
        
        if len(args) > 0 or kwargs.get("scale", None) is not None:
            deprecation_message = "The `scale` argument is deprecated and will be ignored. Please remove it, as passing it will raise an error in the future. `scale` should directly be passed while calling the underlying pipeline component i.e., via `cross_attention_kwargs`."
            deprecate("scale", "1.0.0", deprecation_message)

        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size = masked_encoder_hidden_states.shape[0]
        key_tokens = masked_encoder_hidden_states.shape[2]

        attention_mask = attn.prepare_attention_mask(attention_mask, key_tokens, batch_size)
        if attention_mask is not None:
            # expand our mask's singleton query_tokens dimension:
            #   [batch*heads,            1, key_tokens] ->
            #   [batch*heads, query_tokens, key_tokens]
            # so that it can be added as a bias onto the attention scores that xformers computes:
            #   [batch*heads, query_tokens, key_tokens]
            # we do this explicitly because xformers doesn't broadcast the singleton dimension for us.
            _, query_tokens, _ = hidden_states.shape
            attention_mask = attention_mask.expand(-1, query_tokens, -1)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        uni_query = attn.to_q(hidden_states) #B * (H * W) * C
        B, K, C2, HW = masked_encoder_hidden_states.shape
        masked_encoder_hidden_states = masked_encoder_hidden_states.flatten(0, 1) #(B * K) * 77 * (H * W)
        if attn.norm_cross:
            masked_encoder_hidden_states = attn.norm_encoder_hidden_states(masked_encoder_hidden_states) #(B * K) * 77 * (H * W)
        all_keys = attn.to_k(masked_encoder_hidden_states)
        all_values = attn.to_v(masked_encoder_hidden_states)
        all_keys = all_keys.view(B, K, all_keys.shape[1], all_keys.shape[2]) #B, K, 77, C (每个mask对应的part文本向量特征)
        all_values = all_values.view(B, K, all_values.shape[1], all_values.shape[2]) #B, K, 77, C (每个mask对应的part文本向量特征)

        #赢家通吃，处理直到【每个pixel只对应一个part】
        best_indices = torch.argmax(masked_encoder_masks, dim=1).unsqueeze(1) #(B*Nv, 1, H*W)
        best_weights = torch.gather(masked_encoder_masks, 1, best_indices) #(B*Nv, 1, H*W)
        best_weights = best_weights.transpose(1, 2) #(B*Nv, H*W, 1) (每个pixel对应的最佳part权重，用来处理边界)
        best_indices = best_indices.squeeze(1) #(B*Nv, H*W) (每个pixel对应的最佳part索引)

        batch_idx = torch.arange(B, device=hidden_states.device).view(B, 1)
        selected_keys = all_keys[batch_idx, best_indices]     # (B, H*W, 77, C) （每个pixel对应的最佳part文本向量特征）
        selected_values = all_values[batch_idx, best_indices] # (B, H*W, 77, C)
        query = attn.head_to_batch_dim(uni_query).contiguous()
        key = attn.head_to_batch_dim(selected_keys).contiguous()
        value = attn.head_to_batch_dim(selected_values).contiguous()
        current_output = xformers.ops.memory_efficient_attention(
                query, key, value, attn_bias=attention_mask, scale=attn.scale
            )
        current_output = current_output.to(query.dtype) #(B, (H * W), C)
        current_output = attn.batch_to_head_dim(current_output) #(B, (H * W), 1)
        mask_attention_output = current_output * best_weights #(B, (H * W), C)

        '''mask_attention_output = None
        for i in range(K):
            key = all_keys[:, i, :, :] #B, 77, C
            value = all_values[:, i, :, :]
            encoder_hidden_masks = masked_encoder_masks[:, i, :].unsqueeze(-1) #B * (H * W) * 1

            query = attn.head_to_batch_dim(uni_query).contiguous()
            key = attn.head_to_batch_dim(key).contiguous()
            value = attn.head_to_batch_dim(value).contiguous()

            current_output = xformers.ops.memory_efficient_attention(
                query, key, value, attn_bias=attention_mask, scale=attn.scale
            )
            current_output = current_output.to(query.dtype) #(B, (H * W), C)
            current_output = attn.batch_to_head_dim(current_output) #(B, (H * W), 1)
            
            if mask_attention_output is None: 
                mask_attention_output = current_output * encoder_hidden_masks #(B, (H * W), C)
            else: 
                mask_attention_output += current_output * encoder_hidden_masks #(B, (H * W), C)
        '''
        # linear proj
        mask_attention_output = attn.to_out[0](mask_attention_output)
        # dropout
        mask_attention_output = attn.to_out[1](mask_attention_output)

        if input_ndim == 4:
            mask_attention_output = mask_attention_output.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            mask_attention_output = mask_attention_output + residual

        mask_attention_output = mask_attention_output / attn.rescale_output_factor

        return mask_attention_output
   


# 使用 torch.nn.MultiheadAttention 实现的 Resampler
class Resampler(nn.Module):
    def __init__(
        self,
        dim: int = 1024,      # 输入和输出的特征维度
        num_queries: int = 77, # 目标序列长度
        num_heads: int = 8,   # 注意力头数
        dim_head: int = 128,  # 每个头的维度，dim = num_heads * dim_head
    ):
        super().__init__()
        
        # 确保维度匹配
        inner_dim = dim_head * num_heads
        assert inner_dim == dim, "dim must be equal to num_heads * dim_head"

        # 1. 可学习的查询向量
        self.queries = nn.Parameter(torch.randn(1, num_queries, dim))
        
        # 2. LayerNorm 用于稳定输入
        self.norm_input = nn.LayerNorm(dim)
        
        # 3. 核心的 Cross-Attention 模块
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True  # 确保输入输出格式为 (B, Seq, Dim)
        )
        
        # 4. 前馈网络 (FFN) 进一步处理特征
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        
        # === 新增：应用权重初始化 ===
        self.apply(self._init_weights)
        # 单独对 queries 进行更细致的初始化
        nn.init.normal_(self.queries, std=0.02)

        kebab=0

    # === 新增：权重初始化函数 ===
    def _init_weights(self, m: nn.Module):
        """
        初始化模块的权重。
        """
        if isinstance(m, nn.Linear):
            # 对线性层使用 Xavier 均匀初始化
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                # 将偏置初始化为 0
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            # 将 LayerNorm 的偏置初始化为 0，权重初始化为 1
            if m.bias is not None:
                nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: 输入的图像特征，尺寸为 (B, 768, 1024)
        """
        # 扩展可学习的 queries 以匹配 batch size
        # queries: (1, 77, 1024) -> (B, 77, 1024)
        with autocast(enabled=True, dtype=torch.float32):
            batch_size = x.shape[0]
            queries = self.queries.expand(batch_size, -1, -1)
            
            # 预先对输入进行 LayerNorm，提升稳定性 (非常重要！)
            norm_x = self.norm_input(x)
            
            # Cross-Attention
            # query: queries (B, 77, 1024)
            # key:   image_features (B, 768, 1024)
            # value: image_features (B, 768, 1024)
            attn_output, _ = self.cross_attention(query=queries, key=norm_x, value=norm_x)
            
            # 残差连接和 FFN
            # (类似于 Transformer Block)
            output = attn_output + queries # 残差连接
            output = self.ffn(output) + output # 第二个残差连接

            return output
        
class LinearProjector(nn.Module):
    def __init__(self, in_channels=768, out_seq_len=77, out_dim=1024):
        super().__init__()
        
        # --- Stage 1: Spatial Compression ---
        # 使用一个卷积层将空间维度从 32x32 压缩到 8x8
        # Kernel=4, Stride=4 会使 32 -> 32/4 = 8
        # 保持通道数不变
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=4, stride=4)
        
        # --- Stage 2: Reshape and Sequence Projection ---
        # 经过卷积后，特征维度是 B * 768 * 8 * 8
        # 扁平化后的序列长度是 8 * 8 = 64
        # 我们用一个线性层将序列长度从64映射到77
        self.seq_len_proj = nn.Linear(64, out_seq_len) # Projects from 64 -> 77

        # --- Stage 3: Feature Dimension Projection ---
        # 使用一个简单的MLP将特征维度从768映射到1024
        self.feature_proj = nn.Sequential(
            nn.LayerNorm(in_channels), # 在投影前先归一化，增加稳定性
            nn.Linear(in_channels, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim)
        )
        
        # --- Final Normalization ---
        # 在最终输出前进行LayerNorm是至关重要的，这是防止NaN的关键一步
        self.final_norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        # x: B * 768 * 32 * 32
        
        # 1. Spatial Compression
        x = self.conv(x) # -> B * 768 * 8 * 8
        
        # 2. Reshape and Sequence Projection
        b, c, h, w = x.shape
        x = x.flatten(2) # -> B * 768 * 64
        # # -> B * 64 * 768 (为了让Linear作用在序列长度上)
        x = self.seq_len_proj(x) # -> B * 768 * 77 (注意：这里Linear的权重会广播作用于768个通道)
        x = x.permute(0, 2, 1) #B * 77 * 768
        # 3. Feature Dimension Projection
        x = self.feature_proj(x) # -> B * 77 * 1024
        
        # 4. Final Normalization
        x = self.final_norm(x) # -> B * 77 * 1024

        return x
