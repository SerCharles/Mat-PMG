import argparse
from curses import meta
import os
import json
from grpc import metadata_call_credentials
import torch
from PIL import Image
import numpy as np
from packaging import version

from accelerate import Accelerator
from diffusers.utils.import_utils import is_xformers_available
from diffusers import AutoencoderKL, DDPMScheduler, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor

from idarbdiffusion.models.unet_dr2d_condition import UNetDR2DConditionModel
from idarbdiffusion.pipelines.pipeline_idarbdiffusion import IDArbDiffusionPipeline
from idarbdiffusion.data.custom_dataset import CustomDataset
from idarbdiffusion.data.custom_mv_dataset import CustomMVDataset
from idarbdiffusion.data.my_dataset import MyDataset


def reform_image(img_nd):
    albedo, normal = img_nd[0, ...], img_nd[1, ...]
    mro = img_nd[2, ...]
    mtl, rgh = mro[:1, ...], mro[1:2, ...]
    mtl, rgh = np.repeat(mtl, 3, axis=0), np.repeat(rgh, 3, axis=0)
    img_reform = np.concatenate([albedo, normal, mtl, rgh], axis=-1)
    return img_reform.transpose(1, 2, 0)


def save_image(out, name):
    Nv = out.shape[0]
    for i in range(Nv):
        img = reform_image(out[i])
        img = (img * 255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(output_dir, f'{name}_{(i):02d}.png'))

def save_image_new(mask, out, name):
    Nv = out.shape[0]
    for i in range(Nv):
        mask = mask[i][..., None]
        albedo = out[i, 0, ...].transpose(1, 2, 0)
        normal = out[i, 1, ...].transpose(1, 2, 0) 
        metallic = out[i, 2, 0:1, ...].transpose(1, 2, 0)
        roughness = out[i, 2, 1:2, ...].transpose(1, 2, 0)
        albedo = albedo * mask 
        albedo = (albedo * 255).astype(np.uint8) 
        normal = normal * mask
        normal = (normal * 255).astype(np.uint8)
        ones = np.ones_like(metallic)
        mr = np.concatenate([ones, roughness, metallic], axis=-1)
        mr = mr * mask
        mr = (mr * 255).astype(np.uint8)
         
        object_id = name.split('-')[0] 
        render_id = int(name.split('-')[1]) 
        render_id = "{:03d}_0001".format(render_id)
        os.makedirs(os.path.join(output_dir, object_id), exist_ok=True)
        Image.fromarray(albedo).save(os.path.join(output_dir, object_id, f'{render_id}_albedo.png'))
        Image.fromarray(normal).save(os.path.join(output_dir, object_id, f'{render_id}_normal.png'))
        Image.fromarray(mr).save(os.path.join(output_dir, object_id, f'{render_id}_mr.png')) 
        

def load_pipeline():
    """
    load pipeline from hub
    or load from local ckpts: pipeline = IDArbDiffusionPipeline.from_pretrained("./pipeckpts")
    """
    pipeline = IDArbDiffusionPipeline.from_pretrained("/data1/sgl/huggingface/IDARB")
    #pipeline = IDArbDiffusionPipeline.from_pretrained("/data1/sgl/IDARB_RESULTS/test_training_mine/checkpoint-2000")
    return pipeline

def load_trained_model(base_dir, unet_dir=None):
    if unet_dir is None: 
        unet_dir = base_dir 
    text_encoder = CLIPTextModel.from_pretrained(base_dir, subfolder="text_encoder")
    tokenizer = CLIPTokenizer.from_pretrained(base_dir, subfolder="tokenizer")
    feature_extractor = CLIPImageProcessor.from_pretrained(base_dir, subfolder="feature_extractor")
    vae = AutoencoderKL.from_pretrained(base_dir, subfolder="vae")
    scheduler = DDIMScheduler.from_pretrained(base_dir, subfolder="scheduler")
    unet = UNetDR2DConditionModel.from_pretrained(unet_dir, subfolder="unet")
    pipeline = IDArbDiffusionPipeline(
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        vae=vae,
        unet=unet,
        safety_checker=None,
        scheduler=scheduler,
    )
    return pipeline

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', type=str, default='/data1/sgl/ObjaverseRender', help='Input data directory')
parser.add_argument('--input_type', type=str, default='single', choices=['single', 'multi'], help='Specify input type (single or multi)')
parser.add_argument('--num_views', type=int, default=4, help='Number of views')
parser.add_argument('--cam', default=False, action='store_true', help='Enable to use camera pose')
parser.add_argument('--use_attn_llm_mr', type=int, default=0, help='Use LLM annotated mask and roughness(0, 2, 4)')
parser.add_argument('--use_attn_mask', type=int, default=0, help='Use LLM annotated mask')
parser.add_argument('--output_dir', type=str, default='result_objaverse_test', help='Output directory')
args = parser.parse_args()


weight_dtype = torch.float16

pipeline = load_pipeline()

if is_xformers_available():
    import xformers
    xformers_version = version.parse(xformers.__version__)
    pipeline.unet.enable_xformers_memory_efficient_attention()
    print(f'Use xformers version: {xformers_version}')

pipeline.to("cuda")
print("Pipeline loaded successfully")


#object_ids = ['0bb0468f12704ed49582b651abfef73d']
if args.input_type == 'single':
    dataset = MyDataset(
        data_dir=args.data_dir,
        object_list=None,
        mode='test',
    )
else:
    dataset = CustomMVDataset(
        root_dir=args.data_dir,
        num_views=args.num_views,
        use_cam=args.cam,
    )

dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)

output_dir = args.output_dir
os.makedirs(output_dir, exist_ok=True)

Nd = 3

for i, batch in enumerate(dataloader):

    imgs_in, imgs_mask, task_ids = batch['imgs_in'], batch['imgs_mask'], batch['task_ids']
    cam_pose = batch['pose']
    imgs_name = batch['data_name']

    imgs_in = imgs_in.to(weight_dtype).to("cuda")
    cam_pose = cam_pose.to(weight_dtype).to("cuda")

    B, Nv, _, H, W = imgs_in.shape

    imgs_in, imgs_mask, task_ids = imgs_in.flatten(0,1), imgs_mask.flatten(0,1), task_ids.flatten(0,2)

    #读取llm标注相关的数据
    use_attn_llm_mr = args.use_attn_llm_mr
    use_attn_mask = args.use_attn_mask > 0
    if use_attn_llm_mr > 0 or use_attn_mask:
        #(N, V, K, 77, 1024), (N, V, K, 1, H // 8, W // 8), (N, V, 3, H, W)
        llm_part_descs, llm_part_masks, llm_mrs = batch['llm_part_descs'], batch['llm_part_masks_pooled'], batch['llm_mr']
        raw_text_prompts = batch['prompts']

    else:
        llm_part_descs, llm_part_masks, llm_mrs = None, None, None
    if use_attn_llm_mr > 0 and llm_mrs is not None: 
        new_task_ids = torch.ones((B, Nv, 1), dtype=task_ids.dtype) * 5
        new_task_ids = new_task_ids.to(task_ids.device)
        task_ids = torch.cat((task_ids, new_task_ids), dim=2)

    with torch.autocast("cuda"):
        out = pipeline(
                imgs_in,
                task_ids,
                num_views=Nv,
                cam_pose=cam_pose,
                height=H, width=W,
                # generator=generator,
                guidance_scale=1.0,
                output_type='pt',
                num_images_per_prompt=1,
                eta=1.0,
                llm_part_descs=llm_part_descs, 
                llm_part_masks=llm_part_masks,
                llm_mrs=llm_mrs,
                raw_text_prompts=raw_text_prompts,
            ).images

        out = out.view(B, Nv, Nd, *out.shape[1:])
        out = out.detach().cpu().numpy()

        imgs_mask = imgs_mask.view(B, Nv, *imgs_mask.shape[2:]).cpu().numpy() # B, Nv, H, W
        for i in range(B):
            save_image_new(imgs_mask[i], out[i], imgs_name[i])
