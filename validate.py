import argparse
from curses import meta
import os
import json
from re import T
from grpc import metadata_call_credentials
from regex import R
from sympy import im, use
import torch
from PIL import Image
import numpy as np
from packaging import version
from tqdm.auto import tqdm
from collections import defaultdict
from einops import rearrange

from accelerate import Accelerator
from diffusers.utils.import_utils import is_xformers_available
from diffusers import AutoencoderKL, DDPMScheduler, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor, Dinov2Config, Dinov2Model

from idarbdiffusion.models.unet_dr2d_condition import UNetDR2DConditionModel
from idarbdiffusion.pipelines.pipeline_idarbdiffusion import IDArbDiffusionPipeline
from idarbdiffusion.data.mv_dataset import MVDataset
from idarbdiffusion.data.my_mv_dataset import MyMVDataset
from utils.metrics import MetricCalculator
from utils.config import TrainingConfig, load_config
from torchvision.utils import make_grid, save_image


def split_data(data_in):
    albedo = data_in[::3]
    normal = data_in[1::3]
    mr = data_in[2::3]
    mtl = mr[:, :1, ...].repeat(1, 3, 1, 1)
    rgh = mr[:, 1:2, ...].repeat(1, 3, 1, 1)
    data_out = torch.stack([albedo, normal, mtl, rgh], dim=1).flatten(0, 1)
    return data_out


def load_scheduler(scheduler_type, cfg):
    if scheduler_type == 'ddpm':
        noise_scheduler = DDPMScheduler()
    elif scheduler_type == 'ddim':
        noise_scheduler = DDIMScheduler()
    return_unused_kwargs=False
    if cfg.pretrain_mode == 'stable_diffusion':
        pretrained_model_name_or_path = cfg.stable_diffusion_path 
    elif cfg.pretrain_mode == 'idarb':
        pretrained_model_name_or_path = cfg.idarb_path 
    elif cfg.pretrain_mode == 'pretrain':
        pretrained_model_name_or_path = cfg.idarb_path 
    config, kwargs, commit_hash = noise_scheduler.load_config(
        pretrained_model_name_or_path=pretrained_model_name_or_path,
        subfolder="scheduler",
        return_unused_kwargs=True,
        return_commit_hash=True,
    )

    if cfg.zero_snr:
        config['prediction_type'] = "v_prediction"
        config['rescale_betas_zero_snr'] = True
    if cfg.linear_noise_schedule:
        config['beta_schedule'] = 'linear'

    noise_scheduler = noise_scheduler.from_config(config, return_unused_kwargs=return_unused_kwargs)
    return noise_scheduler

def load_trained_model(cfg, base_dir, weight_dtype, device, unet_dir=None):
    additional_kwargs = {
        "use_image_feature": cfg.use_image_feature,
        "use_text_prompt": cfg.use_text_prompt,
        "use_part_prompt": cfg.use_part_prompt,
        "use_part_color": cfg.use_part_color,
        "use_part_mr": cfg.use_part_mr,
        "use_part_all": cfg.use_part_all,
        "use_inject_image_feature": cfg.use_inject_image_feature,
        "use_llm_mr": cfg.use_llm_mr,
        "use_small_mr": cfg.use_small_mr,
        "use_mask_map": cfg.use_mask_map,
    }
    if unet_dir is None: 
        unet_dir = base_dir 
    text_encoder = CLIPTextModel.from_pretrained(base_dir, subfolder="text_encoder").to(weight_dtype).to(device)
    tokenizer = CLIPTokenizer.from_pretrained(base_dir, subfolder="tokenizer")
    feature_extractor = CLIPImageProcessor.from_pretrained(base_dir, subfolder="feature_extractor")
    vae = AutoencoderKL.from_pretrained(base_dir, subfolder="vae").to(weight_dtype).to(device)
    if not cfg.dino_path is None:
        dino_model = Dinov2Model.from_pretrained(cfg.dino_path).to(weight_dtype).to(device) 
    else: 
        dino_model = None
    scheduler = DDIMScheduler.from_pretrained(base_dir, subfolder="scheduler")
    unet = UNetDR2DConditionModel.from_pretrained(unet_dir, subfolder="unet").to(weight_dtype).to(device)
    scheduler = load_scheduler('ddim', cfg)
    
    pipeline = IDArbDiffusionPipeline(
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        vae=vae,
        unet=unet,
        safety_checker=None,
        scheduler=scheduler,
        additional_configs=additional_kwargs,
        dino_model=dino_model,
        **cfg.pipe_kwargs
    )
    return pipeline


def validate_objaverse(cfg, dataloader, pipeline, save_dir, weight_dtype, device, save_data_infos=False):
    pipeline.to(weight_dtype)
    pipeline.to(device)

    pipeline.set_progress_bar_config(disable=True)

    if cfg.enable_xformers_memory_efficient_attention:
        pipeline.enable_xformers_memory_efficient_attention()

    if cfg.seed is None:
        generator = None
    else:
        generator = torch.Generator(device=device).manual_seed(cfg.seed)
    
    nrow = cfg.validation_grid_nrow
    metrics_sum = {}
    for mode in ['multi', 'single']:
        metrics_sum[mode] = defaultdict(list)
    metrics_calc = MetricCalculator(cfg.metrics, device)
    
    all_data_infos = []
    for i, batch in enumerate(tqdm(dataloader)):
        # (B, Nv, 3, H, W), (B, Nv, ND, 3, H, W), (B, Nv, 3, H, W), (B, Nv, Nce)
        imgs_in, imgs_out, imgs_mask, task_ids = batch['imgs_in'], batch['imgs_out'], batch['imgs_mask'], batch['task_ids']
        cam_pose = batch['pose']
        data_infos = batch['data_infos']
        all_data_infos.append(data_infos)

        imgs_in, imgs_out = imgs_in.to(device).to(weight_dtype), imgs_out.to(device).to(weight_dtype)
        cam_pose = cam_pose.to(device).to(weight_dtype)
        imgs_mask = imgs_mask.to(device).to(weight_dtype)
        task_ids = task_ids.to(device)
        
        B, Nv, Nd, _, H, W = imgs_out.shape # batch_size, num_views, num_domains

        # (B ND) 3 H W
        imgs_out, imgs_in, imgs_mask, task_ids = imgs_out.flatten(0,2), imgs_in.flatten(0,1), imgs_mask.flatten(0,1), task_ids.flatten(0,2)

        imgs_pred = {}
        
        additional_data = batch
        
        
        #with torch.autocast("cuda"):

        for mode in ['multi', 'single']:
            if mode == 'single':
                Nv_ = 1
                cam_pose_ = rearrange(cam_pose, 'b t c -> (b t) 1 c')
            else:
                Nv_ = Nv
                cam_pose_ = cam_pose
            if cfg.wo_camera:
                cam_pose_ = None
            
            out = pipeline(
                imgs_in,
                task_ids,
                num_views=Nv_,
                cam_pose=cam_pose_,
                generator=generator,
                guidance_scale=1.0,
                output_type='pt',
                num_images_per_prompt=1,
                additional_data=additional_data,
                **cfg.pipe_validation_kwargs,
            ).images
            imgs_pred[mode] = out

            # calculate and collect metrics
            metrics = metrics_calc(out, imgs_out, imgs_mask)
            for k in metrics:
                v = torch.tensor(metrics[k], device=device)
                all_v = v
                # if k not in metrics_sum:
                #     metrics_sum[k] = []
                # metrics_sum[k].append(all_v.detach().cpu().numpy())
                metrics_sum[mode][k].append(all_v.detach().cpu().numpy())

        imgs_in = imgs_in.view(B, Nv, 1, 3, H, W).detach().cpu()
        imgs_out = split_data(imgs_out)
        imgs_out = imgs_out.view(B, Nv, Nd + 1, 3, H, W).detach().cpu()
        pred_multi = split_data(imgs_pred['multi']).view(B, Nv, Nd + 1, 3, H, W).detach().cpu()
        pred_single = split_data(imgs_pred['single']).view(B, Nv, Nd + 1, 3, H, W).detach().cpu()

        
        for j in range(B):
            object_id = data_infos[j][0].split('-')[0]
            gt_images = imgs_out[j]
            pred_images_multi = pred_multi[j]
            pred_images_single = pred_single[j]
            show_images = torch.stack([gt_images, pred_images_multi, pred_images_single], dim=0) #(3, Nv, 1+Nd, 3, H, W)
            show_images = show_images.flatten(0, 2) #(1*Nv*(1+Nd), 3, H, W)
            nrow = Nv * (Nd + 1)
            img_grid = make_grid(show_images, nrow=nrow, padding=1, value_range=(0, 1))
            os.makedirs(os.path.join(save_dir, 'validation_images'), exist_ok=True)
            save_path = os.path.join(save_dir, 'validation_images', f'{object_id}.png')
            save_image(img_grid, save_path)
            
            for k in range(len(data_infos[j])):
                object_id = data_infos[j][k].split('-')[0]
                render_id = data_infos[j][k].split('-')[1] 
                pred_multi_k = pred_multi[j, k] #(Nd+1, 3, H, W)
                pred_single_k = pred_single[j, k] #(Nd+1, 3, H, W)
                albedo_multi = pred_multi_k[0]
                normal_multi = pred_multi_k[1]
                metallic_multi = pred_multi_k[2] 
                roughness_multi = pred_multi_k[3] 
                albedo_single = pred_single_k[0]
                normal_single = pred_single_k[1]
                metallic_single = pred_single_k[2]
                roughness_single = pred_single_k[3]
                
                albedo_multi_dir = os.path.join(save_dir, 'results_output', 'multi', object_id, 'albedo')
                normal_multi_dir = os.path.join(save_dir, 'results_output', 'multi', object_id, 'normal')
                metallic_multi_dir = os.path.join(save_dir, 'results_output', 'multi', object_id, 'metallic')
                roughness_multi_dir = os.path.join(save_dir, 'results_output', 'multi', object_id, 'roughness') 
                albedo_single_dir = os.path.join(save_dir, 'results_output', 'single', object_id, 'albedo')
                normal_single_dir = os.path.join(save_dir, 'results_output', 'single', object_id, 'normal')
                metallic_single_dir = os.path.join(save_dir, 'results_output', 'single', object_id, 'metallic')
                roughness_single_dir = os.path.join(save_dir, 'results_output', 'single', object_id, 'roughness') 
                os.makedirs(albedo_multi_dir, exist_ok=True)
                os.makedirs(normal_multi_dir, exist_ok=True)
                os.makedirs(metallic_multi_dir, exist_ok=True)
                os.makedirs(roughness_multi_dir, exist_ok=True)
                os.makedirs(albedo_single_dir, exist_ok=True)
                os.makedirs(normal_single_dir, exist_ok=True)
                os.makedirs(metallic_single_dir, exist_ok=True)
                os.makedirs(roughness_single_dir, exist_ok=True) 
                
                save_image(albedo_multi, os.path.join(albedo_multi_dir, f'{render_id}.png'), value_range=(0, 1))
                save_image(normal_multi, os.path.join(normal_multi_dir, f'{render_id}.png'), value_range=(0, 1))
                save_image(metallic_multi, os.path.join(metallic_multi_dir, f'{render_id}.png'), value_range=(0, 1))
                save_image(roughness_multi, os.path.join(roughness_multi_dir, f'{render_id}.png'), value_range=(0, 1))
                save_image(albedo_single, os.path.join(albedo_single_dir, f'{render_id}.png'), value_range=(0, 1))
                save_image(normal_single, os.path.join(normal_single_dir, f'{render_id}.png'), value_range=(0, 1))
                save_image(metallic_single, os.path.join(metallic_single_dir, f'{render_id}.png'), value_range=(0, 1))
                save_image(roughness_single, os.path.join(roughness_single_dir, f'{render_id}.png'), value_range=(0, 1))
        #break  # for debug, only one batch

    metrics_log = {}
    for mode in ['multi', 'single']:
        for k in metrics_sum[mode]:
            m_value = np.concatenate(metrics_sum[mode][k])
            m_value = m_value[np.isfinite(m_value)]
            metrics_sum[mode][k] = m_value.mean().item()
            metrics_log[f'{mode}/{k}'] = metrics_sum[mode][k]

    with open(os.path.join(save_dir, 'validate_metrics.json'), 'w') as f:
        json.dump(metrics_log, f, indent=4)
    if save_data_infos: 
        with open(os.path.join(cfg.output_dir, 'validate_data_infos.json'), 'w') as f:
            json.dump(all_data_infos, f, indent=4)

    torch.cuda.empty_cache()
    print(metrics_log)


def main_objaverse(args):
    cfg = load_config(args.config)
    weight_dtype = torch.float32
    device = torch.device("cuda")
    if cfg.new_dataset:
        if args.use_data_info: 
            dataset = MyMVDataset(**cfg.validation_dataset)
            dataset.init_from_data_info(args.data_info_path)
        else:
            dataset = MyMVDataset(**cfg.validation_dataset)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=cfg.validation_batch_size, shuffle=False, num_workers=cfg.dataloader_num_workers, collate_fn=dataset.collate_fn
        )
    else:
        dataset = MVDataset(**cfg.validation_dataset)

        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=cfg.validation_batch_size, shuffle=False, num_workers=cfg.dataloader_num_workers
        )
    
    
    checkpoint_folders = [f for f in os.listdir(cfg.output_dir) if f.startswith('checkpoint') and os.path.isdir(os.path.join(cfg.output_dir, f))]
    checkpoint_folders.sort(key=lambda x: int(x.split('-')[-1]))
    checkpoint_folders.reverse()

    #checkpoint_folders = [checkpoint_folders[-1]]
    for ckpt_folder in checkpoint_folders:
        ckpt_num = int(ckpt_folder.split('-')[-1]) 
        print(f'Validating checkpoint {ckpt_num} ...') 
        save_dir = os.path.join(cfg.output_dir, f'validation-{ckpt_num}') 
        os.makedirs(save_dir, exist_ok=True)  
        pipeline = load_trained_model(cfg, cfg.idarb_path, weight_dtype, device, os.path.join(cfg.output_dir, ckpt_folder))
        validate_objaverse(cfg, dataloader, pipeline, save_dir, weight_dtype, device, save_data_infos=args.save_data_infos)


def main(args):
    cfg = load_config(args.config)
    weight_dtype = torch.float32
    device = torch.device("cuda")
    if args.use_data_info: 
        dataset = MyMVDataset(**cfg.validation_dataset)
        dataset.init_from_data_info(args.data_info_path)
    else:
        dataset = MyMVDataset(**cfg.validation_dataset)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg.validation_batch_size, shuffle=False, num_workers=cfg.dataloader_num_workers, collate_fn=dataset.collate_fn
    )

    save_dir = cfg.output_dir
    os.makedirs(save_dir, exist_ok=True) 
    pipeline = load_trained_model(cfg, cfg.idarb_path, weight_dtype, device, args.CKPT_DIR)
    print(f'Validating checkpoint {args.CKPT_DIR} ...')

    validate_objaverse(cfg, dataloader, pipeline, save_dir, weight_dtype, device, save_data_infos=args.save_data_infos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/MY_BEST.yaml')
    parser.add_argument('--dataset', type=str, default='test')
    parser.add_argument('--data_dir', type=str, default='/data1/sgl/ObjaverseRenderTest')
    parser.add_argument('--save_dir', type=str, default='/data1/sgl/TEST/TESTBEST')
    parser.add_argument('--data_info_path', type=str, default='./meta/validate_data_infos.json')
    parser.add_argument('--use_data_info', type=int, default=1)
    parser.add_argument('--save_data_infos', type=int, default=0)
    parser.add_argument('--CKPT_DIR', type=str, default='/data1/sgl/Mat-PMG-RESULTS/OBJAVERSE_RESULTS/IDARB_RESULTS/1_retrain_2_retrain_37-tt/checkpoint-8000')

    args = parser.parse_args()

    if args.dataset == 'objaverse':
        main_objaverse(args)
    else:
        main(args)
