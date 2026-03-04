from cgitb import small
from curses import meta
import os
import cv2
import csv
import json
import gzip
import numpy as np
from PIL import Image
import random
from typing import Literal, Tuple, Optional, Any
from tqdm import tqdm


import test
import torch
import torch.nn as nn
from torch.utils.data import Dataset

def mr_to_word(value, type_='metallic'):
    metallic_categories = ['non_metallic', 'mixed_or_rust_metal', 'others', 'metallic']
    roughness_categories = ['specular', 'smooth', 'medium', 'rough', 'extreme_rough']
    metallic_ranges = {'non_metallic': [0.0, 0.1], 'mixed_or_rust_metal': [0.1, 0.5], 'others': [0.5, 0.9], 'metallic': [0.9, 1.0]}
    roughness_ranges = {'specular': [0.0, 0.1], 'smooth': [0.1, 0.3], 'medium': [0.3, 0.5], 'rough': [0.5, 0.7], 'extreme_rough': [0.7, 1.0]}
    if type_ == 'metallic':
        ranges = metallic_ranges 
        categories = metallic_categories 
    else: 
        ranges = roughness_ranges 
        categories = roughness_categories 
    for i in range(len(categories)):
        s = ranges[categories[i]][0]
        t = ranges[categories[i]][1]
        if value >= s and value <= t:  
            id_ = i         
            label_ = categories[i]
            break         
    return label_

def generate_clip_description(feature, color, material, roughness, metallic, use_predicted_prompt=True):
    color_desc = f"The color is {color}."
    if use_predicted_prompt:
        mr_desc = f"The material is {material}, with {roughness} and {metallic} surface properties."
    else:
        mr_desc = f"The material is {material}."
    total_desc = f"{feature} {color_desc} {mr_desc}"
    return feature, color_desc, mr_desc, total_desc
    

class MyMVDatasetBase(Dataset):
    def __init__(self,
        img_wh: Tuple[int, int],
        data_root: str,
        num_views: int = 3,
        confidence_threshold: bool = False,
        use_predicted_prompt: bool = True
        ) -> None:
        self.pool_layer = nn.AvgPool2d(kernel_size=8, stride=8, padding=0)
        self.img_wh = tuple(img_wh)
        self.num_views = num_views
        self.data_root = data_root
        self.bg_color = torch.from_numpy(np.array([1., 1., 1.], dtype=np.float32)) # white
        self.confidence_threshold = confidence_threshold
        self.use_predicted_prompt = use_predicted_prompt
    

    def load_mask(self, path):
        #读取mask
        mask = Image.open(path).convert('L')
        mask = np.array(mask.resize(self.img_wh))
        mask = (mask > 128).astype(np.float32) # [H, W] 
        mask = torch.from_numpy(mask).float() # H, W
        return mask
        
    
    def load_image(self, path, mask):
        #读取渲染图像+albedo
        img = Image.open(path).convert('RGB')
        img = np.array(img.resize(self.img_wh))
        img = img.astype(np.float32) / 255. # [0, 1]
        img = torch.from_numpy(img).float() # H, W, 3
        img = img * mask[:, :, None] + self.bg_color * (1 - mask[:, :, None])
        img = img.permute(2, 0, 1).float() # 3, H, W
        return img 
    
    def load_image_dinov2(self, image_path, mask_path):
        dino_wh = (448, 448)
        mask = Image.open(mask_path).convert('L')
        mask = np.array(mask.resize(dino_wh))
        mask = (mask > 128).astype(np.float32) # [H, W] 
        mask = torch.from_numpy(mask).float() # H, W
        
        img = Image.open(image_path).convert('RGB')
        img = np.array(img.resize(dino_wh))
        img = img.astype(np.float32) / 255. # [0, 1]
        img = torch.from_numpy(img).float() # H, W, 3
        img = img * mask[:, :, None] + self.bg_color * (1 - mask[:, :, None])
        img = img.permute(2, 0, 1).float() # 3, H, W
        return img, mask
    
    def load_mr(self, path, mask):
        #读取roughness+metallic
        mr = Image.open(path).convert('RGB')
        mr = np.array(mr.resize(self.img_wh))
        mr = mr.astype(np.float32) / 255. # [0, 1]
        roughness = mr[:, :, 1]  
        metallic = mr[:, :, 2] 
        
        #idarb需要MRO 
        zeros = np.zeros_like(roughness) 
        new_mr = np.stack([metallic, roughness, zeros], axis=-1) # H, W, 3 
        new_mr = torch.from_numpy(new_mr).float() # H, W, 3
        new_mr = new_mr * mask[:, :, None] + self.bg_color * (1 - mask[:, :, None]) 
        new_mr = new_mr.permute(2, 0, 1).float() # 3, H, W 
        return new_mr
    
    def load_normal(self, path, mask): 
        #读取法线
        def blender2midas(img_o):
            '''Blender: 右下内
            midas: 左上外
            '''
            img = img_o.copy()
            img[..., 0] = -img_o[..., 0]
            img[..., 1] = -img_o[..., 1]
            img[..., 2] = -img_o[..., 2]
            return img
        

        
        normal = Image.open(path).convert('RGB')
        normal = np.array(normal.resize(self.img_wh))
        normal = normal.astype(np.float32) / 255.0 * 2.0 - 1.0 
        
        normal_norm = (np.linalg.norm(normal, 2, axis=-1, keepdims= True))
        normal = normal / (normal_norm + 1e-6)
        normal = np.nan_to_num(normal, nan=-1.)

        normal_save = blender2midas(normal)
        normal_save = np.clip((normal_save + 1.)/2., 0., 1.)

        normal_save = torch.from_numpy(normal_save).float() # H, W, 3
        normal_save = normal_save * mask[:, :, None] + self.bg_color * (1 - mask[:, :, None])
        normal_save = normal_save.permute(2, 0, 1).float() # 3, H, W 
        return normal_save

    def cartesian_to_spherical(self, xyz):
        ptsnew = np.hstack((xyz, np.zeros(xyz.shape)))
        xy = xyz[:,0]**2 + xyz[:,1]**2
        z = np.sqrt(xy + xyz[:,2]**2)
        theta = np.arctan2(np.sqrt(xy), xyz[:,2]) # for elevation angle defined from Z-axis down
        #ptsnew[:,4] = np.arctan2(xyz[:,2], np.sqrt(xy)) # for elevation angle defined from XY-plane up
        azimuth = np.arctan2(xyz[:,1], xyz[:,0])
        return np.array([theta, azimuth, z])


    def get_pose(self, pose_path):
        bcam2world = np.load(pose_path) 
        #cam2world = self.blender_to_open3d_camera(bcam2world)
        zeros = np.array([0.0, 0.0, 0.0, 1.0])
        cam2world = np.concatenate((bcam2world, zeros.reshape(1, 4)), axis=0)
        
        origin = cam2world[:3, -1]
        theta_target, azimuth_target, z_target = self.cartesian_to_spherical(origin[None, :])
        if z_target.item() < 1.2 or z_target.item() > 2.2:
            z_target = np.clip(z_target.item(), 1.2, 2.2)
        target_T = torch.tensor([theta_target.item(), azimuth_target.item(), (np.log(z_target.item()) - np.log(1.2))/(np.log(2.2)-np.log(1.2)) * torch.pi, torch.tensor(0)])
        assert torch.all(target_T <= torch.pi) and torch.all(target_T >= -torch.pi)
        return target_T, cam2world


    def average_pool_mask(self, old_mask):
        '''
        把256*256的mask average pool到32*32，输出尺寸和原版一样(B, 1, H, W)或者(1, H, W)或者(H, W)
        '''
        old_shape = len(old_mask.shape)
        if old_shape == 2:
            old_mask = old_mask.unsqueeze(0).unsqueeze(0)
        elif old_shape == 3:
            old_mask = old_mask.unsqueeze(0)
        assert len(old_mask.shape) == 4 
        old_mask = old_mask.float()
        output_mask = self.pool_layer(old_mask)
        if old_shape == 3:
            output_mask = output_mask[0]
        elif old_shape == 2:
            output_mask = output_mask[0, 0]
        return output_mask


    def collate_fn(self, batch):
        for b in batch:
            if b is None:
                batch.remove(b)
        if len(batch) == 0:
            return None
        data_infos = [b['data_infos'] for b in batch]
        total_descs = [b['total_descs'] for b in batch]
        imgs_in = torch.stack([b['imgs_in'] for b in batch], dim=0)
        if 'imgs_out' in batch[0]:
            imgs_out = torch.stack([b['imgs_out'] for b in batch], dim=0)
        else:
            imgs_out = None
        imgs_mask = torch.stack([b['imgs_mask'] for b in batch], dim=0)
        imgs_mask_pooled = torch.stack([b['imgs_mask_pooled'] for b in batch], dim=0)
        dino_images = torch.stack([b['dino_images'] for b in batch], dim=0)
        task_ids = torch.stack([b['task_ids'] for b in batch], dim=0)
        pose = torch.stack([b['pose'] for b in batch], dim=0)
        
        llm_mr = torch.stack([b['llm_mr'] for b in batch], dim=0)
        llm_mask = torch.stack([b['llm_mask'] for b in batch], dim=0)
        llm_mask_pooled = torch.stack([b['llm_mask_pooled'] for b in batch], dim=0)
        
        small_mrs = torch.stack([b['small_mr'] for b in batch], dim=0)
        small_mr_masks = torch.stack([b['small_mr_mask'] for b in batch], dim=0)
        mask_label_maps = torch.stack([b['mask_label_maps'] for b in batch], dim=0)

        
        #需要补全成最大的K
        B = len(batch)
        Nv = len(batch[0]['feature_descs'])
        max_k = 0
        for b in range(B):
            for v in range(Nv):
                if len(batch[b]['feature_descs'][v]) > max_k:
                    max_k = len(batch[b]['feature_descs'][v])
        padding_desc = 'No description'
        padding_mask = torch.zeros((1, self.img_wh[0], self.img_wh[1])).float()
        padding_mask_pool = torch.zeros((1, self.img_wh[0] // 8, self.img_wh[1] // 8)).float()
        
        if max_k > 0:
            feature_descs = []
            color_descs = []
            mr_descs = []
            part_descs = []
            llm_part_masks = []
            llm_part_masks_pooled = []
            for b in batch: 
                feature_descs_b = []
                color_descs_b = []
                mr_descs_b = []
                part_descs_b = []
                llm_part_masks_b = []
                llm_part_masks_pooled_b = []
                for v in range(len(b['feature_descs'])):
                    feature_descs_ = b['feature_descs'][v]
                    color_descs_ = b['color_descs'][v]
                    mr_descs_ = b['mr_descs'][v]
                    part_descs_ = b['part_descs'][v]
                    
                    masks_ = b['llm_part_masks'][v]
                    masks_pooled_ = b['llm_part_masks_pooled'][v]
                    assert len(feature_descs_) == len(color_descs_) == len(mr_descs_) == len(masks_) == len(masks_pooled_)
                    k = len(feature_descs_)
                    assert k <= max_k
                    for idx in range(max_k - k):
                        feature_descs_.append(padding_desc)
                        color_descs_.append(padding_desc)
                        mr_descs_.append(padding_desc)
                        part_descs_.append(padding_desc)
                        masks_.append(padding_mask)
                        masks_pooled_.append(padding_mask_pool)
                    masks_ = torch.stack(masks_, dim=0) 
                    masks_pooled_ = torch.stack(masks_pooled_, dim=0)
                    
                    feature_descs_b.append(feature_descs_)
                    color_descs_b.append(color_descs_)
                    mr_descs_b.append(mr_descs_)
                    part_descs_b.append(part_descs_)
                    llm_part_masks_b.append(masks_)
                    llm_part_masks_pooled_b.append(masks_pooled_)
                llm_part_masks_b = torch.stack(llm_part_masks_b, dim=0)
                llm_part_masks_pooled_b = torch.stack(llm_part_masks_pooled_b, dim=0)
                
                feature_descs.append(feature_descs_b)
                color_descs.append(color_descs_b)
                mr_descs.append(mr_descs_b)
                part_descs.append(part_descs_b)
                
                llm_part_masks.append(llm_part_masks_b)
                llm_part_masks_pooled.append(llm_part_masks_pooled_b)
            llm_part_masks = torch.stack(llm_part_masks, dim=0)
            llm_part_masks_pooled = torch.stack(llm_part_masks_pooled, dim=0)
        else: 
            feature_descs = color_descs = mr_descs = part_descs = None 
            llm_part_masks = None 
            llm_part_masks_pooled = None

        item = {
            'data_infos': data_infos, #(N, V)
            'imgs_in': imgs_in, # (N, V, 3, H, W)
            'imgs_out': imgs_out, # (N, V, 3, 3, H, W) (albedo, normal, mr)
            'imgs_mask': imgs_mask, # (N, V, 1, H, W)
            'imgs_mask_pooled': imgs_mask_pooled, # (N, V, 1, 32, 32)
            'dino_images': dino_images,
            'task_ids': task_ids, # (N, V, 3)
            'pose': pose, # (N, V, 4),
            'total_descs': total_descs, #(N, V, 77, 1024)
            'feature_descs': feature_descs, #(N, V, K, 77, 1024)
            'color_descs': color_descs, #(N, V, K, 77, 1024)
            'mr_descs': mr_descs, #(N, V, K, 77, 1024)
            'part_descs': part_descs, #(N, V, K, 77, 1024)
            'llm_part_masks': llm_part_masks, #(N, V, K, 1, H, W)
            'llm_part_masks_pooled': llm_part_masks_pooled, #(N, V, K, 1, H // 8, W // 8)
            'llm_mask': llm_mask,  # (N, V, 1, H, W)
            'llm_mask_pooled': llm_mask_pooled, # (N, V, 1, H // 8, W // 8)
            'llm_mr': llm_mr, # (N, V, 3, H, W),
            'small_mr': small_mrs, # (N, V, 3, H, W)
            'small_mr_mask': small_mr_masks, # (N, V, 1, H, W),
            'mask_label_maps': mask_label_maps, # (N, V, 3, H, W)
        }
        return item


class MyMVDataset(MyMVDatasetBase):
    def __init__(self,
        img_wh: Tuple[int, int],
        data_root: str,
        object_list: None,
        split: str = 'train',
        num_views: int = 3,
        num_samples: Optional[int] = None,
        confidence_threshold: int = 3,
        use_predicted_prompt: bool = True
        ) -> None:

        super().__init__(img_wh, data_root, num_views, confidence_threshold, use_predicted_prompt)

        self.split = split
        self.prompt_dict = {}
        with open('meta/Cap3D_automated_Objaverse_full.csv', 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                self.prompt_dict[row[0]] = row[1]

        with open('meta/pbr_train_list_new.txt', 'r') as f: 
            train_list = f.readlines()
        self.train_list = [l.strip() for l in train_list if l.strip()]
        self.train_list.sort()

        with open('meta/arb_test_list.txt', 'r') as f: 
            test_list = f.readlines()
        self.test_list = [l.strip() for l in test_list if l.strip()]
        self.test_list.sort()
        
        if object_list is not None:
            self.object_ids = object_list
        elif self.split == 'train':
            self.object_ids = self.train_list
        else:
            self.object_ids = self.test_list
        if num_samples is not None:
            self.object_ids = self.object_ids[:num_samples] #用于test_training
        self.data_infos = None
        print("loading ", len(self.object_ids), " objects in the dataset, each with {} views".format(self.num_views))
    
    
    def init_from_data_info(self, data_info_path: str) -> None:
        with open(data_info_path, 'r') as f:
            data_infos = json.load(f) 
        self.data_infos = {}
        self.num_views = len(data_infos[0][0])        
        self.object_ids = []
        for i in range(len(data_infos)):
            for j in range(len(data_infos[i])):
                object_id = data_infos[i][j][0].split('-')[0]
                self.object_ids.append(object_id)  
                render_ids = [] 
                for sub_item in data_infos[i][j]:
                    render_id = int(sub_item.split('-')[1].split('_')[0])
                    render_ids.append(render_id)
                render_ids.sort() 
                self.data_infos[object_id] = render_ids
        
    def __len__(self):
        if self.num_views > 1:
            return len(self.object_ids) 
        else:
            return len(self.object_ids) * 10
    
    def process_annotation_file(self, object_id, render_id):
        '''
        把标注的文本+SAM mask信息组合成：
        1.文本数组，每个数组代表每个part的文字描述
        2.单一mask数组：每个1 * H * W，每个part的子mask
        3.整体mask，1 * H * W，llm标注的整体mask
        4.mr信息，3 * H * W，代表llm标注的整体图
        当且仅当annotation和mask都对得上，才提供这些信息
        '''
        anno_path = os.path.join(self.data_root, 'sam_llm', 'part_descriptions_resorted', object_id, "{:03d}_0001-annotation.json".format(render_id))
        submask_dir = os.path.join(self.data_root, 'sam_llm', 'sam_masks', object_id, "{:03d}_0001".format(render_id))
        
        feature_strs = []
        color_strs = []
        mr_strs = []
        part_strs = []
        single_masks = []
        full_mask = torch.zeros(self.img_wh, dtype=torch.bool)
        mr = torch.zeros((3, self.img_wh[0], self.img_wh[1]), dtype=torch.float32) 
        if not os.path.exists(anno_path) or not os.path.exists(submask_dir):
            return [], [], [], [], [], full_mask[None, ...].float(), mr.float()
        
        with open(anno_path, 'r') as f:
            anno_info = json.load(f)
        for item in anno_info: 
            mask_id = item['mask_id'] 
            mask_path = os.path.join(submask_dir, f"{mask_id}-mask.png")
            try: 
                mask = Image.open(mask_path).convert('L').resize((self.img_wh)) # 读取mask图像
                mask = torch.from_numpy(np.array(mask)) > 0
                assert mask.sum() > 0
                
            except:
                continue
            
            try: 
                confidence = int(item['Confidence'])
                if self.confidence_threshold:
                    if confidence <= 2:
                        continue

                feature_str = item['Feature']  # 获取特征字符串
                material_str = item['Material']  # 获取材质字符串 
                color_str = item['Color']  # 获取颜色字符串 
                metallic_value = float(item['MetallicValue'])
                roughness_value = float(item['RoughnessValue'])
                metallic_str = mr_to_word(metallic_value, type_='metallic')  
                roughness_str = mr_to_word(roughness_value, type_='roughness')
                
                
                feature_str, color_str, mr_str, part_str = generate_clip_description(feature_str, color_str, material_str, roughness_str, metallic_str, self.use_predicted_prompt)
                #desc_str = "{}, with {} color, made of {}, {} and {}.".format(feature_str, color_str, material_str, metallic_str, roughness_str)
            except:
                continue
            current_mask = (~full_mask) & mask 
            full_mask = full_mask | current_mask 
            mr[1, :, :] += roughness_value * current_mask.float() 
            mr[2, :, :] += metallic_value * current_mask.float()  
            single_masks.append(current_mask[None, ...].float()) 
            
            feature_strs.append(feature_str)
            color_strs.append(color_str)
            mr_strs.append(mr_str)
            part_strs.append(part_str)
        full_mask = full_mask[None, ...].float() #1, H, W
        mr = (mr * full_mask + (1 - full_mask) * self.bg_color[..., None, None]).float()
        return feature_strs, color_strs, mr_strs, part_strs, single_masks, full_mask, mr

    def process_annotation_file_total(self, object_id, render_id):
        anno_path = os.path.join(self.data_root, 'sam_llm', 'total_descriptions', object_id, "{:03d}_0001-annotation.json".format(render_id))
        try: 
            with open(anno_path, 'r') as f: 
                anno_data = json.load(f)
                prompt = anno_data['Feature']
        except: 
            if object_id in self.prompt_dict: 
                if self.prompt_dict[object_id] is not None and self.prompt_dict[object_id] != '':
                    prompt = self.prompt_dict[object_id]
                else: 
                    prompt = 'empty description'
            else: 
                prompt = 'empty description'
        return prompt 
    

        
    def __getitem__(self, idx): 
        if self.data_infos is not None: 
            object_id = self.object_ids[idx]
            render_ids = self.data_infos[object_id]
            assert len(render_ids) == self.num_views
        elif self.num_views == 1: 
            object_id = self.object_ids[idx // 10] 
            render_ids = [idx % 10] 
        else: 
            object_id = self.object_ids[idx] 
            render_ids = random.sample(range(10), self.num_views) 
            render_ids.sort()
        
        data_infos, prompts = [], []
        mv_img_in, mv_img_out, mv_img_mask, mv_task_ids, mv_pose, mv_img_mask_pooled = [], [], [], [], [], []
        total_descs, feature_descs, color_descs, mr_descs, part_descs, llm_part_masks, llm_masks, llm_mrs, llm_part_masks_pooled = [], [], [], [], [], [], [], [], []
        dino_images = []
        small_mrs, small_mr_masks = [], []
        mask_label_maps = []
        for render_id in render_ids: 
            data_info = '{}-{:03d}_0001'.format(object_id, render_id)
            image_path = os.path.join(self.data_root, 'render', object_id, 'rendering', "{:03d}_0001.jpg".format(render_id))
            albedo_path = os.path.join(self.data_root, 'render', object_id, 'albedo', "{:03d}_0001.jpg".format(render_id))
            mr_path = os.path.join(self.data_root, 'render', object_id, 'roughness_metallic', "{:03d}_0001.jpg".format(render_id))
            mask_path = os.path.join(self.data_root, 'render', object_id, 'mask', "{:03d}_0001.png".format(render_id))
            normal_path = os.path.join(self.data_root, 'render', object_id, 'normal', "{:03d}_0001.jpg".format(render_id))
            pose_path = os.path.join(self.data_root, 'render', object_id, 'pose', "{:03d}_0001.npy".format(render_id))
            
            pose, cam2world = self.get_pose(pose_path) #4
            mask = self.load_mask(mask_path) # 1, H, W
            image = self.load_image(image_path, mask) # 3, H, W
            albedo = self.load_image(albedo_path, mask) # 3, H, W
            mr = self.load_mr(mr_path, mask) # 3, H, W
            normal = self.load_normal(normal_path, mask) # 3, H, W
            img_out = torch.stack([albedo, normal, mr], dim=0) # 3, 3, H, W
            task_ids = torch.tensor([0, 1, 2]).long()
            pooled_mask = self.average_pool_mask(mask)
            
            dino_image, _ = self.load_image_dinov2(image_path, mask_path)
            dino_images.append(dino_image)
            
            if object_id in self.prompt_dict: 
                if self.prompt_dict[object_id] is not None and self.prompt_dict[object_id] != '':
                    prompt = self.prompt_dict[object_id]
                else: 
                    prompt = 'empty description'
            else: 
                prompt = 'empty description'
            prompts.append(prompt)
            data_infos.append(data_info)
            mv_img_in.append(image)
            mv_img_out.append(img_out)
            mv_img_mask.append(mask[None, ...])
            mv_task_ids.append(task_ids)
            mv_pose.append(pose)
            mv_img_mask_pooled.append(pooled_mask[None, ...])
            
            total_desc = self.process_annotation_file_total(object_id, render_id)
            feature_desc, color_desc, mr_desc, part_desc, llm_part_mask, llm_mask, llm_mr = self.process_annotation_file(object_id, render_id)
            assert len(feature_desc) == len(color_desc) == len(mr_desc) == len(llm_part_mask) == len(part_desc)
            
            llm_part_mask_pooled = [self.average_pool_mask(mask) for mask in llm_part_mask]
            feature_descs.append(feature_desc)
            color_descs.append(color_desc)
            mr_descs.append(mr_desc)
            part_descs.append(part_desc)
            total_descs.append(total_desc)
            llm_part_masks.append(llm_part_mask)
            llm_masks.append(llm_mask)
            llm_mrs.append(llm_mr)
            llm_part_masks_pooled.append(llm_part_mask_pooled)
            
            small_mr_path = os.path.join(self.data_root, 'sam_llm', 'small_mr', object_id, 'roughness_metallic', "{:03d}_0001.jpg".format(render_id))
            small_mr_mask_path = os.path.join(self.data_root, 'sam_llm', 'small_mr', object_id, 'mask', "{:03d}_0001.png".format(render_id)) 
            if not os.path.exists(small_mr_path) or not os.path.exists(small_mr_mask_path):
                small_mr_mask = torch.zeros((1, self.img_wh[0], self.img_wh[1]), dtype=torch.float32)
                small_mr = torch.ones((3, self.img_wh[0], self.img_wh[1]), dtype=torch.float32)
            else: 
                small_mr_mask = self.load_mask(small_mr_mask_path)
                small_mr = self.load_mr(small_mr_path, small_mr_mask) 
            small_mrs.append(small_mr)
            if len(small_mr_mask.shape) == 2:
                small_mr_mask = small_mr_mask[None, ...]
            small_mr_masks.append(small_mr_mask)
            
            mask_label_path = os.path.join(self.data_root, 'sam_llm', 'mask_maps', object_id, "{:03d}_0001.jpg".format(render_id))
            if not os.path.exists(mask_label_path):
                mask_label_map = torch.zeros((3, self.img_wh[0], self.img_wh[1]), dtype=torch.float32) 
            else: 
                mask_label_map = Image.open(mask_label_path).convert('RGB')
                mask_label_map = np.array(mask_label_map.resize(self.img_wh))
                mask_label_map = mask_label_map.astype(np.float32) / 255. # [0, 1]
                mask_label_map = torch.from_numpy(mask_label_map).float() # H, W, 3
                mask_label_map = mask_label_map.permute(2, 0, 1).float() # 3, H, W 
            mask_label_maps.append(mask_label_map)
            
        mv_img_in = torch.stack(mv_img_in, dim=0) # (V, 3, H, W)
        mv_img_out = torch.stack(mv_img_out, dim=0) # (V, 3, 3, H, W)
        mv_img_mask = torch.stack(mv_img_mask, dim=0) # (V, 1, H, W)
        mv_img_mask_pooled = torch.stack(mv_img_mask_pooled, dim=0)
        mv_task_ids = torch.stack(mv_task_ids, dim=0) # (V, 3)
        mv_pose = torch.stack(mv_pose, dim=0) # (V, 4)
        
        dino_images = torch.stack(dino_images, dim=0) #(V, 3, 448, 448)
        
        llm_masks = torch.stack(llm_masks, dim=0) #(V, 1, H, W)
        llm_mrs = torch.stack(llm_mrs, dim=0) #(V, 3, H, W)
        llm_masks_pooled = self.average_pool_mask(llm_masks)
        
        small_mrs = torch.stack(small_mrs, dim=0) #(V, 3, H, W)
        small_mr_masks = torch.stack(small_mr_masks, dim=0) #(V, 1, H, W)
        mask_label_maps = torch.stack(mask_label_maps, dim=0) #(V, 3, H, W)

        item = {
            'data_infos': data_infos, #(N, V)
            'imgs_in': mv_img_in, # (N, V, 3, H, W)
            'imgs_out': mv_img_out, # (N, V, 3, 3, H, W) (albedo, normal, mr)
            'imgs_mask': mv_img_mask, # (N, V, 1, H, W)
            'imgs_mask_pooled': mv_img_mask_pooled, #(N, V, 1, 32, 32)
            'dino_images': dino_images,
            'task_ids': mv_task_ids, # (N, V, 3)
            'pose': mv_pose, # (N, V, 4),\
            'total_descs': total_descs,
            'feature_descs': feature_descs,
            'color_descs': color_descs,
            'mr_descs': mr_descs,
            'part_descs': part_descs,
            'llm_part_masks': llm_part_masks,
            'llm_part_masks_pooled': llm_part_masks_pooled,
            'llm_mask': llm_masks, 
            'llm_mask_pooled': llm_masks_pooled,
            'llm_mr': llm_mrs,
            'small_mr': small_mrs,
            'small_mr_mask': small_mr_masks,
            'mask_label_maps': mask_label_maps,
        }
        return item 

