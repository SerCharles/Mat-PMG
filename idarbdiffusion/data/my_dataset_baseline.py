from curses import meta
import os
import cv2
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



class MyDatasetBaseline(Dataset):
    def __init__(self,
        img_wh: Tuple[int, int],
        data_root: str,
        object_list: None,
        split: str = 'train',
        num_views: int = 3,
        num_samples: Optional[int] = None,
        mr_mode: str = 'Unit'
        ) -> None:
        self.pool_layer = nn.AvgPool2d(kernel_size=8, stride=8, padding=0)


        self.img_wh = tuple(img_wh)
        self.num_views = num_views
        self.split = split
        self.data_root = data_root
        self.bg_color = torch.from_numpy(np.array([1., 1., 1.], dtype=np.float32)) # white
        self.mr_mode = mr_mode #Unit: in a file; Separate: in two files


        with open('/data1/sgl/PP-Adapter/meta/pbr_train_list_new.txt', 'r') as f: 
            train_list = f.readlines()
        self.train_list = [l.strip() for l in train_list if l.strip()]
        self.train_list.sort()

        with open('/data1/sgl/PP-Adapter/meta/arb_test_list.txt', 'r') as f: 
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
    
    
    def init_from_data_info(self, img_wh, data_root, result_root, data_info_path, split: str = 'test', mr_mode: str = 'Unit'):
        self.pool_layer = nn.AvgPool2d(kernel_size=8, stride=8, padding=0)
        self.img_wh = tuple(img_wh)
        self.split = split
        self.data_root = data_root
        self.result_root = result_root
        self.bg_color = torch.from_numpy(np.array([1., 1., 1.], dtype=np.float32)) # white
        self.mr_mode = mr_mode #Unit: in a file; Separate: in two files

        with open(data_info_path, 'r') as f:
            data_infos = json.load(f) 
        self.data_infos = {}
        self.num_views = len(data_infos[0][0])        
        self.object_ids = []
        for i in range(len(data_infos)):
            for j in range(len(data_infos[i])):
                object_id = data_infos[i][j][0].split('-')[0]
                
                #测试
                if not os.path.exists(os.path.join(self.result_root, object_id)):
                    continue
                
                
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
    
    def load_mr_separate(self, metallic_path, roughness_path, mask):
        metallic = Image.open(metallic_path).convert('RGB') 
        metallic = np.array(metallic.resize(self.img_wh)).astype(np.float32) / 255. 
        metallic = metallic[:, :, 0]
        
        roughness = Image.open(roughness_path).convert('RGB') 
        roughness = np.array(roughness.resize(self.img_wh)).astype(np.float32) / 255. 
        roughness = roughness[:, :, 0] 
        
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
        
        data_infos = []
        mv_img_in, mv_img_out, mv_img_mask, mv_pred_img_out = [], [], [], []
        for render_id in render_ids: 
            data_info = '{}-{:03d}_0001'.format(object_id, render_id)
            image_path = os.path.join(self.data_root, 'render', object_id, 'rendering', "{:03d}_0001.jpg".format(render_id))
            albedo_path = os.path.join(self.data_root, 'render', object_id, 'albedo', "{:03d}_0001.jpg".format(render_id))
            mr_path = os.path.join(self.data_root, 'render', object_id, 'roughness_metallic', "{:03d}_0001.jpg".format(render_id))
            mask_path = os.path.join(self.data_root, 'render', object_id, 'mask', "{:03d}_0001.png".format(render_id))
            normal_path = os.path.join(self.data_root, 'render', object_id, 'normal', "{:03d}_0001.jpg".format(render_id))
            
            mask = self.load_mask(mask_path) # 1, H, W
            image = self.load_image(image_path, mask) # 3, H, W
            albedo = self.load_image(albedo_path, mask) # 3, H, W
            mr = self.load_mr(mr_path, mask) # 3, H, W
            normal = self.load_normal(normal_path, mask) # 3, H, W
            img_out = torch.stack([albedo, normal, mr], dim=0) # 3, 3, H, W
            
            data_infos.append(data_info)
            mv_img_in.append(image)
            mv_img_out.append(img_out)
            mv_img_mask.append(mask[None, ...])
            
            pred_albedo_path = os.path.join(self.result_root, object_id, 'albedo', "{:03d}_0001.jpg".format(render_id))
            pred_normal_path = os.path.join(self.result_root, object_id, 'normal', "{:03d}_0001.jpg".format(render_id)) 
            pred_albedo = self.load_image(pred_albedo_path, mask)
            if os.path.exists(pred_normal_path): 
                pred_normal = self.load_normal(pred_normal_path, mask)
            else: 
                pred_normal = torch.ones_like(normal) * 0.5 
            
            if self.mr_mode == 'Unit':
                pred_mr_path = os.path.join(self.result_root, object_id, 'roughness_metallic', "{:03d}_0001.jpg".format(render_id)) 
                if os.path.exists(pred_mr_path):
                    pred_mr = self.load_mr(pred_mr_path, mask)
                else: 
                    pred_mr = torch.ones_like(mr)
            else: 
                pred_metallic_path = os.path.join(self.result_root, object_id, 'metallic', "{:03d}_0001.jpg".format(render_id)) 
                pred_roughness_path = os.path.join(self.result_root, object_id, 'roughness', "{:03d}_0001.jpg".format(render_id)) 
                if os.path.exists(pred_metallic_path) and os.path.exists(pred_roughness_path): 
                    pred_mr = self.load_mr_separate(pred_metallic_path, pred_roughness_path, mask)
                else: 
                    pred_mr = torch.ones_like(mr)
            
            pred_img_out = torch.stack([pred_albedo, pred_normal, pred_mr], dim=0)
            mv_pred_img_out.append(pred_img_out)

            
        mv_img_in = torch.stack(mv_img_in, dim=0) # (V, 3, H, W)
        mv_img_out = torch.stack(mv_img_out, dim=0) # (V, 3, 3, H, W)
        mv_img_mask = torch.stack(mv_img_mask, dim=0) # (V, 1, H, W)
        mv_pred_img_out = torch.stack(mv_pred_img_out, dim=0)

        
        item = {
            'data_infos': data_infos, #(N, V)
            'imgs_in': mv_img_in, # (N, V, 3, H, W)
            'imgs_out': mv_img_out, # (N, V, 3, 3, H, W) (albedo, normal, mr)
            'imgs_mask': mv_img_mask, # (N, V, 1, H, W)
            'pred_imgs_out': mv_pred_img_out, # (N, V, 3, 3, H, W) (albedo, normal, mr)
        }
        return item 

    def collate_fn(self, batch):
        for b in batch:
            if b is None:
                batch.remove(b)
        if len(batch) == 0:
            return None
        data_infos = [b['data_infos'] for b in batch]
        imgs_in = torch.stack([b['imgs_in'] for b in batch], dim=0)
        imgs_out = torch.stack([b['imgs_out'] for b in batch], dim=0)
        imgs_mask = torch.stack([b['imgs_mask'] for b in batch], dim=0)
        pred_imgs_out = torch.stack([b['pred_imgs_out'] for b in batch], dim=0)
        


        item = {
            'data_infos': data_infos, #(N, V)
            'imgs_in': imgs_in, # (N, V, 3, H, W)
            'imgs_out': imgs_out, # (N, V, 3, 3, H, W) (albedo, normal, mr)
            'imgs_mask': imgs_mask, # (N, V, 1, H, W)
            'pred_imgs_out': pred_imgs_out, # (N, V, 3, 3, H, W) (albedo, normal, mr)
        }
        return item

