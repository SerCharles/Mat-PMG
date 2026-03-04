import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import json
from PIL import Image
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"


class MyDataset(Dataset):
    def __init__(self,
        data_dir: str,
        object_list: list = None,
        mode: str = 'train'
        ) -> None:
        self.data_dir = data_dir
        self.bg_color = np.array([1., 1., 1.], dtype=np.float32) # white

        with open('/data1/sgl/IDARB/meta/pbr_train_list_new.txt', 'r') as f: 
            train_list = f.readlines()
        self.train_list = [l.strip() for l in train_list if l.strip()]
        self.train_list.sort()

        with open('/data1/sgl/IDARB/meta/arb_test_list.txt', 'r') as f: 
            test_list = f.readlines()
        self.test_list = [l.strip() for l in test_list if l.strip()]
        self.test_list.sort()
        
        if not object_list is None:
            self.object_ids = object_list
        elif mode == 'train':
            self.object_ids = self.train_list
        else:
            self.object_ids = self.test_list
        print("loading ", len(self.object_ids), " objects in the dataset")



    def __len__(self):
        return len(self.object_ids) * 10
    
    def __getitem__(self, idx):
        object_id = self.object_ids[idx // 10]
        render_id = idx % 10
        image_path = os.path.join(self.data_dir, 'render', object_id, 'rendering', "{:03d}_0001.jpg".format(render_id))
        albedo_path = os.path.join(self.data_dir, 'render', object_id, 'albedo', "{:03d}_0001.jpg".format(render_id))
        mr_path = os.path.join(self.data_dir, 'render', object_id, 'roughness_metallic', "{:03d}_0001.jpg".format(render_id))
        normal_path = os.path.join(self.data_dir, 'render', object_id, 'position', "{:03d}_0001.jpg".format(render_id))
        mask_path = os.path.join(self.data_dir, 'render', object_id, 'mask', "{:03d}_0001.png".format(render_id))  


        image = np.array(Image.open(image_path)).astype(np.float32) / 255. 
        mask = np.array(Image.open(mask_path)).astype(np.float32) > 0 
        image = image * mask[:, :, None] + self.bg_color * (1 - mask[:, :, None])
        image = torch.from_numpy(image).permute(2, 0, 1).float()[None, ...] # 1, 3, H, W
        mask = torch.from_numpy(mask).float()[None, None, ...] # 1, 1, H, W
        task_ids = torch.tensor([0, 1, 2]).long()[None, ...] # (ND, ND)
        #pose = (np.log(1.5) - np.log(1.2))/(np.log(2.2)-np.log(1.2)) * torch.pi
        pose = 4
        mv_pose = torch.tensor([torch.tensor(0), torch.tensor(0), pose, torch.tensor(0)])[None, ...] # 1, 4 


        
        item = {
            'imgs_in': image, # (1, 3, H, W)
            # 'imgs_out': img_tensors_out, # (Nd, 3, H, W) (albedo, normal, mr)
            'imgs_mask': mask, # (1, 1, H, W)
            'task_ids': task_ids, # (ND, ND)
            'pose': mv_pose,
        }

        item['data_name'] = '{}-{}'.format(object_id, render_id) # filename
        
        return item
