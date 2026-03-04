from PIL import Image 
import os 
import numpy as np
import colorsys
import json
import matplotlib.pyplot as plt
import multiprocessing.dummy as mp
from tqdm import tqdm
import argparse

def generate_distinct_colors(n=50, shuffle=False):
    """
    生成 n 个区别明显的 RGB 颜色。
    原理：利用黄金分割率在 Hue (色相) 环上采样，保证相邻索引的颜色差异最大。
    """
    colors = []
    # 黄金分割比的共轭数，用来让色相分布最均匀且离散
    golden_ratio_conjugate = 0.618033988749895
    h = np.random.random() # 随机起始色相

    for i in range(n):
        h += golden_ratio_conjugate
        h %= 1.0
        
        # 为了进一步增加差异，我们可以扰动 Saturation (饱和度) 和 Value (亮度)
        # 避免生成的颜色虽然色相不同，但看起来都很亮或都很暗
        s = 0.5 + (i % 2) * 0.35 # 在 0.5 和 0.85 之间跳变
        v = 0.4 + (i % 2) * 0.4  # 在 0.4 和 0.8 之间跳变
        
        # HSV 转 RGB
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        
        # 转为 0-255 的整数
        colors.append([int(r * 255), int(g * 255), int(b * 255)])
    
    colors = np.array(colors, dtype=np.uint8)
    
    if shuffle:
        np.random.shuffle(colors)
        
    return colors

class GetMaskMap: 
    def __init__(self, mask_root, annotation_root, save_root, n_threads=8, use_confidence=False):  
        self.img_wh = (512, 512)
        self.mask_root = mask_root
        self.annotation_root = annotation_root
        self.save_root = save_root
        if not os.path.exists(save_root):
            os.makedirs(save_root)
        self.colors = generate_distinct_colors(40, shuffle=True)
        self.use_confidence = use_confidence
        self.n_threads = n_threads

    def get_one_mask_map(self, mask_dir, anno_path, save_path): 
        #处理一张图的mask map

        mask_map = np.zeros((self.img_wh[0], self.img_wh[1], 3), dtype=np.uint8) 

        if not os.path.exists(anno_path):
            print(f"Annotation file {anno_path} does not exist.")
        else:
            with open(anno_path, 'r') as f: 
                anno_data = json.load(f)

            mask_dict = {}
            for item in anno_data: 
                if self.use_confidence: 
                    if item['Confidence'] < 3:
                        continue
                mask_id = item['mask_id'] 
                mask_path = os.path.join(mask_dir, f"{mask_id}-mask.png")
                if not os.path.exists(mask_path):
                    continue
                mask = np.array(Image.open(mask_path)) > 0 
                mask_dict[mask_id] = mask 
            for idx, (mask_id, mask) in enumerate(mask_dict.items()): 
                color = self.colors[idx % len(self.colors)] 
                mask_map[mask] = color 
        #print(f"Saved mask map to {save_path}")
            
        mask_map_img = Image.fromarray(mask_map.astype(np.uint8))
        if not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path))
        mask_map_img.save(save_path)
        

    def parallel_run(self):
        with mp.Pool(processes=self.n_threads) as pool:
                # total 长度为任务总数
                # list() 的作用是驱动迭代器执行
                list(tqdm(
                    pool.imap(self.get_mask_maps, self.object_ids), 
                    total=len(self.object_ids),
                    desc="Get Mask Color Maps"
                ))

class GetMaskMapObjaverse(GetMaskMap):
    def __init__(self, data_root, n_threads=8, use_confidence=False):  
        mask_root = os.path.join(data_root, 'sam_llm', 'sam_masks')
        annotation_root = os.path.join(data_root, 'sam_llm', 'part_descriptions')
        if not use_confidence:
            save_root = os.path.join(data_root, 'sam_llm', 'mask_maps')
        else:
            save_root = os.path.join(data_root, 'sam_llm', 'mask_maps_limited')
        super().__init__(mask_root, annotation_root, save_root, n_threads, use_confidence)


        test_path = './meta/arb_test_list.txt'
        with open(test_path, 'r') as f: 
            lines = f.read().split()
            test_ids = [line.strip() for line in lines]
        train_path = './meta/pbr_train_list_new.txt'
        with open(train_path, 'r') as f: 
            lines = f.read().split()
            train_ids = [line.strip() for line in lines]
        object_ids = test_ids + train_ids
        object_ids.sort()
        #object_ids = test_ids
        self.object_ids = object_ids

    def get_mask_maps(self, object_id): 
        for idx in range(10):
            render_id = f'{idx:03d}_0001'
            mask_dir = os.path.join(self.mask_root, object_id, render_id)
            anno_path = os.path.join(self.annotation_root, object_id, f"{render_id}-annotation.json")
            save_path = os.path.join(self.save_root, object_id, f"{render_id}-mask_map.jpg")
            self.get_one_mask_map(mask_dir, anno_path, save_path)



if __name__ == "__main__": 
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_threads", default=8, type=int)
    parser.add_argument("--data_root", default='/home/shenguanlin/ObjaverseRender', type=str)
    args = parser.parse_args()
    getter = GetMaskMapObjaverse(args.data_root, n_threads=args.n_threads, use_confidence=0)
    getter.parallel_run()