from PIL import Image 
import os 
import numpy as np
import colorsys
import json
import matplotlib.pyplot as plt
import multiprocessing.dummy as mp
from tqdm import tqdm
import argparse

class ResortMasks:
    def __init__(self, mask_root, annotation_root, target_root, n_threads=8, threshold=20): 
        self.mask_root = mask_root
        self.annotation_root = annotation_root
        self.target_root = target_root
        self.n_threads = n_threads
        self.threshold = threshold
        test_path = '/home/shenguanlin/SAM/meta/arb_test_list.txt'
        with open(test_path, 'r') as f: 
            lines = f.read().split()
            test_ids = [line.strip() for line in lines]
        train_path = '/home/shenguanlin/SAM/meta/pbr_train_list_new.txt'
        with open(train_path, 'r') as f: 
            lines = f.read().split()
            train_ids = [line.strip() for line in lines]
        object_ids = test_ids + train_ids
        object_ids.sort()
        self.object_ids = object_ids


        self.result_dict = {}
    
    def process_one_item(self, object_id):
        for ii in range(10):
            render_id = f'{ii:03d}_0001'
            mask_dir = os.path.join(self.mask_root, object_id, render_id) 
            anno_path = os.path.join(self.annotation_root, object_id, f"{render_id}-annotation.json")
            if not os.path.exists(anno_path) or not os.path.isdir(mask_dir):
                continue

            target_dir = os.path.join(self.target_root, object_id)
            os.makedirs(target_dir, exist_ok=True)
            target_path = os.path.join(target_dir, f"{render_id}-annotation.json")
            with open(anno_path, 'r') as f: 
                anno_data = json.load(f) 

            if len(anno_data) <= self.threshold: 
                #直接暴力复制
                os.system(f'cp {anno_path} {target_path}') 
            else: 
                #按照mask大小进行筛选，排序
                for item in anno_data: 
                    mask_id = item['mask_id']
                    mask_path = os.path.join(mask_dir, f"{mask_id}-mask.png")
                    if not os.path.exists(mask_path):
                        item['mask_area'] = 0
                        continue
                    mask_img = Image.open(mask_path).convert('L') 
                    mask_np = np.array(mask_img) > 0
                    area = np.sum(mask_np)
                    item['mask_area'] = int(area)
                anno_data.sort(key=lambda x: x['mask_area'], reverse=True) 
                total_area = sum([item['mask_area'] for item in anno_data]) 
                old_num = len(anno_data)
                #只保留前threshold个
                anno_data = anno_data[:self.threshold] 
                cutting_area = sum([item['mask_area'] for item in anno_data])
                new_num = len(anno_data)
                with open(target_path, 'w') as f: 
                    json.dump(anno_data, f, indent=4)
                print(f"Resorted and saved annotation for {object_id}-{render_id}, save masks: {new_num}/{old_num}, area ratio: {cutting_area/total_area:.4f}")
                key = f'{object_id}-{render_id}'
                self.result_dict[key] = (total_area, cutting_area)
            

    def allocate_results(self): 
        final_total_area = 0 
        final_cutting_area = 0
        cutting_masks = len(self.result_dict)
        for key in sorted(self.result_dict.keys()): 
            total_area, cutting_area = self.result_dict[key]

            final_total_area += total_area
            final_cutting_area += cutting_area 
        result = {'cutting_masks': cutting_masks,
                  'area_ratio': final_cutting_area / final_total_area}
        print(f"Total cutting masks: {cutting_masks}")
        with open('resort_mask.json', 'w') as f:
            json.dump(result, f, indent=4)

    def parallel_run(self):
        with mp.Pool(processes=self.n_threads) as pool:
                # total 长度为任务总数
                # list() 的作用是驱动迭代器执行
                list(tqdm(
                    pool.imap(self.process_one_item, self.object_ids), 
                    total=len(self.object_ids),
                    desc="Get Mask Nums"
                ))
        self.allocate_results()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation_dir", default='/home/shenguanlin/ObjaverseRender/sam_llm/part_descriptions', type=str)
    parser.add_argument("--mask_dir", default='/home/shenguanlin/ObjaverseRender/sam_llm/sam_masks', type=str)
    parser.add_argument("--target_dir", default='/home/shenguanlin/ObjaverseRender/sam_llm/part_descriptions_resorted', type=str)
    parser.add_argument("--n_threads", default=8, type=int)
    parser.add_argument("--mask_num_threshold", default=20, type=int)
    args = parser.parse_args()

    resorter = ResortMasks(args.mask_dir, args.annotation_dir, args.target_dir, n_threads=args.n_threads, threshold=args.mask_num_threshold)
    resorter.parallel_run()