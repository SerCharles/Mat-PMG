from email.mime import image
import os
from PIL import Image
import cv2
import json
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

class ImageResults:
    def __init__(self):
        self.albedo_ssim = 0.0 
        self.albedo_psnr = 0.0 
        self.normal_cos = 0.0 
        self.roughness_mse = 0.0 
        self.metallic_mse = 0.0 
        self.count = 0
    def add(self, albedo_ssim, albedo_psnr, normal_cos, roughness_mse, metallic_mse):
        self.albedo_ssim += albedo_ssim 
        self.albedo_psnr += albedo_psnr 
        self.normal_cos += normal_cos 
        self.roughness_mse += roughness_mse 
        self.metallic_mse += metallic_mse 
        self.count += 1
    def get_average(self):
        if self.count == 0:
            return {
                'albedo_ssim': 0.0,
                'albedo_psnr': 0.0,
                'normal_cos': 0.0,
                'roughness_mse': 0.0,
                'metallic_mse': 0.0
            }
        return {
            'albedo_ssim': self.albedo_ssim / self.count,
            'albedo_psnr': self.albedo_psnr / self.count,
            'normal_cos': self.normal_cos / self.count,
            'roughness_mse': self.roughness_mse / self.count,
            'metallic_mse': self.metallic_mse / self.count
        }


def calculate_ssim_psnr(image1_path, image2_path, mask):
    # 读取图像
    bg_color = np.array([255, 255, 255])
    img1 = cv2.imread(image1_path)
    img2 = cv2.imread(image2_path)
    img1 = img1 * mask[:, :, None] + bg_color * (1 - mask[:, :, None])
    img2 = img2 * mask[:, :, None] + bg_color * (1 - mask[:, :, None])
    img1 = np.clip(img1, 0, 255).astype(np.uint8)
    img2 = np.clip(img2, 0, 255).astype(np.uint8)
    # 转换图像为灰度（SSIM 通常用于灰度图像）
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    # 计算 SSIM
    ssim_value = ssim(img1_gray, img2_gray)
    
    # 计算 PSNR
    psnr_value = psnr(img1, img2)
    
    return ssim_value, psnr_value

def calculate_normal_cosine_similarity(normal1_path, normal2_path, mask):
    # 读取法线图像
    bg = np.array([1.0, 1.0, 1.0])
    normal1 = Image.open(normal1_path).convert('RGB')
    normal2 = Image.open(normal2_path).convert('RGB')
    normal1 = np.array(normal1).astype(np.float32) / 255.0 * 2.0 - 1.0
    normal2 = np.array(normal2).astype(np.float32) / 255.0 * 2.0 - 1.0
    normal2 = -normal2 #x y z都取反
    normal1 = normal1 * mask[:, :, None] + bg * (1 - mask[:, :, None])
    normal2 = normal2 * mask[:, :, None] + bg * (1 - mask[:, :, None])

    
    # 计算余弦相似度
    dot_product = np.sum(normal1 * normal2, axis=-1)
    norm1 = np.linalg.norm(normal1, axis=-1)
    norm2 = np.linalg.norm(normal2, axis=-1)
    
    # 避免除以零
    norm1 = np.clip(norm1, 1e-6, None)
    norm2 = np.clip(norm2, 1e-6, None)
    
    cosine_similarity = dot_product / (norm1 * norm2)
    
    # 返回平均余弦相似度
    return np.mean(cosine_similarity)

def calculate_mse(mr1_path, mr2_path, mask):
    bg = np.array([1.0, 1.0, 1.0])
    mr1 = Image.open(mr1_path).convert('RGB')
    mr2 = Image.open(mr2_path).convert('RGB')
    mr1 = np.array(mr1).astype(np.float32) / 255.0
    mr2 = np.array(mr2).astype(np.float32) / 255.0
    mr1 = mr1 * mask[:, :, None] + bg * (1 - mask[:, :, None])
    mr2 = mr2 * mask[:, :, None] + bg * (1 - mask[:, :, None])
    
    roughness1 = mr1[:, :, 1]
    roughness2 = mr2[:, :, 1]
    metallic1 = mr1[:, :, 2]
    metallic2 = mr2[:, :, 2] 
    roughness_mse = np.mean((roughness1 - roughness2) ** 2)
    metallic_mse = np.mean((metallic1 - metallic2) ** 2)
    return roughness_mse, metallic_mse


# 使用示例
def test_idarb():
    image_results = ImageResults()
    
    data_dir = '/data1/sgl/ObjaverseRender/render'
    result_dir = '/data1/sgl/IDARB/result_objaverse'
    with open('/data1/sgl/IDARB/meta/arb_test_list.txt', 'r') as f: 
        object_ids = f.readlines()
    object_ids = [l.strip() for l in object_ids if l.strip()]
    object_ids.sort()
    #object_ids = ['0bb0468f12704ed49582b651abfef73d']
    
    for object_id in object_ids:
        for render_id in range(10):
            gt_albedo_path = os.path.join(data_dir, object_id, 'albedo', "{:03d}_0001.jpg".format(render_id))
            pred_albedo_path = os.path.join(result_dir, object_id, "{:03d}_0001_albedo.png".format(render_id))
            gt_mr_path = os.path.join(data_dir, object_id, 'roughness_metallic', "{:03d}_0001.jpg".format(render_id))
            pred_mr_path = os.path.join(result_dir, object_id, "{:03d}_0001_mr.png".format(render_id))
            gt_normal_path = os.path.join(data_dir, object_id, 'normal', "{:03d}_0001.jpg".format(render_id))
            pred_normal_path = os.path.join(result_dir, object_id, "{:03d}_0001_normal.png".format(render_id)) 
            gt_mask_path = os.path.join(data_dir, object_id, 'mask', "{:03d}_0001.png".format(render_id))
            mask = np.array(Image.open(gt_mask_path)) > 0
            
            albedo_ssim, albedo_psnr = calculate_ssim_psnr(gt_albedo_path, pred_albedo_path, mask)
            normal_cos = calculate_normal_cosine_similarity(gt_normal_path, pred_normal_path, mask)
            roughness_mse, metallic_mse = calculate_mse(gt_mr_path, pred_mr_path, mask) 
            image_results.add(albedo_ssim, albedo_psnr, normal_cos, roughness_mse, metallic_mse) 
    results = image_results.get_average() 
    save_path = os.path.join(result_dir, 'evaluation_results.json')
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=4)

def test_texgaussian():
    image_results = ImageResults()
    
    data_dir = '/data1/sgl/ObjaverseRender/render'
    result_dir = '/data1/sgl/ObjaverseResults/render_original'
    with open('/data1/sgl/IDARB/meta/arb_test_list.txt', 'r') as f: 
        object_ids = f.readlines()
    object_ids = [l.strip() for l in object_ids if l.strip()]
    object_ids.sort()
    #object_ids = ['0bb0468f12704ed49582b651abfef73d']
    
    for object_id in object_ids:
        for render_id in range(10):
            gt_albedo_path = os.path.join(data_dir, object_id, 'albedo', "{:03d}_0001.jpg".format(render_id))
            pred_albedo_path = os.path.join(result_dir, object_id, 'albedo', "{:03d}_0001.jpg".format(render_id))
            gt_mr_path = os.path.join(data_dir, object_id, 'roughness_metallic', "{:03d}_0001.jpg".format(render_id))
            pred_mr_path = os.path.join(result_dir, object_id, 'roughness_metallic', "{:03d}_0001.jpg".format(render_id))
            gt_mask_path = os.path.join(data_dir, object_id, 'mask', "{:03d}_0001.png".format(render_id))
            mask = np.array(Image.open(gt_mask_path)) > 0
            albedo_ssim, albedo_psnr = calculate_ssim_psnr(gt_albedo_path, pred_albedo_path, mask)
            roughness_mse, metallic_mse = calculate_mse(gt_mr_path, pred_mr_path, mask) 
            image_results.add(albedo_ssim, albedo_psnr, 0.0, roughness_mse, metallic_mse) 
    results = image_results.get_average() 
    save_path = os.path.join(result_dir, 'evaluation_results.json')
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    test_idarb()
    test_texgaussian()