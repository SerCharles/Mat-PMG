from skimage import graph, measure
from skimage.color import label2rgb
from scipy.ndimage import distance_transform_edt
import numpy as np
import torch
import os
import argparse
from PIL import Image
import supervision as sv
import json
import cv2
import queue
from tqdm import tqdm
import time
import torch.multiprocessing as mp
from supervision.draw.color import ColorPalette
from segment_anything import (
    sam_model_registry,
    SamAutomaticMaskGenerator
)

class MRResults: 
    def __init__(self): 
        self.clear() 

    def clear(self):
        self.num = 0 
        self.m_std = 0.0 
        self.r_std = 0.0 
        self.m_mse = 0.0 
        self.r_mse = 0.0 
        self.coverage = 0.0 
        self.total_masks = 0

    def update(self, m_std, r_std, m_mse, r_mse, coverage, num_masks): 
        self.num += 1
        self.m_std += m_std 
        self.r_std += r_std 
        self.m_mse += m_mse 
        self.r_mse += r_mse 
        self.coverage += coverage
        self.total_masks += num_masks
    
    def update_dict(self, result_dict):
        self.num += result_dict['num']
        self.m_std += result_dict['m_std'] * result_dict['num']
        self.r_std += result_dict['r_std'] * result_dict['num']
        self.m_mse += result_dict['m_mse'] * result_dict['num']
        self.r_mse += result_dict['r_mse'] * result_dict['num']
        self.coverage += result_dict['coverage'] * result_dict['num']
        self.total_masks += result_dict['total_masks'] 



    def average(self): 
        if self.num == 0:
            return
        self.m_std /= self.num
        self.r_std /= self.num
        self.m_mse /= self.num
        self.r_mse /= self.num
        self.coverage /= self.num

    def to_dict(self): 
        return {
            'num': self.num,
            'm_std': self.m_std,
            'r_std': self.r_std,
            'm_mse': self.m_mse,
            'r_mse': self.r_mse,
            'coverage': self.coverage,
            'total_masks': self.total_masks
        }


# ==========================================
# 核心补丁：修复 NetworkX 3.x 与 Skimage 的冲突
# ==========================================
class SafeRAG(graph.RAG):
    def add_edge(self, u, v, attr_dict=None, **attr):
        """
        重写 add_edge，拦截并修复 'float' 类型的 attr_dict
        """
        # 如果传入的 attr_dict 竟然是个数字（Bug 的根源），强制把它包成字典
        if attr_dict is not None and not isinstance(attr_dict, dict):
            # print(f"DEBUG: Caught a broken edge attribute: {attr_dict}, fixing it...")
            #attr_dict = {'weight': float(attr_dict)}
            weight = self.nodes[u].get('mean color', 0) - self.nodes[v].get('mean color', 0)
            weight = float(np.linalg.norm(weight))
            attr_dict = {'weight': weight}
        # 调用父类 (skimage.graph.RAG) 的逻辑，但此时参数已经是修好的了
        return super().add_edge(u, v, attr_dict=attr_dict, **attr)

def get_normal_edges(normal_map):
    """
    输入: normal_map, numpy array (H, W, 3), 范围 [0, 1] 或 [-1, 1]
    输出: edges, binary mask (H, W)
    """
    # 1. 预处理：Canny 需要 uint8 输入
    # 假设 normal_map 是 [0, 1] 的 float，先转为 [0, 255]
    if normal_map.dtype != np.uint8:
        normal_uint8 = (normal_map * 255).astype(np.uint8)
    else:
        normal_uint8 = normal_map

    # 2. 运行 Canny
    # threshold1 (minVal): 低于此值会被忽略
    # threshold2 (maxVal): 高于此值被认为是强边缘
    # 经验值：通常设为 50, 150 或者根据图像动态计算
    edges = cv2.Canny(normal_uint8, 50, 150)
    
    # edges 是一个只有 0 和 255 的二值图
    return edges

def split_mask_by_otsu(mask_pixels):
    """
    输入: mask_pixels, 一个 mask 区域内的像素值数组 (N, 1)
          例如：metallic_map[mask_bool]
    输出: split_threshold, optimal threshold value
    """
    # 1. 预处理：Otsu 需要 uint8 输入
    # 假设输入是 0.0-1.0 的 float，转为 0-255
    pixels_uint8 = (mask_pixels * 255).astype(np.uint8)
    
    # 2. 运行 Otsu
    # cv2.threshold 通常处理整张图，但我们这里只想处理 mask 内部的像素
    # 我们可以构造一个小图，或者直接计算
    # 简单起见，我们通常对整个 ROI (Region of Interest) 运行
    
    # 阈值类型：cv2.THRESH_BINARY + cv2.THRESH_OTSU
    # 此时第二个参数 (thresh) 会被忽略，函数会自动计算最佳阈值
    otsu_thresh_val, binary_img = cv2.threshold(
        pixels_uint8, 
        0, 
        255, 
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    
    # otsu_thresh_val 就是算法算出的最佳切分点 (0-255)
    return otsu_thresh_val  # 转回 0-1

def split_mask_regions(mask, min_area=50):
    '''对mask进行连通域分割--只保留足够大的区域
    '''
    if mask.dtype == bool:
        mask_uint8 = (mask * 255).astype(np.uint8)
    else:
        mask_uint8 = mask.astype(np.uint8)
        if np.max(mask_uint8) == 1:
            mask_uint8 = mask_uint8 * 255

    # --- 去除稀碎噪点 (基于面积) ---
    # 使用连通域分析，只保留最大的主体，或者保留大于阈值的区域
    # 对于材质分割，通常一个mask里应该只有一个主要材质区域
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)    
    new_masks = []
    # 策略：保留所有大于 min_area 的区域 (如果你预期一个mask包含多个分离的同材质块)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            new_mask = (labels == i)
            new_masks.append(new_mask)
    return new_masks

def refine_sam_mask(mask, smooth_kernel_size=5, min_area=50):
    """
    同时处理稀碎噪点和边缘毛糙的问题。
    
    Args:
        mask (np.array): SAM生成的单个二值Mask (bool或uint8 0/1或0/255)
        min_area (int): 噪点面积阈值，小于此面积的孤岛将被移除。
        smooth_kernel_size (int): 平滑核大小，必须是奇数 (3, 5, 7...)。越大边缘越圆润。
    
    Returns:
        np.array: 清洗后的uint8 mask (0/255)
    """
    # 1. 格式标准化确保是 uint8 (0, 255)
    if mask.dtype == bool:
        mask_uint8 = (mask * 255).astype(np.uint8)
    else:
        mask_uint8 = mask.astype(np.uint8)
        if np.max(mask_uint8) == 1:
            mask_uint8 = mask_uint8 * 255

    # --- 阶段一：去除稀碎噪点 (基于面积) ---
    # 使用连通域分析，只保留最大的主体，或者保留大于阈值的区域
    # 对于材质分割，通常一个mask里应该只有一个主要材质区域
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)    
    cleaned_mask = mask_uint8

    # ---改善边缘 (形态学 + 平滑) ---
    
    # 1. 闭运算 (Closing): 先膨胀后腐蚀。
    # 作用：填充物体内部的小黑洞，连接断开的边缘裂缝。
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (smooth_kernel_size, smooth_kernel_size))
    closed_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel_close)
    
    # 2. 中值滤波 (Median Blur): 
    # 作用：非常适合去除边缘的锯齿状毛刺（椒盐噪声），同时能较好地保持边缘的锐度，不会像高斯模糊那样把边缘搞糊。
    # kernel size 越大，边缘越平滑，细节丢失越多。建议 3, 5, 或 7。
    smoothed_mask = cv2.medianBlur(closed_mask, smooth_kernel_size)
    smoothed_mask = smoothed_mask > 0
    if smoothed_mask.sum() == 0:
        return None
    return smoothed_mask

def visualize_overlay_with_text(image, label_map, save_path, class_names=None, alpha=0.4):
    # --- 步骤 A: 生成半透明叠加底图 ---
    # image是原图, label_map是分割图, bg_label=0表示背景不着色
    # 注意: label2rgb 返回的是 [0.0, 1.0] 的浮点数 RGB 图像
    w, h = label_map.shape
    overlay_float = label2rgb(label_map, image=image, bg_label=0, alpha=alpha, kind='overlay')
    
    # 将浮点数转换为 OpenCV 需要的 uint8 [0, 255] 格式，以便进行绘图操作
    vis_image = (overlay_float * 255).astype(np.uint8)
    # 此时 vis_image 是 RGB 格式，OpenCV 绘图默认用 RGB 即可 (因为最后用 plt 显示)

    # --- 步骤 B: 遍历每个物体，寻找中心点并添加文字 ---
    unique_labels = np.unique(label_map)
    
    for label_id in unique_labels:
        if label_id == 0:
            continue # 跳过背景

        # 1. 获取当前 label 的二值 mask
        mask = (label_map == label_id).astype(np.uint8)

        # 2. 计算质心 (Center of Mass)
        # 使用 OpenCV 的 moments 计算中心点是最快的方法
        moments = cv2.moments(mask)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            # 防止面积极小的噪点导致除以零错误
            continue

        # 3. 确定要显示的文字内容
        if class_names and label_id in class_names:
            text = class_names[label_id]
        else:
            text = f"{label_id}"


        # 参数设置：字体，大小，粗细
        # 根据图片大小动态调整字体大小，防止在大图上字太小
        font_scale = max(w, h) / 1000.0 * 0.5 
        thickness = max(1, int(font_scale * 2))
        
        # 绘制描边 (黑色粗字)
        cv2.putText(vis_image, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 
                    font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        
        # 绘制内芯 (白色细字)
        cv2.putText(vis_image, text, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 
                    font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    vis_image = Image.fromarray(vis_image.astype(np.uint8))
    vis_image.save(save_path)

def analyze_mask_quality(mask, SMALL_THRESHOLD=100):
    """
    分析 Mask 的形态学特征，判断是否适合输入给大模型。
    返回: (quality_status, reason_description)
    """
    # 1. 基础预处理
    # 确保是二值图
    binary = mask
    
    # --- 检查 0: 绝对面积过小 ---
    total_area = cv2.countNonZero(binary)
    if total_area < SMALL_THRESHOLD: # 阈值可调
        return False

    # --- 检查 1: 极细线型 (Thinness Check) ---
    # distanceTransform 计算内部像素到最近0像素的距离
    dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    max_thickness = np.amax(dist_transform)
    
    # 如果最大厚度小于 2 (即最宽处只有 4 像素宽)，视为极细
    if max_thickness < 2.0: 
        return False

    # --- 检查 2: 散乱程度 (Scattered Check) ---
    # 计算连通域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    
    # stats[1:, 4] 取出所有前景连通域的面积 (跳过背景)
    if num_labels > 1:
        component_areas = stats[1:, 4]
        max_component_area = np.max(component_areas)
        
        # 如果最大的那一块，连总面积的 50% 都不到，说明太散了
        if max_component_area < (total_area * 0.5):
            return "BAD", "Highly fragmented (Scattered noise)"

    # --- 检查 3: 边缘伪影 (Edge/Halo Check) ---
    # 腐蚀测试：拿一个 3x3 的核腐蚀一下
    kernel = np.ones((3,3), np.uint8)
    eroded = cv2.erode(binary, kernel, iterations=1)
    eroded_area = cv2.countNonZero(eroded)
    
    # 如果腐蚀一次，面积直接缩水超过 60%，说明它很虚，没有实心部分
    if eroded_area < (total_area * 0.4):
        return False

    # --- Pass ---
    return True

def generate_spotlight_triptych(image, mask, target_height=512, context_ratio=1.5):
    """
    生成三联图，第三张图采用“聚光灯”模式，解决环形/镂空Mask的干扰问题。
    """
    # 1. 基础预处理
    binary_mask = mask
    H, W = image.shape[:2]
    # --- 左图：原图 (Original) ---
    img_left = image.copy()
    # 计算 Mask 的边界框
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w_box, h_box = cv2.boundingRect(c)
        
        # 稍微向外扩一点 (Padding)，让框不压住物体
        pad = 20  # 扩大一点，看得更清楚
        pt1 = (max(0, x - pad), max(0, y - pad))
        pt2 = (min(W, x + w_box + pad), min(H, y + h_box + pad))
        
        # 画红色矩形框 (BGR: 0, 0, 255), 线宽 2-3 px
        cv2.rectangle(img_left, pt1, pt2, (255, 0, 0), 2)


    # --- 中图：红膜高亮 (Overlay) ---
    # 这一步保持不变，告诉AI位置
    img_center = image.copy()
    # 2. 填充颜色：改为【青色】(Cyan: B=255, G=255, R=0)
    # 青色是红色的互补色，在红砖、木头、肤色上对比极强
    color_fill = (0, 255, 255) # BGR
    
    # 创建纯色图层
    colored_layer = np.zeros_like(image)
    colored_layer[:] = color_fill
    
    # 3. 智能叠加 (Smart Blending)
    # 只在Mask区域混合。Alpha设为 0.35 (比较通透，不遮挡纹理)
    # 相比 0.5，0.35 能让白色物体保留更多白色特征，不至于变成深青色
    mask_indices = np.where(binary_mask > 0)

    img_center[mask_indices] = cv2.addWeighted(
        image[mask_indices], 0.65, 
        colored_layer[mask_indices], 0.35, 
        0
    )
    '''
    # 4. 关键步骤：绘制【双重轮廓】
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 第一层：粗白色描边 (作为高光底，把物体和背景隔开)
    cv2.drawContours(img_center, contours, -1, (255, 255, 255), 4)
    
    # 第二层：细蓝色/黑色描边 (作为内芯，勾勒形状)
    # 如果你的填充是青色，轮廓可以用深蓝色 (255, 0, 0) 或者黑色
    cv2.drawContours(img_center, contours, -1, (255, 0, 0), 2)
    '''

    # --- 右图：聚光灯特写 (Spotlight Detail) ---
    # 1. 计算裁切范围
    x, y, w, h = cv2.boundingRect(binary_mask)

    cx, cy = x + w // 2, y + h // 2
    crop_size = int(max(w, h) * context_ratio)
    crop_size = max(crop_size, 100) # 最小尺寸

    h_img, w_img = image.shape[:2]
    x1 = max(0, cx - crop_size // 2)
    y1 = max(0, cy - crop_size // 2)
    x2 = min(w_img, cx + crop_size // 2)
    y2 = min(h_img, cy + crop_size // 2)

    # 2. 裁切原图 和 Mask
    img_crop = image[y1:y2, x1:x2]
    mask_crop = binary_mask[y1:y2, x1:x2]

    # 3. *** 关键步骤：应用聚光灯效果 ***
    # 创建一个暗背景 (原图亮度 * 0.2)
    dimmed_bg = (img_crop.astype(np.float32) * 0).astype(np.uint8)
    
    # 制作融合蒙版 (0~1)
    # 这一步是为了让Mask内的像素保持原样，Mask外的像素变成暗背景
    mask_float = (mask_crop / 255.0)[:, :, np.newaxis] # 扩展维度以匹配BGR
    
    # 合成： 前景 * mask + 背景 * (1-mask)
    spotlight_crop = (img_crop * mask_float + dimmed_bg * (1 - mask_float)).astype(np.uint8)

    '''# B. 【新增】绘制高亮描边
    # 寻找局部 Mask 的轮廓
    # cv2.RETR_EXTERNAL: 只找最外圈轮廓 (忽略内部孔洞的边缘，如果你想标出孔洞，改成 RETR_TREE)
    contours, _ = cv2.findContours(mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    

    # 绘制轮廓
    # 颜色：推荐 (0, 255, 255) 亮黄色 —— 在暗背景和亮物体上都醒目
    # 第一层：粗白色描边 (作为高光底，把物体和背景隔开)
    cv2.drawContours(spotlight_crop, contours, -1, (255, 255, 255), 2)
    
    # 第二层：细蓝色/黑色描边 (作为内芯，勾勒形状)
    # 如果你的填充是青色，轮廓可以用深蓝色 (255, 0, 0) 或者黑色
    cv2.drawContours(spotlight_crop, contours, -1, (255, 0, 0), 1)'''


    # --- 统一高度并拼接 ---
    def resize_h(img, h):
        ratio = h / img.shape[0]
        w = int(img.shape[1] * ratio)
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    final_left = resize_h(img_left, target_height)
    final_center = resize_h(img_center, target_height)
    final_right = resize_h(spotlight_crop, target_height)

    separator = np.full((target_height, 5, 3), 255, dtype=np.uint8)
    final_img = np.hstack([final_left, separator, final_center, separator, final_right])
    
    return final_img

def mse(inputs, target, mask, root=False):
    error = (inputs - target) ** 2 * mask
    error = error.sum() / mask.sum()
    # error = error.mean(axis=(1, 2, 3)) # XXX
    if root:
        error = np.sqrt(error)
    return error

def evaluate_mr(mask_map, full_mask, gt_mr): 
    '''评估一组mr分割的指标：覆盖率，mr标准差，摊平mr和gt mr的mse
    '''
    mean_mr_map = np.zeros((*full_mask.shape, 3), dtype=np.float32)
    total_pixels = full_mask.sum() 
    total_mask = mask_map > 0
    roughness_stds = 0.0 
    metallic_stds = 0.0

    mask_ids = np.unique(mask_map)
    mask_ids = mask_ids[mask_ids != 0] #排除背景
    mean_mr_map[:, :, 0][total_mask] = 1.0 #背景部分设为0

    for mask_id in mask_ids:
        part_mask = (mask_map == mask_id)
        part_mr = gt_mr[part_mask]
        roughness_part = part_mr[:, 1]
        metallic_part = part_mr[:, 2]
        roughness_std = roughness_part.std()
        metallic_std = metallic_part.std()
        roughness_stds += roughness_std
        metallic_stds += metallic_std
        roughness_mean = roughness_part.mean()
        metallic_mean = metallic_part.mean() 
        mean_mr_map[:, :, 1][part_mask] = roughness_mean
        mean_mr_map[:, :, 2][part_mask] = metallic_mean
    roughness_mse = mse(mean_mr_map[:, :, 1], gt_mr[:, :, 1], total_mask, root=False)
    metallic_mse = mse(mean_mr_map[:, :, 2], gt_mr[:, :, 2], total_mask, root=False)
    if len(mask_ids) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, mean_mr_map
    
    coverage = total_mask.sum() / total_pixels 
    roughness_stds /= len(mask_ids)
    metallic_stds /= len(mask_ids)
    return coverage, roughness_stds, metallic_stds, roughness_mse, metallic_mse, mean_mr_map


class ProcessMask: 
    def __init__(self, device, use_normal=True, use_area=True, debug=True, pbr_pred_dir=None): 

        self.debug = debug
        self.device = device

        self.PIXEL_SMALL_THRESHOLD = 200
        self.PBR_SPLIT_THRESHOLD = 0.12
        self.MERGE_WEIGHTS = [0.66, 0.66, 0.66, 1.0, 1.0] #albedo 和 mr 权重 
        self.MERGE_THRESHOLD = 0.12 #sqrt(MSE error) threshold 
        self.MERGE_PIXEL_THRESHOLD = 100 #minimum pixel count to avoid merging small regions 
        self.MERGE_SMALL_FACTOR = 0.2 # weight factor for small regions
        self.MERGE_ANGLE_THRESHOLD = 30.0  #
        self.MERGE_NORMAL = use_normal
        self.MERGE_AREA = use_area
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        self.mask_annotator = sv.MaskAnnotator()
        self.color_palette = sv.ColorPalette.DEFAULT

    def weight_func(self, graph, src, dst, n): 
        '''合并的weight定义
        '''
        if src == 0 or dst == 0:
            return float('inf') #背景禁止合并
        
        source_albedo_mr = graph.nodes[src]['mean color'] 
        target_albedo_mr = graph.nodes[dst]['mean color'] 
        source_normal = graph.nodes[src]['mean normal'] 
        target_normal = graph.nodes[dst]['mean normal'] 
        source_area = graph.nodes[src]['pixel count'] 
        target_area = graph.nodes[dst]['pixel count'] 

        weighted_diff = (source_albedo_mr - target_albedo_mr) ** 2 * self.MERGE_WEIGHTS
        weighted_loss = np.sqrt(np.sum(weighted_diff) / np.sum(self.MERGE_WEIGHTS))


        
        # 小区域降低权重，更好合并 
        if self.MERGE_AREA:
            if source_area < self.MERGE_PIXEL_THRESHOLD or target_area < self.MERGE_PIXEL_THRESHOLD:
                weighted_loss *= self.MERGE_SMALL_FACTOR

        # 夹角太大直接禁止合并
        if self.MERGE_NORMAL:
            dot = np.clip(np.dot(source_normal, target_normal), -1.0, 1.0)
            angle_deg = np.degrees(np.arccos(dot))
            if angle_deg > self.MERGE_ANGLE_THRESHOLD:
                return float('inf') 

        return float(weighted_loss)

    def merge_func(self, graph, src, dst): 
        """
        合并时更新属性：PBR均值 + 面积 + 法线均值
        """
        count_src = graph.nodes[src]['pixel count']
        count_dst = graph.nodes[dst]['pixel count']
        total_count = count_src + count_dst

        # 1. 更新 PBR 均值 ('mean color')
        graph.nodes[dst]['mean color'] = (
            graph.nodes[src]['mean color'] * count_src + 
            graph.nodes[dst]['mean color'] * count_dst
        ) / total_count
        
        # 2. 更新 法线均值 ('mean_normal') - 必须重新归一化！
        # 简单的向量加权平均
        avg_normal = (
            graph.nodes[src]['mean normal'] * count_src + 
            graph.nodes[dst]['mean normal'] * count_dst
        )
        # 归一化 (防止向量长度变短)
        norm = np.linalg.norm(avg_normal) + 1e-6
        avg_normal = avg_normal / norm
        graph.nodes[dst]['mean normal'] = avg_normal

        # 3. 更新 面积
        graph.nodes[dst]['pixel count'] = total_count
        if self.debug:
            print(f"  [Merge Action] Merging Node {src} -> into -> Node {dst}, New Area: {total_count}")

    def init_rag(self, mask_map): 
        '''合并用：初始化RAG图
        '''
        if self.debug:
            print("1. Preparing Features...")
        feature_map = np.concatenate([self.albedo, self.mr, self.normal], axis=2)  #H * W * 8

        if self.debug:
            print("2. Building RAG...")
        # 使用 graph.RAG 获取拓扑结构
        # 这一步只关心谁挨着谁，不关心颜色
        dummy_img = np.zeros_like(mask_map, dtype=float)
        rag = graph.rag_mean_color(dummy_img, mask_map, mode='distance')
        # 替换为 SafeRAG 防止报错
        rag.__class__ = SafeRAG

        regions = measure.regionprops(mask_map, intensity_image=feature_map)
        region_map = {r.label: r for r in regions}
        for node_id in rag.nodes:
            if node_id in region_map:
                r = region_map[node_id]
                rag.nodes[node_id]['pixel count'] = r.area
                mean_color = r.mean_intensity[:5] #albedo + mr 
                mean_normal = r.mean_intensity[5:] #normal
                # 归一化 (均值后的向量长度通常 < 1，必须还原)
                norm = np.linalg.norm(mean_normal) + 1e-6
                mean_normal = mean_normal / norm

                rag.nodes[node_id]['mean color'] = mean_color
                rag.nodes[node_id]['mean normal'] = mean_normal 
                rag.nodes[node_id]['total color'] = mean_color * r.area
            else: 
                #防止报错
                rag.nodes[node_id]['mean color'] = np.zeros(5)
                rag.nodes[node_id]['mean normal'] = np.array([0.0, 0.0, 1.0])
                rag.nodes[node_id]['pixel count'] = 1
                rag.nodes[node_id]['total color'] = np.zeros(5)
        if self.debug:
            print("3. Refreshing Initial Weights (The Magic Step)...")
        # === 关键步骤：用你的 custom_weight_func 重算所有边的权重 ===
        # 这样初始状态就包含了法线约束和面积奖励
        for u, v in rag.edges():
            # 传入 None 作为 edge data，因为我们是重新计算，不依赖旧权重
            w = self.weight_func(rag, u, v, None)
            rag[u][v]['weight'] = w
        return rag 
    
    def merge_parts_pbr(self, mask_map):  
        '''基于pbr材质进行mask 合并
        '''
        rag = self.init_rag(mask_map)
        labels_merged = graph.merge_hierarchical(
            mask_map, 
            rag, 
            thresh=self.MERGE_THRESHOLD, 
            rag_copy=False,       # 有了 SafeRAG，这里设为 False 也没问题了，速度更快
            in_place_merge=True,  # 有了 SafeRAG，原地修改也安全了
            merge_func=self.merge_func, 
            weight_func=self.weight_func
        )

        if self.debug:
            print(f"Done. (Final regions: {len(np.unique(labels_merged))})")
            node_ids = []
            for node_id in rag.nodes:
                node_ids.append((node_id, int(rag.nodes[node_id]['pixel count'])))
            node_ids.sort(key=lambda x: x[1])
            for node_id, area in node_ids:
                print(f"  Node {node_id}: Final Area = {area}")

        return labels_merged

    def split_parts_pbr(self, mask_map):
        '''
        利用pbr进行part的进一步分割
        '''
        mask_queue = queue.Queue()
        final_masks = []
        mask_nums = np.unique(mask_map)
        current_max_id = mask_nums.max()
        for mask_id in mask_nums:
            if mask_id == 0:
                continue
            part_mask = (mask_map == mask_id) #N
            if not part_mask.sum() <= 0: 
                mask_queue.put((mask_id, part_mask))

        while not mask_queue.empty():
            split = False
            mask_id, part_mask = mask_queue.get()
            mr_part = self.mr[part_mask]  # 只取roughness和metallic通道
            roughness_part = mr_part[:, 0]
            metallic_part = mr_part[:, 1]
            roughness_std = roughness_part.std()
            metallic_std = metallic_part.std()
            if self.debug:
                print(f'Part {mask_id}, roughness_std: {roughness_std}, metallic_std: {metallic_std}')
            if metallic_std > self.PBR_SPLIT_THRESHOLD:
                metallic_threshold = split_mask_by_otsu(metallic_part) / 255.0
                sub_mask1 = part_mask & (self.mr[:, :, 1] <= metallic_threshold)
                sub_mask2 = part_mask & (self.mr[:, :, 1] > metallic_threshold)
                if(sub_mask1.sum() > self.PIXEL_SMALL_THRESHOLD) and (sub_mask2.sum() > self.PIXEL_SMALL_THRESHOLD):
                    # 保存子mask
                    if self.debug:
                        print(f'Split by metallic with {sub_mask1.sum()} and {sub_mask2.sum()} pixels')
                    sub_id1 = current_max_id + 1
                    sub_id2 = current_max_id + 2
                    current_max_id += 2 
                    mask_queue.put((sub_id1, sub_mask1))
                    mask_queue.put((sub_id2, sub_mask2))
                    split = True
            elif roughness_std > self.PBR_SPLIT_THRESHOLD: 
                roughness_threshold = split_mask_by_otsu(roughness_part) / 255.0
                sub_mask1 = part_mask & (self.mr[:, :, 0] <= roughness_threshold)
                sub_mask2 = part_mask & (self.mr[:, :, 0] > roughness_threshold)
                if(sub_mask1.sum() > self.PIXEL_SMALL_THRESHOLD) and (sub_mask2.sum() > self.PIXEL_SMALL_THRESHOLD):
                    # 保存子mask
                    if self.debug:
                        print(f'Split by roughness, with {sub_mask1.sum()} and {sub_mask2.sum()} pixels')
                    sub_id1 = current_max_id + 1
                    sub_id2 = current_max_id + 2
                    current_max_id += 2 
                    mask_queue.put((sub_id1, sub_mask1))
                    mask_queue.put((sub_id2, sub_mask2))
                    split = True
            if not split:
                final_masks.append((mask_id, part_mask))
        final_mask_map = np.zeros_like(mask_map, dtype=np.uint8)
        for mask_id, part_mask in final_masks:
            final_mask_map[part_mask] = mask_id
        return final_mask_map

    def fill_holes_nearest_neighbor(self, mask_map):
        """
        填补分割图中的空洞（值为0的区域）。
        原理：每个空洞像素的值 = 离它最近的非空洞像素的值。
        
        Args:
            mask_map (np.array): 你的 Unique SAM Map (H, W)，值为 mask ID (0, 1, 2...)
                                        其中 0 代表未分割/空洞/背景。
        Returns:
            filled_map (np.array): 填补完成的 Map。
        """
        # 1. 定义什么是“非空洞”（即有效区域）
        # 这里的 mask 指的是“哪些地方是有值的”
        sam_mask = mask_map > 0 
        sam_pixels = sam_mask.sum() 
        full_pixels = self.full_mask.sum()
        
        if sam_pixels == 0 or sam_pixels >= full_pixels:
            return mask_map
        to_sam_mask = (~sam_mask) & self.full_mask


        # 2. 计算距离变换和最近邻索引
        # distance_transform_edt 可以计算每个像素到最近的“非0像素”的距离
        # return_indices=True 会返回最近的那个非0像素的坐标 (indices)
        # invert=True 是因为我们需要计算的是“无效点”到“有效点”的距离
        distances, indices = distance_transform_edt(
            to_sam_mask, 
            return_indices=True, 
            return_distances=True
        )
        
        # 3. 映射值
        # indices 是一个数组，indices[0]是Y坐标矩阵，indices[1]是X坐标矩阵
        # 这一步的意思是：对于图上任意一点 (y, x)，它的新值 = 原图在 (indices[0][y,x], indices[1][y,x]) 处的值
        filled_map = mask_map[indices[0], indices[1]]
        filled_map = filled_map * self.full_mask
        return filled_map

    def build_mask_map(self, sam_masks): 
        '''多个mask转互斥单图mask map
        从小到大排序，先放置最小的，比他大的都不能覆盖他，这样可以最大化覆盖率
        结果mask id从1开始编号，0表示背景
        '''
        sam_masks = sorted(sam_masks, key=lambda x: x['area'])
        mask_map = np.zeros_like(self.full_mask, dtype=np.uint8) 
        for i in range(len(sam_masks)):
            current_empty = (mask_map == 0)   
            new_mask = sam_masks[i]['segmentation'] & current_empty 
            mask_map[new_mask] = i + 1  
        mask_map = (mask_map * self.full_mask).astype(np.uint8)


        if self.debug:
            masked_region = (mask_map > 0) 
            unmasked_region = (self.full_mask > 0) & (mask_map == 0) 
            unmasked_sum = unmasked_region.sum()
            masked_ratio = masked_region.sum() / (self.full_mask > 0).sum() 
            print(f'Get Raw Mask Map, Coverage: {masked_ratio:.4f}, {unmasked_sum} pixels unmasked')
        return mask_map

    def mask_map_to_masks(self, mask_map):
        '''单图mask map转多个单独mask
        '''
        new_masks = []
        mask_ids = np.unique(mask_map)
        mask_ids = mask_ids[mask_ids != 0]
        for mask_id in mask_ids: 
            part_mask = mask_map == mask_id 
            area = part_mask.sum() 
            new_masks.append({'segmentation': part_mask, 'area': area})
        return new_masks

    def raw_sam_image(self, mask_generator): 
        '''暴力SAM分割image，得到初始mask list
        '''
        with torch.inference_mode():
            raw_sam_masks = mask_generator.generate(self.image)
            sam_masks = []
            for i in range(len(raw_sam_masks)):
                raw_sam_masks[i]['segmentation'] = raw_sam_masks[i]['segmentation'] & self.full_mask
                if raw_sam_masks[i]['segmentation'].sum() <= self.PIXEL_SMALL_THRESHOLD:
                    continue
                sam_masks.append(raw_sam_masks[i]) 
        sam_masks = sorted(sam_masks, key=lambda x: x['area'], reverse=True)
        return sam_masks

        
    def output_mask_map(self, mask_map, save_base, save_name, mask_map_base_image):
        '''输出带颜色的mask map用来参考'''
        try:
            save_dir = os.path.join(save_base, self.object_id, self.render_id)
            os.makedirs(save_dir, exist_ok=True)
        except:
            save_dir = os.path.join(save_base, self.object_id)
            os.makedirs(save_dir, exist_ok=True)
        mask_ids = np.unique(mask_map)
        mask_ids = mask_ids[mask_ids != 0]
        mask_ids.sort()
        visualize_overlay_with_text(mask_map_base_image, mask_map, os.path.join(save_dir, f'{save_name}-mask_color_map.png'))
        mask_map = Image.fromarray(mask_map.astype(np.uint8))
        save_path = os.path.join(save_dir, f'{save_name}-mask_map.png')
        mask_map.save(save_path)


class ProcessMaskObjaverse(ProcessMask):
    def __init__(self, device, source_dir, save_dir, object_id, render_id, use_normal=True, use_area=True, debug=True, pbr_pred_dir=None): 
        super().__init__(device, use_normal, use_area, debug, pbr_pred_dir)
        self.source_dir = source_dir
        self.save_dir = save_dir
        self.object_id = object_id
        self.render_id = render_id
        self.pbr_pred_dir = pbr_pred_dir
        self.load_infos()

    def load_infos(self):
        '''加载图像和PBR材质'''
        image_path = os.path.join(self.source_dir, 'render', self.object_id, 'rendering', f'{self.render_id}.jpg')
        full_mask_path = os.path.join(self.source_dir, 'render', self.object_id, 'mask', f'{self.render_id}.png')
        image = np.array(Image.open(image_path).convert("RGB"))
        full_mask = np.array(Image.open(full_mask_path).convert("L")) > 0
        if self.pbr_pred_dir is None:
            albedo_path = os.path.join(self.source_dir, 'render', self.object_id, 'albedo', f'{self.render_id}.jpg')
            normal_path = os.path.join(self.source_dir, 'render', self.object_id, 'normal', f'{self.render_id}.jpg') 
            albedo = np.array(Image.open(albedo_path).convert("RGB")) / 255.0

            normal_map = np.array(Image.open(normal_path).convert("RGB")) / 255.0
            normal_map = normal_map * 2.0 - 1.0
            norm = np.linalg.norm(normal_map, axis=2, keepdims=True) + 1e-6
            normal_map = normal_map / norm

            mr_path = os.path.join(self.source_dir, 'render', self.object_id, 'roughness_metallic', f'{self.render_id}.jpg')
            mr = np.array(Image.open(mr_path).convert("RGB")) / 255.0
            mr = mr[:, :, 1:3] #r and m
        else: 
            albedo_path = os.path.join(self.pbr_pred_dir, self.object_id, 'albedo', f'{self.render_id}.png')
            albedo = Image.open(albedo_path).convert("RGB").resize(full_mask.shape, Image.LANCZOS)
            albedo = np.array(albedo) / 255.0
            normal_path = os.path.join(self.pbr_pred_dir, self.object_id, 'normal', f'{self.render_id}.png')
            normal_map = Image.open(normal_path).convert("RGB").resize(full_mask.shape, Image.LANCZOS)
            normal_map = np.array(normal_map) / 255.0
            normal_map = normal_map * 2.0 - 1.0
            norm = np.linalg.norm(normal_map, axis=2, keepdims=True) + 1e-6
            normal_map = normal_map / norm

            if os.path.exists(os.path.join(self.pbr_pred_dir, self.object_id, 'roughness_metallic')):
                mr_path = os.path.join(self.pbr_pred_dir, self.object_id, 'roughness_metallic', f'{self.render_id}.png')
                mr = Image.open(mr_path).convert("RGB")
                mr = mr.resize(full_mask.shape, Image.LANCZOS)
                mr = np.array(mr) / 255.0
                mr = mr[:, :, 1:3] #r and m 
            else: 
                r_path = os.path.join(self.pbr_pred_dir, self.object_id, 'roughness', f'{self.render_id}.png')
                r = Image.open(r_path).convert("L") 
                r = r.resize(full_mask.shape, Image.LANCZOS)
                r = np.array(r) / 255.0
                m_path = os.path.join(self.pbr_pred_dir, self.object_id, 'metallic', f'{self.render_id}.png')
                m = Image.open(m_path).convert("L") 
                m = m.resize(full_mask.shape, Image.LANCZOS)
                m = np.array(m) / 255.0
                mr = np.stack([r, m], axis=-1)

        self.image = image
        self.full_mask = full_mask
        self.albedo = albedo 
        self.mr = mr 
        self.normal = normal_map



class SystemSAM:
    def __init__(self, args, source_dir, save_dir, thread_id, gpu_id, vis_middle_dir=None, pbr_pred_dir=None):
        self.source_dir = source_dir
        self.save_dir = save_dir 
        self.n_threads = args.n_threads 
        self.thread_id = thread_id 
        self.gpu_id = gpu_id
        self.debug = args.debug 
        self.use_split = args.use_split
        self.use_merge = args.use_merge
        self.vis_middle_dir = vis_middle_dir
        if not self.vis_middle_dir is None: 
            self.vis_middle = True 
        else:
            self.vis_middle = False
        
        self.pbr_pred_dir = pbr_pred_dir 


        try:
            self.device = torch.device(f"cuda:{gpu_id}")
        except: 
            self.device = torch.device("cpu")
        print(f'Thread {self.thread_id + 1}/{self.n_threads} is on Device {self.device}') 
        try:
            sam_path = args.sam_path
        except:
            sam_path = '/home/shenguanlin/SAM/sam_vit_h_4b8939.pth'
        self.sam = sam_model_registry['vit_h'](checkpoint=sam_path).to(device=self.device)
        self.sam.eval()
        self.mask_generator = SamAutomaticMaskGenerator(
            model=self.sam,
            points_per_side=32,
            points_per_batch=128,
            pred_iou_thresh=0.85,
            stability_score_thresh=0.85,
            min_mask_region_area=200,
        )


    def process_one_mask(self, image, process_mask): 
        '''处理一个image
        '''
        start_time = time.time()
        #第一步：使用SAM进行饱和式暴力SAM，从小到大排序得到互斥mask map
        raw_sam_masks = process_mask.raw_sam_image(mask_generator=self.mask_generator)
        raw_mask_map = process_mask.build_mask_map(raw_sam_masks)
        raw_new_masks = process_mask.mask_map_to_masks(raw_mask_map)
        if self.vis_middle:
            process_mask.output_mask_map(raw_mask_map, self.vis_middle_dir, 'raw_sam', image)

        #第二步：处理mask的孔洞，边界等问题
        cleared_sam_masks = []
        for i in range(len(raw_new_masks)):
            raw_split_masks = split_mask_regions(raw_new_masks[i]['segmentation'], min_area=process_mask.PIXEL_SMALL_THRESHOLD)
            for raw_split_mask in raw_split_masks: 
                cleaned_sam_mask = refine_sam_mask(raw_split_mask)
                if cleaned_sam_mask is None:
                    continue
                mask_area = cleaned_sam_mask.sum()
                cleared_sam_masks.append({'segmentation': cleaned_sam_mask, 'area': mask_area})        
        cleaned_mask_map = process_mask.build_mask_map(cleared_sam_masks)
        filled_mask_map = process_mask.fill_holes_nearest_neighbor(cleaned_mask_map) 
        if self.vis_middle:
            process_mask.output_mask_map(filled_mask_map, self.vis_middle_dir, 'cleared_sam', image)


        #第三步：基于mr进行材质分割，把材质差距过大的分割开
        if self.use_split:
            splited_mask_map = process_mask.split_parts_pbr(filled_mask_map)
            cleared_split_masks = []
            split_new_masks = process_mask.mask_map_to_masks(splited_mask_map)
            for i in range(len(split_new_masks)):
                raw_split_masks = split_mask_regions(split_new_masks[i]['segmentation'], min_area=process_mask.PIXEL_SMALL_THRESHOLD)
                for raw_split_mask in raw_split_masks: 
                    cleaned_split_mask = refine_sam_mask(raw_split_mask)
                    if cleaned_split_mask is None:
                        continue
                    mask_area = cleaned_split_mask.sum()
                    cleared_split_masks.append({'segmentation': cleaned_split_mask, 'area': mask_area})        
            cleaned_mask_map = process_mask.build_mask_map(cleared_split_masks)
            filled_mask_map = process_mask.fill_holes_nearest_neighbor(cleaned_mask_map) 
            if self.vis_middle:
                process_mask.output_mask_map(splited_mask_map, self.vis_middle_dir, 'split_sam', image)


        #第四步：基于pbr进行材质合并，得到比较大块的mask
        if self.use_merge:
            merged_mask_map = process_mask.merge_parts_pbr(filled_mask_map)
            merged_masks = process_mask.mask_map_to_masks(merged_mask_map) 
            final_masks = []
            for i in range(len(merged_masks)): 
                merged_mask = merged_masks[i]['segmentation'] 
                merged_mask = refine_sam_mask(merged_mask)
                if merged_mask is None:
                    continue
                if analyze_mask_quality((merged_mask * 255).astype(np.uint8), SMALL_THRESHOLD=process_mask.PIXEL_SMALL_THRESHOLD) == False:
                    continue 
                final_masks.append({'segmentation': merged_mask, 'area': merged_mask.sum()})
            final_mask_map = process_mask.build_mask_map(final_masks)
            final_masks = process_mask.mask_map_to_masks(final_mask_map)
            if self.vis_middle:
                process_mask.output_mask_map(final_mask_map, self.vis_middle_dir, 'merged_sam', image)
        else:
            final_masks = process_mask.mask_map_to_masks(filled_mask_map)
            final_mask_map = filled_mask_map
        end_time = time.time()
        return final_masks, final_mask_map, end_time - start_time



class SystemSAMObjaverse(SystemSAM):
    def __init__(self, args, source_dir, save_dir, thread_id, gpu_id, vis_middle_dir=None, pbr_pred_dir=None):
        super().__init__(args, source_dir, save_dir, thread_id, gpu_id, vis_middle_dir, pbr_pred_dir)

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


        if self.vis_middle:
            self.mr_results = MRResults()
        else:
            self.mr_results = None

    def copy_ground_truth(self, object_id, render_id):
        '''复制各种gt结果作为参考
        '''
        image_path = os.path.join(self.source_dir, 'render', object_id, 'rendering', f'{render_id}.jpg')
        full_mask_path = os.path.join(self.source_dir, 'render', object_id, 'mask', f'{render_id}.png')
        albedo_path = os.path.join(self.source_dir, 'render', object_id, 'albedo', f'{render_id}.jpg')
        mr_path = os.path.join(self.source_dir, 'render', object_id, 'roughness_metallic', f'{render_id}.jpg')
        normal_path = os.path.join(self.source_dir, 'render', object_id, 'normal', f'{render_id}.jpg') 
        final_save_dir = os.path.join(self.vis_middle_dir, object_id, render_id)
        os.makedirs(final_save_dir, exist_ok=True)
        os.system(f'cp {image_path} {os.path.join(final_save_dir, "image.jpg")}')
        os.system(f'cp {full_mask_path} {os.path.join(final_save_dir, "full_mask.png")}')
        os.system(f'cp {albedo_path} {os.path.join(final_save_dir, "albedo.jpg")}')
        os.system(f'cp {mr_path} {os.path.join(final_save_dir, "mr.jpg")}')
        os.system(f'cp {normal_path} {os.path.join(final_save_dir, "normal.jpg")}')

    def process_one_mask_objaverse(self, object_id, render_id): 
        '''处理一个image
        '''
        if self.vis_middle:
            self.copy_ground_truth(object_id, render_id)
        image_path = os.path.join(self.source_dir, 'render', object_id, 'rendering', f'{render_id}.jpg')
        image = np.array(Image.open(image_path))

        process_mask = ProcessMaskObjaverse(device=self.device, source_dir=self.source_dir, save_dir=self.save_dir, 
                               object_id=object_id, render_id=render_id, 
                               use_area=True, use_normal=True, debug=self.debug, pbr_pred_dir=self.pbr_pred_dir)
        
        final_masks, final_mask_map, time_cost = self.process_one_mask(image, process_mask)

        #利用mr进行结果评估
        if self.vis_middle:
            full_mask_path = os.path.join(self.source_dir, 'render', object_id, 'mask', f'{render_id}.png')
            full_mask = np.array(Image.open(full_mask_path)) > 0
            gt_mr_path = os.path.join(self.source_dir, 'render', object_id, 'roughness_metallic', f'{render_id}.jpg')
            gt_mr = np.array(Image.open(gt_mr_path).convert("RGB")) / 255.0
            coverage, roughness_stds, metallic_stds, roughness_mse, metallic_mse, mean_mr_map = evaluate_mr(final_mask_map, full_mask, gt_mr)
            self.mr_results.update(metallic_stds, roughness_stds, metallic_mse, roughness_mse, coverage, len(final_masks))
            print(f'Evaluation Results - Coverage: {coverage:.4f}, Roughness Std: {roughness_stds:.4f}, Metallic Std: {metallic_stds:.4f}, Roughness MSE: {roughness_mse:.6f}, Metallic MSE: {metallic_mse:.6f}')

        #保存每个单一mask，以及mask的concated可视化结果
        for i in range(len(final_masks)):
            os.makedirs(os.path.join(self.save_dir, object_id, render_id), exist_ok=True)
            mask_save_path = os.path.join(self.save_dir, object_id, render_id, f'{i+1}-mask.png')
            concat_save_path = os.path.join(self.save_dir, object_id, render_id, f'{i+1}-concated.jpg')
            mask = (final_masks[i]['segmentation'] * 255).astype(np.uint8)
            mask_concat_image = generate_spotlight_triptych(image, mask) 
            Image.fromarray(mask).save(mask_save_path)
            Image.fromarray(mask_concat_image).save(concat_save_path) 

        #保存mean mr map
        if self.vis_middle: 
            mean_mr_map = Image.fromarray((mean_mr_map * 255).astype(np.uint8)) 
            mean_mr_map.save(os.path.join(self.vis_middle_dir, object_id, render_id, 'mean_mr_map.png'))
        print(f'Processed {object_id}-{render_id} finish, SAM {len(final_masks)} masks, Time cost {(time_cost):.2f}s')
        print('*' * 100)

    def run(self):
        for idx, object_id in tqdm(enumerate(self.object_ids), total=len(self.object_ids)):
            if not idx % self.n_threads == self.thread_id:
                continue
            
            render_ids = []
            for kk in range(10):
                render_id = f'{kk:03d}_0001'
                render_ids.append(render_id)
            '''
            render_ids = []
            render_files = os.listdir(os.path.join('/home/shenguanlin/PBR_PRED_BASE', object_id, 'roughness'))
            for file in render_files:
                render_id = file.split('.')[0]
                render_ids.append(render_id)
            render_ids.sort()
            '''
            for render_id in render_ids:
                os.system(f'rm -rf {os.path.join(self.save_dir, object_id, render_id)}')
                if self.vis_middle:
                    os.system(f'rm -rf {os.path.join(self.vis_middle_dir, object_id, render_id)}')
                try:
                    self.process_one_mask_objaverse(object_id, render_id)
                except Exception as e:
                    print(f'Error processing {object_id}-{render_id}: {e}')
                    continue
        if self.vis_middle:
            self.mr_results.average()
            mr_results = self.mr_results.to_dict() 
            return mr_results
        else:
            return None


def run_one_objaverse(args, thread_id, gpu_id):
    source_dir = args.source_dir
    pbr_pred_dir = args.pbr_pred_dir
    save_dir = args.save_dir
    vis_middle_dir = args.vis_middle_dir
    #vis_middle_dir = None
    system_sam = SystemSAMObjaverse(args, source_dir, save_dir, thread_id, gpu_id, vis_middle_dir=vis_middle_dir, pbr_pred_dir=pbr_pred_dir)
    mr_results = system_sam.run()
    return mr_results

def main(args):
    run_function = run_one_objaverse

    if args.n_threads == 1: 
        gpu_id = args.gpu_ids[0]
        final_results = [run_function(args, 0, gpu_id)]
    else:
        # 2. 准备参数列表
        input_args = []
        for idx in range(args.n_threads):
            thread_id = idx
            gpu_id = args.gpu_ids[idx % len(args.gpu_ids)]
            input_args.append((args, thread_id, gpu_id))

        # 3. 使用 Pool 并行运行并获取结果
        # processes=args.n_threads 指定并行数量
        with mp.Pool(processes=args.n_threads) as pool:
            # starmap 会自动解包参数 (args, thread_id, gpu_id) 传给 run_one
            # results 会是一个列表，顺序与 input_args 一致
            results = pool.starmap(run_function, input_args)

        # 4. 合并结果
        # 假设每个 result 是一个 list，你想把它们铺平：
        final_results = []
        for res in results:
            final_results.append(res)
    

    #vis_middle_dir = None
    final_mr_results = MRResults()
    for res in final_results:
        if res is None:
            continue
        final_mr_results.update_dict(res)
    final_mr_results.average()
    mr_results = final_mr_results.to_dict() 
    save_path = 'mr_results.json'
    with open(save_path, 'w') as f:
        json.dump(mr_results, f, indent=4)
    print(mr_results)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_ids', type=str, default='0,7', 
                        help='输入逗号分隔的GPU ID，例如: --gpu_ids 0,1,2')
    parser.add_argument("--n_threads_per_gpu", default=2, type=int)
    parser.add_argument("--debug", default=0, type=int)
    parser.add_argument("--use_split", default=0, type=int)
    parser.add_argument("--use_merge", default=1, type=int)
    parser.add_argument("--sam_path", type=str, default='/home/shenguanlin/SAM/sam_vit_h_4b8939.pth')
    parser.add_argument('--source_dir', type=str, default='/home/shenguanlin/ObjaverseRender')
    parser.add_argument('--pbr_pred_dir', type=str, default='/home/shenguanlin/ObjaverseRender/BASELINE_RESULTS_ALL')
    parser.add_argument('--save_dir', type=str, default='/home/shenguanlin/BM-SAM')
    parser.add_argument('--vis_middle_dir', type=str, default=None) 

    args = parser.parse_args()
    args.debug = args.debug > 0
    args.use_split = args.use_split > 0
    args.use_merge = args.use_merge > 0
    args.gpu_ids = [int(x) for x in args.gpu_ids.split(',')] 
    args.n_threads = args.n_threads_per_gpu * len(args.gpu_ids) 
    main(args)
