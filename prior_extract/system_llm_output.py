'''解析得到的llm结果，分发到每个render id去
还需要整理得到最终实验结果'''
import os               
import json
import jsonlines
import csv
import base64
import argparse
import numpy as np           
from PIL import Image
import multiprocessing.dummy as mp
from json_repair import repair_json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error

def plot_error_analysis(y_true, y_pred, bin_count=30, save_path=None):
    """
    绘制误差分布直方图，并标注关键统计指标 (MAE, RMSE, Bias)。
    
    参数:
        y_true (array-like): 真实值数组 (Ground Truth)
        y_pred (array-like): 预测值数组 (Prediction)
        bin_count (int): 直方图的柱子数量，默认 30
        save_path (str): 如果提供路径，则保存图片，例如 'error_plot.png'
    """
    
    # 1. 数据预处理
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 计算残差 (Residuals)
    errors = y_pred - y_true
    
    # 2. 计算核心评价指标
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mu = np.mean(errors)  # 均值 (Bias)
    sigma = np.std(errors) # 标准差 (Variance)
    
    # 3. 开始绘图
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    # 绘制直方图 + 密度曲线 (KDE)
    sns.histplot(errors, bins=bin_count, kde=True, color="skyblue", edgecolor="black", alpha=0.7)
    
    # 辅助线 1: 理想零误差线 (x=0)
    plt.axvline(x=0, color='green', linestyle='--', linewidth=2, label='Ideal Zero Error')
    
    # 辅助线 2: 实际误差均值线 (Bias)
    plt.axvline(x=mu, color='red', linestyle='-', linewidth=2, label=f'Mean Bias ({mu:.2f})')
    
    # 4. 添加统计信息框 (这是学术图表的加分项)
    text_str = '\n'.join((
        f'MAE  = {mae:.2f}',
        f'RMSE = {rmse:.2f}',
        f'Mean = {mu:.2f}',
        f'Std  = {sigma:.2f}'
    ))
    
    # 放在图表的右上角或左上角
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.text(0.95, 0.95, text_str, transform=plt.gca().transAxes, fontsize=12,
             verticalalignment='top', horizontalalignment='right', bbox=props)
    
    # 5. 标签与标题
    plt.title('Error Distribution Analysis (Residuals)', fontsize=14, fontweight='bold')
    plt.xlabel('Error Value (Prediction - Ground Truth)', fontsize=12)
    plt.ylabel('Frequency / Count', fontsize=12)
    plt.legend()
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"图表已保存至: {save_path}")
    
    plt.show()


def mse(inputs, target, mask, root=False):
    error = (inputs - target) ** 2 * mask
    error = error.sum() / mask.sum()
    # error = error.mean(axis=(1, 2, 3)) # XXX
    if root:
        error = np.sqrt(error)
    return error


class LLMOutputsParser():
    def __init__(self, meta_dir, data_dir, response_dir, save_dir, n_threads):
        self.meta_dir = meta_dir
        self.data_dir = data_dir
        self.response_dir = response_dir 
        self.save_dir = save_dir
        self.n_threads = n_threads
        
        '''prompt的总定义'''
        material_category_path = os.path.join(self.meta_dir, 'material_categories.json')
        with open(material_category_path, 'r') as f:
            material_descriptions = json.load(f)            
        self.material_descriptions = {}
        self.caterogy_labels = []  
        for mat in material_descriptions: 
            self.material_descriptions[mat['Material']] = mat['Description']
            self.caterogy_labels.append(mat['Material'])
        self.caterogy_labels.sort()


        self.metallic_categories = ['non_metallic', 'mixed_or_rust_metal', 'others', 'metallic']
        self.roughness_categories = ['specular', 'smooth', 'medium', 'rough', 'extreme_rough']
        self.metallic_ranges = {'non_metallic': [0.0, 0.1], 'mixed_or_rust_metal': [0.1, 0.5], 'others': [0.5, 0.9], 'metallic': [0.9, 1.0]}
        self.roughness_ranges = {'specular': [0.0, 0.1], 'smooth': [0.1, 0.3], 'medium': [0.3, 0.5], 'rough': [0.5, 0.7], 'extreme_rough': [0.7, 1.0]}
        

        self.parse_results()
        self.custom_keys = list(self.result_dict.keys())
        self.custom_keys.sort()
        self.final_result_dict = {}


    def parse_result(self, response, type=dict):
        response = response.replace('\r\n', '').replace('\n', '').replace('\r', '')

        if type == dict:         
            s = '{'
            t = '}' 
        else: 
            s = '[' 
            t = ']'
        start_flag = None
        end_flag = None
        for i in range(len(response)):
            if response[i] == s[0]:
                start_flag = i       
                break   
        for i in range(len(response)):
            if response[len(response) - 1 - i] == t[0]:
                end_flag = len(response) - 1 - i
                break     
        if start_flag is None or end_flag is None or start_flag > end_flag:
            if type == dict:         
                return {}
            else: 
                return []
        try:
            result = json.loads(response[start_flag:end_flag+1]) 
        except:
            result = repair_json(response[start_flag:end_flag+1], return_objects=True)
        return result
    
    def parse_results(self):
        responses = []
        result_names = os.listdir(self.response_dir)
        for result_name in result_names:
            if not result_name.endswith('.jsonl'):
                continue    
            with jsonlines.open(os.path.join(self.response_dir, result_name), 'r') as f: 
                for obj in f:
                    responses.append(obj)
        self.result_dict = {}
        error_num = 0
        for response in responses: 
            if 'error' in response.keys() and not response['error'] is None:
                continue
            try:
                custom_key = response['custom_id']
                raw_data = response['response']['body']["choices"][0]["message"]["content"]
                result = self.parse_result(raw_data, type=dict)
                self.result_dict[custom_key] = result 
            except:
                error_num += 1
        print('Parse error {} items!'.format(error_num))

    def judge_valid(self, result_dict, part=True):
        '''判断是否合规: 不缺失任何需要的key，且值正确
        '''
        if part:
            required_keys = ['Color', 'Material', 'MetallicValue', 'RoughnessValue', 'Feature', 'Confidence']        
            for key_ in required_keys:
                if not key_ in result_dict.keys() or result_dict[key_] is None: 
                    return False 
            try:
                if result_dict['MetallicValue'] < 0 or result_dict['MetallicValue'] > 1:
                    return False
                if result_dict['RoughnessValue'] < 0 or result_dict['RoughnessValue'] > 1:
                    return False
                if result_dict['Confidence'] <= 1:
                    return False
            except:
                return False
            return True
        else:
            required_keys = ['Feature']        
            for key_ in required_keys:
                if not key_ in result_dict.keys() or result_dict[key_] is None: 
                    return False 
            return True

    def parallel_processing(self):
        """并行处理数据的主函数"""
        pool = mp.Pool(self.n_threads)
        pool.imap(self.process_one_result, range(len(self.custom_keys)))
        pool.close()
        pool.join()
        
    def parallel_saving(self):
        """并行处理数据的主函数"""
        self.result_ids = list(self.final_result_dict.keys())
        self.result_ids.sort() 
        pool = mp.Pool(self.n_threads)
        pool.imap(self.save_one_result, range(len(self.result_ids)))
        pool.close()
        pool.join()

class ObjaverseTotalParser(LLMOutputsParser):
    def __init__(self, meta_dir, data_dir, response_dir, save_dir, n_threads):
        super().__init__(meta_dir, data_dir, response_dir, save_dir, n_threads)
        self.overall_result = {'total_images': 0, 'valid_images': 0}

    def process_one_result(self, index):
        custom_key = self.custom_keys[index]
        local_result = self.result_dict[custom_key]
        object_id, render_id = custom_key.split('-')
        gt_image_path = os.path.join(self.data_dir, object_id, 'rendering', '{}.jpg'.format(render_id)) 
        self.overall_result['total_images'] += 1
        if not os.path.exists(gt_image_path):
            return       
        valid = self.judge_valid(local_result, part=False)
        if not valid: 
            return      
        #allocate 
        self.final_result_dict[custom_key] = local_result   
        self.overall_result['valid_images'] += 1
        print('Processed {}'.format(custom_key))

    def save_one_result(self, index):
        k = self.result_ids[index]
        object_id, render_id = k.split('-')
        result_dir = os.path.join(self.save_dir, object_id)
        os.makedirs(result_dir, exist_ok=True)
        result_path = os.path.join(result_dir, '{}-annotation.json'.format(render_id))
        with open(result_path, 'w') as f: 
            json.dump(self.final_result_dict[k], f, indent=4) 

    def post_process(self):
        valid_rate = self.overall_result['valid_images'] / self.overall_result['total_images'] 
        print('Total images: {}, Valid images: {}, Valid rate: {:.4f}'.format(self.overall_result['total_images'], self.overall_result['valid_images'], valid_rate))



class ObjaversePartParser(LLMOutputsParser):
    def __init__(self, meta_dir, data_dir, response_dir, annotation_dir, save_dir, n_threads, unify=True):
        super().__init__(meta_dir, data_dir, response_dir, save_dir, n_threads)
        self.overall_result = {'total_images': 0, 'total_masks': 0, 'valid_masks': 0, 'coverage': 0.0, 'roughness_correct': 0, 'metallic_correct': 0, 'roughness_mse': 0.0, 'metallic_mse': 0.0, 
                               'gt_roughness_values': [], 'pred_roughness_values': [], 'gt_metallic_values': [], 'pred_metallic_values': []}
        self.annotation_dir = annotation_dir
        self.unify = unify

    def evaluate_one_image(self, object_id, render_id, descriptions):
        '''评估单张图准确率
           1.读取现有的mask，判断mask是否存在
           2.按照处理过的mask，组建出平均mse，和gt求结果
        '''
        def get_label(value, type_='metallic'):
            if type_ == 'metallic':
                ranges = self.metallic_ranges 
                categories = self.metallic_categories 
            else: 
                ranges = self.roughness_ranges 
                categories = self.roughness_categories 
            for i in range(len(categories)):
                s = ranges[categories[i]][0]
                t = ranges[categories[i]][1]
                if value >= s and value <= t:  
                    id_ = i         
                    label_ = categories[i]
                    break         
            return id_, label_
        full_mask_path = os.path.join(self.data_dir, object_id, 'mask', '{}.png'.format(render_id)) 
        full_mask = np.array(Image.open(full_mask_path).convert('L')) > 0 

        gt_mr_path = os.path.join(self.data_dir, object_id, 'roughness_metallic', '{}.jpg'.format(render_id)) 
        gt_mr = np.array(Image.open(gt_mr_path).convert('RGB')).astype(np.float32) / 255.0
        gt_roughness = gt_mr[:, :, 1]
        gt_metallic = gt_mr[:, :, 2]

        annotation_dir = os.path.join(self.annotation_dir, object_id, render_id)
        gt_mask_files_raw = os.listdir(annotation_dir)
        gt_mask_ids = [file.split('-')[0] for file in gt_mask_files_raw if file.endswith('-mask.png')]
        total_masks = len(gt_mask_ids)
        valid_masks = 0
        current_full_mask = np.zeros_like(gt_roughness, dtype=bool)
        pred_metallic = np.zeros_like(gt_metallic)
        pred_roughness = np.zeros_like(gt_roughness)
        roughness_correct = 0
        metallic_correct = 0
        gt_metallic_values = []
        pred_metallic_values = []
        gt_roughness_values = []
        pred_roughness_values = []

        for description in descriptions:
            #Judge mask, assert mask file exists
            mask_id = description['mask_id']
            valid_masks += 1
            gt_mask_path = os.path.join(annotation_dir, '{}-mask.png'.format(mask_id))
            gt_mask = np.array(Image.open(gt_mask_path).convert('L')) > 0 
            current_full_mask = current_full_mask | gt_mask 
            
            #Judge metallic and roughness
            gt_mean_metallic = gt_metallic[gt_mask].mean()
            gt_mean_roughness = gt_roughness[gt_mask].mean()
            pred_mean_metallic = description['MetallicValue']
            pred_mean_roughness = description['RoughnessValue'] 
            gt_metallic_values.append(gt_mean_metallic)
            pred_metallic_values.append(pred_mean_metallic)
            gt_roughness_values.append(gt_mean_roughness)
            pred_roughness_values.append(pred_mean_roughness)

            gt_metallic_id, gt_metallic_label = get_label(gt_mean_metallic, type_='metallic')
            gt_roughness_id, gt_roughness_label = get_label(gt_mean_roughness, type_='roughness')
            pred_metallic_id, pred_metallic_label = get_label(pred_mean_metallic, type_='metallic')
            pred_roughness_id, pred_roughness_label = get_label(pred_mean_roughness, type_='roughness')
            if gt_metallic_id == pred_metallic_id:
                metallic_correct += 1
            if gt_roughness_id == pred_roughness_id:
                roughness_correct += 1
            pred_metallic[gt_mask] = pred_mean_metallic
            pred_roughness[gt_mask] = pred_mean_roughness
        #计算mse
        coverage = current_full_mask.sum() / full_mask.sum()
        metallic_mse = mse(pred_metallic, gt_metallic, current_full_mask, root=False)
        roughness_mse = mse(pred_roughness, gt_roughness, current_full_mask, root=False)
        result_dict = {'total_masks': total_masks, 'valid_masks': valid_masks, 'coverage': coverage,
                       'metallic_correct': metallic_correct, 'roughness_correct': roughness_correct,
                       'metallic_mse': float(metallic_mse), 'roughness_mse': float(roughness_mse),
                       'gt_metallic_values': gt_metallic_values, 'pred_metallic_values': pred_metallic_values,
                       'gt_roughness_values': gt_roughness_values, 'pred_roughness_values': pred_roughness_values}
        pred_mr_picture = np.zeros_like(gt_mr) 
        pred_mr_picture[:, :, 1] = pred_roughness
        pred_mr_picture[:, :, 2] = pred_metallic 
        pred_mr_picture[:, :, 0] = 1.0 
        pred_mr_picture = pred_mr_picture * current_full_mask[:, :, None]
        
        return result_dict, pred_mr_picture

    def add_one_result(self, result_dict):
        self.overall_result['total_images'] += 1
        self.overall_result['total_masks'] += result_dict['total_masks']
        self.overall_result['valid_masks'] += result_dict['valid_masks']
        self.overall_result['metallic_correct'] += result_dict['metallic_correct']
        self.overall_result['roughness_correct'] += result_dict['roughness_correct']
        self.overall_result['metallic_mse'] += result_dict['metallic_mse']
        self.overall_result['roughness_mse'] += result_dict['roughness_mse']
        self.overall_result['coverage'] += result_dict['coverage']
        self.overall_result['gt_metallic_values'].extend(result_dict['gt_metallic_values'])
        self.overall_result['pred_metallic_values'].extend(result_dict['pred_metallic_values'])
        self.overall_result['gt_roughness_values'].extend(result_dict['gt_roughness_values'])
        self.overall_result['pred_roughness_values'].extend(result_dict['pred_roughness_values'])
    
    def average_results(self): 
        return_dict = {}
        return_dict['total_images'] = self.overall_result['total_images']
        return_dict['total_masks'] = self.overall_result['total_masks']
        return_dict['valid_masks'] = self.overall_result['valid_masks']
        return_dict['coverage'] = self.overall_result['coverage'] / self.overall_result['total_images']
        return_dict['mask_success_rate'] = self.overall_result['valid_masks'] / self.overall_result['total_masks']
        if self.overall_result['valid_masks'] > 0:
            return_dict['metallic_acc'] = self.overall_result['metallic_correct'] / self.overall_result['valid_masks']
            return_dict['roughness_acc'] = self.overall_result['roughness_correct'] / self.overall_result['valid_masks']
        else:
            self.overall_result['metallic_accuracy'] = 0.0
            self.overall_result['roughness_accuracy'] = 0.0
        return_dict['metallic_mse'] = self.overall_result['metallic_mse'] / self.overall_result['total_images']
        return_dict['roughness_mse'] = self.overall_result['roughness_mse'] / self.overall_result['total_images']
        return return_dict

    def process_one_result(self, index):
        custom_key = self.custom_keys[index]
        local_result = self.result_dict[custom_key]
        object_id, render_id, mask_id = custom_key.split('-')
        
        mask_path = os.path.join(self.annotation_dir, object_id, render_id, '{}-mask.png'.format(mask_id))
        gt_mr_path = os.path.join(self.data_dir, object_id, 'roughness_metallic', '{}.jpg'.format(render_id)) 

        if not os.path.exists(mask_path) or not os.path.exists(gt_mr_path):
            return        

        valid = self.judge_valid(local_result, part=True)
        if not valid: 
            print(local_result)
            return      
        
        #allocate 
        if self.unify: 
            local_result['MetallicValue'] = float(np.clip(float(local_result['MetallicValue']) - 0.1, 0.0, 1.0))
        local_result['mask_id'] = int(mask_id)
        the_key = '{}-{}'.format(object_id, render_id)
        if not the_key in self.final_result_dict: 
            self.final_result_dict[the_key] = [] 
        self.final_result_dict[the_key].append(local_result)    
        
        print('Processed {}'.format(custom_key))

    def save_one_result(self, index):
        k = self.result_ids[index]
        self.final_result_dict[k].sort(key=lambda item: item['mask_id'])
        object_id, render_id = k.split('-')
        evaluation_result, pred_mr_map = self.evaluate_one_image(object_id, render_id, self.final_result_dict[k])
        self.add_one_result(evaluation_result)
        evaluation_result.pop("gt_metallic_values", None)
        evaluation_result.pop("pred_metallic_values", None)
        evaluation_result.pop("gt_roughness_values", None)
        evaluation_result.pop("pred_roughness_values", None)
        result_dir = os.path.join(self.save_dir, object_id)
        os.makedirs(result_dir, exist_ok=True)
        result_path = os.path.join(result_dir, '{}-annotation.json'.format(render_id))
        with open(result_path, 'w') as f: 
            json.dump(self.final_result_dict[k], f, indent=4) 
        eval_path = os.path.join(result_dir, '{}-eval.json'.format(render_id))
        with open(eval_path, 'w') as f: 
            json.dump(evaluation_result, f, indent=4) 
        pred_mr_path = os.path.join(result_dir, '{}-pred_mr.png'.format(render_id)) 
        pred_mr_image = (pred_mr_map * 255).astype(np.uint8)
        Image.fromarray(pred_mr_image).save(pred_mr_path)
        print('Saved result at {}'.format(result_path))

    def post_process(self):
        '''整理对应的mr结果
        '''
        #输出最终指标 
        final_result = self.average_results()
        os.makedirs(self.save_dir, exist_ok=True)
        overall_eval_path = os.path.join(self.save_dir, 'result.json') 
        with open(overall_eval_path, 'w') as f: 
            json.dump(final_result, f, indent=4)
        print(final_result)
        #绘制误差分析图
        roughness_plot_path = os.path.join(self.save_dir, 'roughness_error_analysis.png')
        metallic_plot_path = os.path.join(self.save_dir, 'metallic_error_analysis.png')
        plot_error_analysis(self.overall_result['gt_metallic_values'], self.overall_result['pred_metallic_values'], save_path=metallic_plot_path)
        plot_error_analysis(self.overall_result['gt_roughness_values'], self.overall_result['pred_roughness_values'], save_path=roughness_plot_path)


def parse_objaverse(args): 
    meta_dir = '/home/shenguanlin/SAM/meta'
    data_dir = '/home/shenguanlin/ObjaverseRender/render'
    annotation_dir = '/home/shenguanlin/ObjaverseRender/sam_llm/sam_masks' 
    if args.part:
        response_dir = '/home/shenguanlin/ObjaverseRender/sam_llm/llm_responses/part'
        save_dir = '/home/shenguanlin/ObjaverseRender/sam_llm/part_descriptions'
        a = ObjaversePartParser(meta_dir, data_dir, response_dir, annotation_dir, save_dir, args.n_threads, unify=args.unify)
    else:
        response_dir = '/home/shenguanlin/ObjaverseRender/sam_llm/llm_responses/total'
        save_dir = '/home/shenguanlin/ObjaverseRender/sam_llm/total_descriptions'
        a = ObjaverseTotalParser(meta_dir, data_dir, response_dir, save_dir, args.n_threads)
    a.parallel_processing()
    a.parallel_saving()
    a.post_process()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="LLM Description Processing")
    parser.add_argument("--dataset", default='objaverse', type=str)
    parser.add_argument("--part", default=1, type=int)
    parser.add_argument("--n_threads", default=16, type=int)
    parser.add_argument("--unify", default=0, type=int)
    args = parser.parse_args()
    args.unify = True if args.unify == 1 else False
    if args.dataset == 'objaverse':
        parse_objaverse(args)

