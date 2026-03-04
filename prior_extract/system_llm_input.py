'''生成llm描述文本的代码--整合好concat image和文本prompt
豆包api限制文件大小，我也得限制输入json文件的大小
图片压缩成base64喂给json
'''
import os               
import json
import csv
import base64
import argparse
import jsonlines
import tos
import time
import multiprocessing.dummy as mp

def list_to_str(list_):
    string = '[' + ', '.join(list_) + ']'
    return string

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

class LLMInputGenerator():
    def __init__(self, source_dir, target_dir, meta_dir, tos_dir, max_objects=500000, n_threads=1):
        self.source_dir = source_dir 
        self.target_dir = target_dir 
        self.meta_dir = meta_dir 
        self.max_objects = max_objects 
        self.tos_dir = tos_dir
        self.n_threads = n_threads

        #读取tos信息
        self.ak = 'AKLTMWE5YjA1ODRkZDU5NDE2YjhmNjBmZGQ4MTI0NDI2MTM'
        # 从环境变量中获取秘密密钥（SK）
        self.sk = 'WkRaaVlUVmxNMlZtTW1WbE5HTXlOamcxWm1VeE1tSmpNbVJqWWpZellURQ=='
        # your endpoint 和 your region 填写Bucket 所在区域对应的Endpoint。# 以华北2(北京)为例，your endpoint 填写 tos-cn-beijing.volces.com，your region 填写 cn-beijing。
        self.endpoint = "tos-cn-beijing.volces.com"
        self.region = "cn-beijing"
        self.bucket = 'sam-llm'
        self.client = tos.TosClientV2(self.ak, self.sk, self.endpoint, self.region)

        #是否在prompt里直接把result归一化？这很重要
        
        self.init_prompts()

        self.all_requests_part = []
        self.all_requests_total = []
    
    def init_prompts(self):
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
        self.metallic_description_frame = "{} denotes metallic between [{}, {}]."
        self.roughness_description_frame = "{} denotes roughness between [{}, {}]."
        self.metallic_descriptions = ''
        for name in self.metallic_categories: 
            range_ = self.metallic_ranges[name]
            metallic_description = self.metallic_description_frame.format(name, range_[0], range_[1])
            self.metallic_descriptions += metallic_description
        self.roughness_descriptions = ''
        for name in self.roughness_categories:
            range_ = self.roughness_ranges[name]
            roughness_description = self.roughness_description_frame.format(name, range_[0], range_[1])
            self.roughness_descriptions += roughness_description


        self.object_prompt = '''The object for you to describe is: %s.\n'''

        self.part_prompt = """
            # Role
            You are an expert in Computer Vision and PBR Material Analysis. You are acting as a "Micro-Material Decoder."

            # Input Analysis (The Triptych)
            The input image is a composite of three panels. You must synthesize them:
            1.  **Left (Global Context & Location):** Shows the full object. **Look for the RED BOUNDING BOX.** This box pinpoints the EXACT location of the target part relative to the whole object.
            2.  **Center (Exact Shape):** The target pixels are highlighted with a **semi-transparent cyan overlay**. Use this to define the part's precise boundary.
            3.  **Right (Detail Texture):** A zoomed-in view for texture analysis.

            # Critical Analysis Rules
            1.  **Strict Visual Estimation:** Estimate the roughness strictly based on **what you see**. Do NOT apply any mental adjustments for sensor bias. Output the raw visual roughness.
            2.  **Ignore Overlay Tint:** In the Center panel, ignore the cyan tint of the mask.
            3.  **Material Logic:**
                * **Sharp, bright highlights** = Metal / Low Roughness.
                * **Diffused, dull colors** = Dielectric / High Roughness.

            # Task: Material Estimation
            First, assess the **Confidence Level** on a scale of **1 to 4**.
            This score represents the **Trustworthiness** of the material data.

            **Scoring Criteria (Strict Hierarchy):**
            * **4 (Perfect - Double Confirmation):**
                * **Context:** The RED BOX in the Left Panel clearly indicates the part's function (e.g., "Gun Trigger").
                * **AND Detail:** The Right Panel is **SHARP** and shows clear surface grain or specular highlights.
            * **3 (Visual High - Texture Priority):**
                * **Detail:** The Right Panel is **SHARP** and texture is readable.
                * **Context:** The Left Panel might be unclear or the part is generic, BUT the visual material evidence is strong.
            * **2 (Context High - Inference Priority):**
                * **Context:** The Left Panel clearly identifies the part (e.g., "I know this is a screw on a gun").
                * **Detail:** The Right Panel is **BLURRY, PIXELATED, or SMALL**. (We rely on object identity to infer material, not pixel detail).
            * **1 (Low - Trash):**
                * Image is pitch black, invisible, pure noise, or completely ambiguous.

            Then, analyze the highlighted part and output a Python dictionary.

            ## Output Requirements
            1.  Output ONLY the Python dictionary object.
            2.  Structure must match the format below.
            3.  Use `None` for missing values.
            4.  Do not use Markdown formatting.

            ## Dictionary Template
            {
                "Confidence": int, # 1, 2, 3, or 4. See criteria above.
                "Color": "String", # Max 5 words. Intrinsic color.
                "Material": "String", # Max 5 words.
                "MetallicValue": float, # Float [0.0, 1.0].
                "RoughnessValue": float, # Float [0.0, 1.0]. 
                "Feature": "String" # Max 50 words. Describe visual texture features.
            }
            """

        self.total_desc_prompt = '''
            As an AI assistant, your task is to:  
            - Accept user-uploaded images  
            - Analyze visual attributes (color, material, etc.) within user-specified areas  
            - Generate machine-readable structured data outputs  
            
            Please use its visual characteristics along with your existing knowledge to describe the object shown in the uploaded image.

            Your output should be a well-structured Python dictionary with these requirements:
            1. Output ONLY the Python dictionary object with no additional text
            2. Strictly follow Python syntax rules
            3. Dictionary structure must match this format:
            {
                "Feature": "part_visual_feature" (String with no more than 50 words to describe notable visual feature of the object)
            }
            Additional requirements:
            - Wrap all strings in double quotes, and double quotes should not be found inside strings
            - Represent missing values as None
            - Escape double quotes within strings using \"
            Ensure the output can be directly parsed by Python's ast.literal_eval()'''

    def get_one_request(self, full_prompt, image_path, request_id): 
        '''生成一个request
            输入：文本的完整prompt，图片在tos的存储位置，request_id（根据不同数据集不同，是分辨这个request的唯一id） 
        '''
        image_url = self.client.pre_signed_url(
                    tos.HttpMethodType.Http_Method_Get,
                    bucket=self.bucket,
                    key=image_path,
                    expires=604800).signed_url

        
        request = {"custom_id": request_id, 
                    "body":{
                        "messages":
                            [{"role": "user",
                                "content":
                                    [{"type": "text",
                                    "text": full_prompt},
                                    {"type": "image_url",
                                    "image_url": {"url": image_url
                        }}]}]}}
        return request

  
    def dump_requests(self, type, save_id, requests):
        if len(requests) == 0:
            return
        os.makedirs(os.path.join(self.target_dir, type), exist_ok=True)
        save_path = os.path.join(self.target_dir, type, 'request_file_{}.jsonl'.format(save_id))
        with jsonlines.open(save_path, 'w') as writer:
            writer.write_all(requests) 
        '''with open(save_path, 'w') as f:
            for request in requests: 
                request_str = json.dumps(request)
                f.write(request_str + '\n')'''

    def parallel_processing(self):
        """并行处理数据的主函数"""
        self.get_total_inputs()
        pool = mp.Pool(self.n_threads)
        pool.imap(self.get_one_part_input, range(len(self.pbr_ids)))
        pool.close()
        pool.join()

        self.all_requests_part.sort(key=lambda x: x['custom_id'])
        type_ = 'part'

        current_flag = 0 
        while current_flag < len(self.all_requests_part):
            current_save_id = current_flag // self.max_objects
            current_requests = self.all_requests_part[current_flag: current_flag + self.max_objects]
            self.dump_requests(type_, current_save_id, current_requests)
            current_flag += self.max_objects
        


class ObjaverseGenerator(LLMInputGenerator):
    def __init__(self, source_dir, target_dir, meta_dir, tos_dir, max_objects=500000, n_threads=1):
        super().__init__(source_dir, target_dir, meta_dir, tos_dir, max_objects=max_objects, n_threads=n_threads)
        #读取基本信息 
        self.prompt_dict = {}
        with open(os.path.join(self.meta_dir, 'Cap3D_automated_Objaverse_full.csv'), 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                self.prompt_dict[row[0]] = row[1]

        
        with open(os.path.join(self.meta_dir, 'pbr_train_list_new.txt'), 'r') as f:
            lines = f.readlines()
            lines = [line.strip() for line in lines]
        with open(os.path.join(self.meta_dir, 'arb_test_list.txt'), 'r') as f:  
            lines_test = f.readlines()
            lines_test = [line.strip() for line in lines_test]
        self.pbr_ids = lines + lines_test
        self.pbr_ids.sort() 


        '''

        with open(os.path.join(self.meta_dir, 'arb_test_list.txt'), 'r') as f:  
            lines_test = f.readlines()
            lines_test = [line.strip() for line in lines_test]
        self.pbr_ids = lines_test[0::10]
        self.pbr_ids.sort() 
        '''

    def get_total_inputs(self):
        '''对全体进行描述的prompt生成
        '''
        full_prompt = self.total_desc_prompt
        for i in range(len(self.pbr_ids)):
            object_id = self.pbr_ids[i] 
            for j in range(10): 
                render_id = "{:03d}_0001".format(j) 
                request_id = '{}-{}'.format(object_id, render_id) 
                image_path = os.path.join(self.tos_dir, 'total', object_id, render_id + '.jpg') 
                request = self.get_one_request(full_prompt, image_path, request_id)
                if request is None:
                    continue
                self.all_requests_total.append(request)  
        self.dump_requests('total', 0, self.all_requests_total)

    def get_one_part_input(self, idx):
        start = time.time()
        object_id = self.pbr_ids[idx]
        if not object_id in self.prompt_dict:
            object_description = 'an object'
        else:
            object_description = self.prompt_dict[object_id]
        full_prompt = self.object_prompt % (object_description) + self.part_prompt
        for j in range(10): 
            render_id = "{:03d}_0001".format(j) 
            if not os.path.exists(os.path.join(self.source_dir, object_id, render_id)):
                continue
            mask_names = os.listdir(os.path.join(self.source_dir, object_id, render_id))
            mask_names.sort()
            for mask_name in mask_names: 
                if not mask_name.endswith('concated.jpg'):
                    continue 
                mask_id = mask_name.split('-')[0]
                request_id = '{}-{}-{}'.format(object_id, render_id, mask_id) 
                image_path = os.path.join(self.tos_dir, 'masks', object_id, render_id, '{}-concated.jpg'.format(mask_id)) 
                request = self.get_one_request(full_prompt, image_path, request_id)
                if request is None:
                    continue
                self.all_requests_part.append(request)
        end = time.time()
        print('Generate {} costs {:.2f}s!'.format(object_id, end - start))



def get_inputs_objaverse(n_threads=16):
    source_dir = '/home/shenguanlin/ObjaverseRender/sam_llm/sam_masks'
    tos_dir = 'Objaverse'
    target_dir = '/home/shenguanlin/ObjaverseRender/sam_llm/llm_prompts1'
    meta_dir = '/home/shenguanlin/SAM/meta'
    a = ObjaverseGenerator(source_dir, target_dir, meta_dir, tos_dir, n_threads=n_threads)
    a.parallel_processing()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="LLM Description Processing")
    parser.add_argument("--dataset", default='objaverse', type=str)
    parser.add_argument("--n_threads", default=1, type=int)

    args = parser.parse_args()
    if args.dataset == 'objaverse':
        get_inputs_objaverse(n_threads=args.n_threads)