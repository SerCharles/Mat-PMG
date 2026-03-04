"""

Modified from https://github.com/cvlab-columbia/zero123/blob/main/objaverse-rendering/scripts/distributed.py

"""

import glob
import json
import multiprocessing
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Optional
import os
import megfile
import tyro
import wandb
import time
import threading


file_lock = threading.Lock()

@dataclass
class Args:
    workers_per_gpu: int = 1
    """number of workers per gpu"""

    num_gpus: int = 1
    """number of gpus to use. -1 means all available gpus"""

    tag: str = "default"
    """Tag to differentiate different versions"""

    timeout: int = 3600

    output_dir: str = "/home/sgl/ObjaverseRenderNew"
    data_dir: str = '/mnt/NAS1/guoshengyu/.objaverse'


def worker(
    queue: multiprocessing.JoinableQueue,
    count: multiprocessing.Value,
    gpu: int,
    # s3: Optional[boto3.client],
) -> None:
    while True:
        item = queue.get()
        if item is None:
            break

        uid = item.split("/")[-1].split(".")[0]

        # Perform some operation on the item
        print(item, gpu)
        os.makedirs(os.path.join(args.output_dir, 'render'), exist_ok=True)
        
        render_uid_path = os.path.join(args.output_dir, 'rendered_uid.txt')
        timeout_uid_path = os.path.join(args.output_dir, 'timeout_uid.txt')
        try:
            command0 = (
                # f"export DISPLAY=:0.{gpu} &&"
                # f" GOMP_CPU_AFFINITY='0-47' OMP_NUM_THREADS=48 OMP_SCHEDULE=STATIC OMP_PROC_BIND=CLOSE "
                f" CUDA_VISIBLE_DEVICES={gpu} "
                f" blender -b -P ./data_prepare/blender_render.py --"
                f" --object_path {item}"
                f" --output_dir {os.path.join(args.output_dir, 'render')}"
                f" --render_space VIEW"
                f" --load_pose_light 0"
            )
            print(command0)
            #exit()
            result0 = subprocess.run(command0, shell=True, timeout=args.timeout)
            command1 = (    
                       f" python  ./data_prepare/render_post_process.py "
                       f" --object_path {item}" 
                       f" --output_dir {os.path.join(args.output_dir, 'render')}" 
                    )
            result1 = subprocess.run(command1, shell=True, timeout=args.timeout)
            #test_depth_path = os.path.join(args.output_dir, 'render', uid)
            '''command2 = f'CUDA_VISIBLE_DEVICES={gpu} python ./data/test_depth.py --object_path {test_depth_path}'
            result2 = subprocess.run(command2, shell=True, check=True, timeout=args.timeout) ''' 
            
            if result0.returncode != 0:
                print(f"Blender process for item {uid} returned non-zero exit code {result0.returncode}")   
                '''if megfile.smart_exists(os.path.join(args.output_dir, 'render', uid)):
                    megfile.smart_remove(os.path.join(args.output_dir, 'render', uid))'''       
            elif result1.returncode != 0:
                print(f"Post process for item {uid} returned non-zero exit code {result1.returncode}")   
                '''if megfile.smart_exists(os.path.join(args.output_dir, 'render', uid)):
                    megfile.smart_remove(os.path.join(args.output_dir, 'render', uid))'''
            else:
                pass
                '''with file_lock:
                    with open(render_uid_path, "a") as f:
                        f.write(uid + "\n")'''
        except subprocess.TimeoutExpired:
            print(f"Blender process for item {item} timed out after {args.timeout} seconds")
            '''if megfile.smart_exists(os.path.join(args.output_dir, 'render', uid)):
                megfile.smart_remove(os.path.join(args.output_dir, 'render', uid))'''
            pass
            '''with file_lock:
                with open(timeout_uid_path, "a") as f:
                    f.write(uid + "\n")'''
        finally:
            with count.get_lock():
                count.value += 1

            queue.task_done()
            time.sleep(0.02)

def initialize_rendering(args):
    save_path = os.path.join(args.output_dir, 'render')
    os.makedirs(save_path, exist_ok=True)
    #rendered_uid = os.path.join(args.output_dir, 'rendered_uid.txt')
    
    #初始化，判断哪些已经render完，需要render哪些 
    with open('./meta/pbr_train_list_new.txt', 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    with open('./meta/arb_test_list.txt', 'r') as f:  
        lines_test = f.readlines()
        lines_test = [line.strip() for line in lines_test]
    pbr_ids = lines + lines_test
    pbr_ids.sort() 
    pbr_paths = []
    with open('./meta/objaverse_path.json', 'r') as f:
        objaverse_paths = json.load(f)
    for pbr_id in pbr_ids: 
        pbr_path = os.path.join(args.data_dir, objaverse_paths[pbr_id])
        pbr_paths.append(pbr_path)
    
    #判断哪些已经render完
    rendered_ids = []
    for pbr_id in pbr_ids:
        if os.path.exists(os.path.join(save_path, pbr_id)):
            if os.path.exists(os.path.join(save_path, pbr_id, 'albedo')):
                albedo_files = os.listdir(os.path.join(save_path, pbr_id, 'albedo'))
                albedo_files = [albedo_file for albedo_file in albedo_files if albedo_file.endswith('.jpg')]
                albedo_num = len(albedo_files)
                if albedo_num == 10:
                    rendered_ids.append(pbr_id)
                else:
                    os.system('rm -rf ' + os.path.join(save_path, pbr_id))
            else:
                os.system('rm -rf ' + os.path.join(save_path, pbr_id))
            
                    
    return pbr_ids, pbr_paths, rendered_ids
    
    
if __name__ == "__main__":

    start_i = time.time()

    args = tyro.cli(Args)

    pbr_ids, pbr_paths, rendered_ids = initialize_rendering(args)
    print(f"Total {len(pbr_paths)} models to render")
    print(f"Total {len(rendered_ids)} models already rendered")
    queue = multiprocessing.JoinableQueue()
    count = multiprocessing.Value("i", 0)


    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_list = list(map(int, visible_devices.split(","))) if visible_devices else list(range(args.num_gpus))

    ## Start worker processes on each of the GPUs
    for gpu_i in range(args.num_gpus):
        for worker_i in range(args.workers_per_gpu):
            worker_i = gpu_i * args.workers_per_gpu + worker_i
            process = multiprocessing.Process(
                # target=worker, args=(queue, count, gpu_i, s3)
                target=worker, args=(queue, count, gpu_list[gpu_i])
            )
            process.daemon = True
            process.start()
    
    
    real_pbr_paths = []
    for pbr_path in pbr_paths:
        id_ = pbr_path.split("/")[-1].split(".")[0]
        if id_ in rendered_ids:
            print(f"Model {id_} already rendered, skipping...")
            continue
        real_pbr_paths.append(pbr_path)
    print(f"Total {len(real_pbr_paths)} models to render")
    #print(real_pbr_paths)
    for pbr_path in real_pbr_paths:
        queue.put(pbr_path)


    # Wait for all tasks to be completed
    queue.join()

    # Add sentinels to the queue to stop the worker processes
    for i in range(args.num_gpus * args.workers_per_gpu):
        queue.put(None)

    
    # Wait for all processings to finish
    for p in multiprocessing.active_children():
        p.join()
    
    end_i = time.time()
    len_model_keys = len(pbr_paths)
    print(f"Finished all {len_model_keys} models in " + f"{end_i - start_i}" + " seconds !!!!!!!!!!!!!!!!!!!!!" )
