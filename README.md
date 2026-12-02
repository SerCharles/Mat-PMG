# Mat-PMG 

Official PyTorch implementation of the paper **"Mat-PMG: Addressing Material Ambiguity in Object-Centric PBR Estimation via Part-aware Multimodal Guidance"** .

## 1. Installation

Our environment has been tested on **Ubuntu**, **CUDA 11.8**, and **NVIDIA A800** GPUs.

Since our codebase is built upon IDArb, please clone the repository and set up the environment as follows:

```bash
# Create and activate conda environment
conda create -n idarb python=3.8 -y
conda activate idarb

# Install PyTorch
conda install pytorch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 pytorch-cuda=11.8 -c pytorch -c nvidia

# Install dependencies
pip install -r requirements.txt
```

## 2. Data Preparation

### 2.1 Rendering Objaverse Data
* **Training List:** `./meta/pbr_train_list_new.txt`
* **Test List:** `./meta/arb_test_list.txt`
* **Test Data Info:** `./meta/validate_data_infos.json` (Can be parsed using the `init_from_data_info` function in `./idarbdiffusion/data/my_mv_dataset.py`).

We use **Blender 3.2.2** for rendering. Please ensure it is installed before running the script:

```bash
python ./data_prepare/distributed_render.py \
    --workers_per_gpu [NUM] \
    --num_gpus [NUM] \
    --data_dir [PATH_TO_OBJAVERSE] \
    --output_dir [OUTPUT_DIR]
```

### 2.2 Multimodal Prior Extraction Pipeline

Our method requires extracting part-wise masks and MLLM annotations. The pipeline consists of the following steps:

#### Step 1: Prepare Coarse PBR Predictions
You need to generate coarse PBR predictions for each view (we used a fine-tuned multi-view IDARB). *Note: The metallic and roughness maps here should be grayscale images.*
> **Tip:** For convenience, we provide the test split results in `BASELINE_RESULTS_ALL` for quick evaluation without running this step manually.

#### Step 2: Extract Masks via BM-SAM
Run BM-SAM guided by the coarse PBR to obtain part masks and concatenated images for subsequent MLLM annotation:
```bash
python ./prior_extract/system_sam.py \
    --sam_path $YOUR_SAM_MODEL_PATH \
    --source_dir $OBJAVERSE_BASE_DIR \
    --save_dir $OBJAVERSE_BASE_DIR/sam_llm/sam_masks \
    --pbr_pred_dir $YOUR_COARSE_PBR_DIR
```

#### Step 3: MLLM Annotation (Seed-VL 1.6)
We use Seed-VL 1.6 to generate text descriptions. This process relies on cloud-based batch inference (e.g., Volcengine).
1. Upload the rendered images, SAM masks, and concatenated images to your OSS.
2. Generate batch requests: refer to `./prior_extract/system_llm_input.py`.
3. Perform batch inference via the official Seed-VL API.
4. Decode batch responses: refer to `./prior_extract/system_llm_output.py`.

#### Step 4: Post-processing
Limit the maximum number of masks per view (≤20) to ensure efficiency:
```bash
python ./prior_extract/resort_masks.py \
    --annotation_dir $OBJAVERSE_BASE_DIR/sam_llm/part_descriptions \
    --mask_dir $OBJAVERSE_BASE_DIR/sam_llm/sam_masks \
    --target_dir $OBJAVERSE_BASE_DIR/sam_llm/part_descriptions_resorted
```
Generate the RGB explicit mask map:
```bash
python ./prior_extract/get_mask_map.py --data_root $OBJAVERSE_BASE_DIR
```

#### Final Data Directory Structure
After preparation, your `$OBJAVERSE_BASE_DIR` should look like this:
```text
$OBJAVERSE_BASE_DIR/
├── render/
│   └── OBJECT_ID/
│       ├── intrinsics.npy
│       ├── pose/               # Camera poses
│       ├── mask/               # Foreground masks
│       ├── rendering/          # RGB images
│       ├── roughness_metallic/ # R=1, G=roughness, B=metallic
│       └── normal/             # Normal maps
└── sam_llm/
    ├── total_descriptions/           # Global text descriptions
    ├── sam_masks/                    # Fragmented masks
    ├── part_descriptions_resorted/   # Filtered part-wise descriptions
    └── mask_maps/                    # Explicit colored mask maps
```
*(Test data download link: `https://pan.baidu.com/s/1UtbePLMWOx3c4epVSxMxOw?pwd=7y4q`)*

---

## 3. Model Weights

Please download the required pre-trained models and update the paths (`stable_diffusion_path`, `idarb_path`, `dino_path`) in your `.yaml` config files.

* **Mat-PMG Checkpoint (Ours):** [`Ours`](https://pan.baidu.com/s/1f7d8wjdANOgz__c58BZ2og?pwd=79cs) *(Contains our trained U-Net; other modules are frozen and identical to IDARB)*
* **IDARB Official Checkpoint:** [`IDArb`](https://huggingface.co/lizb6626/IDArb/tree/main) *(Used as the base model)*
* **Stable Diffusion:** [`sd21-base-zsnr-laionaes5`](https://huggingface.co/ByteDance/sd2.1-base-zsnr-laionaes5/tree/main)
* **DINOv2 Base:** [`dinov2-base`](https://huggingface.co/facebook/dinov2-base)

## 4. Inference

Update your checkpoint and data paths (stable_diffusion_path, idarb_path, dino_path, output_dir, dataset_root.objaverse) in `./configs/MY_BEST.yaml`, 


hen run the evaluation script:

```bash
python validate.py \
    --dataset test \
    --use_data_info 1 \
    --data_info_path ./meta/validate_data_infos.json \
    --config ./configs/MY_BEST.yaml \
    --data_dir $YOUR_OBJAVERSE_BASE_DIR \
    --save_dir $YOUR_SAVE_DIR \
    --CKPT_DIR $YOUR_CKPT_DIR
```

## 5. Progressive Training

Our model is trained in three progressive stages. We use `accelerate` for distributed training (e.g., on 2x A100 GPUs, total batch size = 8).

**Stage 1: Global Text Priors Only (10k iters)**
```bash
accelerate launch --config_file configs/acc/2gpu.yaml \
    train.py --config ./configs/global_text.yaml
```

**Stage 2: Global Text + Global Image (DINO) Priors (10k iters)**
* *Preparation:* Copy the official IDARB checkpoint to a new directory (`CKPT_BASE_1`). Replace its `unet` folder with the U-Net weights obtained from Stage 1. Update `idarb_path` in the yaml to point to `CKPT_BASE_1`.
```bash
accelerate launch --config_file configs/acc/2gpu.yaml \
    train.py --config ./configs/global_dino.yaml
```

**Stage 3: Global + Part-wise Text + Mask Map Priors (8k iters)**
* *Preparation:* Copy the checkpoint from Stage 2 (`CKPT_BASE_2`), replace the U-Net weights, and update `idarb_path` in the yaml accordingly.
```bash
accelerate launch --config_file configs/acc/2gpu.yaml \
    train.py --config ./configs/part.yaml
```

## 6. Citation

If you find our work or codebase useful, please consider citing:

```bibtex
@misc{shen2026matpmgaddressingmaterialambiguity,
      title={Mat-PMG: Addressing Material Ambiguity in Object-Centric PBR Estimation via Part-aware Multimodal Guidance}, 
      author={Guanlin Shen and Jingwei Huang and Hao Pan and Bin Wang},
      year={2026},
      eprint={2612.01532},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.01532}, 
}
```
