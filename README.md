

<div align ="center">
<h1> Dual-Flow </h1>
<h3> Transferable Multi-Target, Instance-Agnostic Attacks via In-the-wild Cascading Flow Optimization </h3>

[Yixiao Chen](https://scholar.google.com/citations?hl=zh-CN&user=c1lNhyUAAAAJ)<sup>1,\*</sup>, Shikun Sun<sup>1,\*</sup>, Jianshu Li<sup>2</sup>, Ruoyu Li<sup>2</sup>, Zhe Li<sup>2</sup>,  Junliang Xing<sup>1</sup>

<sup>1</sup> Tsinghua University,
<sup>2</sup> Ant Group

<b>NeurIPS 2025</b>

(\* equal contribution)

[![arxiv paper](https://img.shields.io/badge/arXiv-Paper-red)](https://arxiv.org/pdf/2502.02096)
[![checkpoints](https://img.shields.io/badge/HuggingFace-🤗-green)](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow)

</div>


## News
`[2025-10-18]:` The code and models have been released! We have improved the training resolution of the models and achieved better results compared to the original paper. Both old weights (for reproducing paper results) and new weights (better performance) are available.\
`[2025-09-19]:` Our Dual-Flow has been accepted by NeurIPS 2025 🚀 !\
`[2025-02-05]:` We have released the [preprint of Dual-Flow](https://arxiv.org/abs/2502.02096)!


## Preparation

### Installation

Follow these steps to configure the environment:
```bash
conda create -n dualflow python=3.12
pip install -r requirements.txt
```


### Datasets

Download datasets:
Training set: [ImageNet](https://image-net.org/)

Validation set: [ImageNet NeurIPS validation set](https://www.kaggle.com/c/nips-2017-non-targeted-adversarial-attack)

You also need `imagenet_class_index.json` in the working directory.

The `$DATASET_DIR` should be organized as follows:

```
data/
├── imagenet/
│   └── train/
│       ├── n01440764/
│       │   ├── n01440764_10026.JPEG
│       │   ├── n01440764_10027.JPEG
│       │   ├── n01440764_10029.JPEG
│       │   ├── ...   
│       │   └── n01440764_15049.JPEG
│       ├── n01443537/   
│       │   ├── n01443537_10026.JPEG
│       │   ├── n01443537_10027.JPEG
│       │   ├── ...        
│       │   └── n01443537_15049.JPEG
│       └── ...                
└── imagenet-nips-val/   
    ├── categories.csv  
    ├── images.csv  
    └── images/  
        ├── 000b7d55b6184b08.png
        ├── 001b5e6f1b89fd3b.png
        ├── 00312c7e7196baf4.png
        └── ...  

```


### Weights
We provide LoRA weights trained for multi-target tasks using `Res152` and `Incv3` as surrogate models, as well as weights further fine-tuned for 8 individual classes.

Note that in the original paper, we set the resolution for fine-tuning the diffusion model based on the resolution at which the surrogate models process images. Specifically, for Res152, which has an input resolution of $224 \times 224$, we also set the image resolution processed by the diffusion model to $224 \times 224$; for Incv3, which has an input resolution of $299 \times 299$, we set the image resolution processed by the diffusion model to $304 \times 304$ (only supporting multiples of 8).

However, as the base model, the diffusion model was originally trained at a resolution of $512 \times 512$. We used too small a resolution during fine-tuning, which limited its capabilities.

Therefore, we retrained a new version of the model with a larger unified resolution of $352 \times 352$ (due to computational resource considerations) and indeed observed significant performance improvements (especially for the previously lower-resolution Res152 model).

We provide both new and old model weights here. You can use the old weights to reproduce the experimental results from the paper and try the new weights to achieve better performance.

#### Old Weights (for Reproducing Paper Results)
| Source | Multi-Targeted | 62 | 150 | 426 | 507 | 590 | 715 | 843 | 952 |
| :----: | :----: | :----: | :----: | :----: | :----: | :----: | :----: | :----: | :----: |
| Res152  |[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152_paper/multi.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152_paper/62.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152_paper/150.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152_paper/426.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152_paper/507.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152_paper/590.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152_paper/715.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152_paper/843.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152_paper/952.safetensors)|
| Incv3 |[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3_paper/multi.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3_paper/62.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3_paper/150.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3_paper/426.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3_paper/507.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3_paper/590.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3_paper/715.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3_paper/843.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3_paper/952.safetensors)|


#### New Weights

| Source | Multi-Targeted | 62 | 150 | 426 | 507 | 590 | 715 | 843 | 952 |
| :----: | :----: | :----: | :----: | :----: | :----: | :----: | :----: | :----: | :----: |
| Res152 |[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152/multi.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152/62.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152/150.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152/426.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152/507.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152/590.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152/715.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152/843.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/res152/952.safetensors)|
| Incv3  |[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3/multi.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3/62.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3/150.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3/426.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3/507.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3/590.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3/715.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3/843.safetensors)|[LoRA](https://huggingface.co/cyxxxxxxxxxx/Dual-Flow/resolve/main/incv3/952.safetensors)|

## Training

To use distributed training, please configure using `accelerate config`, refer to [here](https://huggingface.co/docs/accelerate/package_reference/cli).

Using `res152` as the surrogate model as an example. Execute multi-target training on 2 GPUs: 

```bash
CUDA_VISIBLE_DEVICES="0,1" accelerate  launch  --main_process_port 20000 train.py \
  --pretrained_model_name_or_path="stable-diffusion-v1-5/stable-diffusion-v1-5" \
  --dataset_dir="$DATASET_DIR/imagenet/train" \
  --model_type=res152 \
  --attack_mode=multi_targeted \
  --train_batch_size=4 \
  --max_train_steps=50000 \
  --learning_rate=2.5e-05 \
  --checkpointing_steps=5000 \
  --seed=0
```

Based on the existing LoRA obtained from multi-target training, further fine-tune for single target. Using class `150` as an example:

```bash
CUDA_VISIBLE_DEVICES="0" accelerate  launch  --main_process_port 20000 train.py \
  --pretrained_model_name_or_path="stable-diffusion-v1-5/stable-diffusion-v1-5" \
  --dataset_dir="$DATASET_DIR/imagenet/train" \
  --lora_path="output/multi_targeted/res152/checkpoint-50000/pytorch_lora_weights.safetensors" \
  --model_type=res152 \
  --attack_mode=single_targeted \
  --target_class=150 \
  --train_batch_size=4 \
  --max_train_steps=10000 \
  --learning_rate=1e-05 \
  --checkpointing_steps=5000 \
  --seed=0
```

## Generating Adversarial Examples

Once training is complete, you can generate adversarial examples for targeted attacks on the ImageNet NeurIPS validation set. This process requires no access to the surrogate model or target model.

**Note** To apply the old weights for reproducing paper results, you need to add the `--paper_method` parameter.

For multi-target attacks:

```bash
python eval.py \
  --pretrained_model_name_or_path="stable-diffusion-v1-5/stable-diffusion-v1-5" \
  --dataset_dir="$DATASET_DIR/imagenet-nips-val" \
  --attack_mode=multi_targeted \
  --lora_path="output/multi_targeted/res152/checkpoint-50000/pytorch_lora_weights.safetensors" \
  --training_model_type=res152 \
  --adv_clip 
```

For single-target attacks, using target class `150` as an example:


```bash
python eval.py \
  --pretrained_model_name_or_path="stable-diffusion-v1-5/stable-diffusion-v1-5" \
  --dataset_dir="$DATASET_DIR/imagenet-nips-val" \
  --attack_mode=single_targeted \
  --lora_path="output/single_targeted/res152/150/checkpoint-10000/pytorch_lora_weights.safetensors" \
  --target_class=150 \
  --training_model_type=res152 \
  --adv_clip 
```

You can specify the items to be generated through command line arguments.

|Command Line Argument|Description|
|:--:|:--:|
|`--adv_noclip`|Unclipped samples generated by the model|
|`--adv_clip`|Clipped adversarial samples ensuring compliance with adversarial norm requirements. We use these samples to test attack success rates|
|`--pert`|The difference (adversarial perturbation) between clipped adversarial samples and clean samples|
|`--clean`|Clean samples|

## Inference

After generating adversarial examples, you can test the targeted attack success rate of these samples on victim models.

Make sure to place folders containing adversarial samples for all 8 classes in the `--example_dir` directory, so you can use the following command to test on 8 classes, and the script will automatically calculate the average success rate across the 8 classes.

```bash
python inference.py \
  --example_dir="generated_examples/res152/multi_targeted/adv_clip" \
  --model_t=normal
```

If you only want to test on a specific class, you can specify it using the `--target_class` parameter:

```bash
python inference.py \
  --example_dir="generated_examples/res152/single_targeted/adv_clip" \
  --model_t=normal \
  --target_class=150
```

You can use the `--model_t` parameter to specify different model groups:

|Option|Victim Models|
|:--:|:--:|
|`normal`|Inc-v3, Inc-v4, Inc-Res-v2, Res-152, DN-121, GoogleNet, VGG-16|
|`robust`|Inc-v3-adv, IR-v2-ens, Res50-SIN, Res50-IN, Res50-fine, Res50-Aug|
|`transformer`|ViT-B/16, CaiT-S/24, Visformer-S, DeiT-B, LeViT-256, TNT-S|

Of course, you can also directly specify a specific model, such as `vgg16`.

## Acknowledgment
The development of Dual-Flow is based on [Diffusers](https://github.com/huggingface/diffusers), [CGNC](https://github.com/ffhibnese/CGNC_Targeted_Adversarial_Attacks) and [C-GSP](https://github.com/ShawnXYang/C-GSP). Thanks for these great works and open source.

## Citation
If you find Dual-Flow is useful in your research or applications, please consider giving us a star 🌟 and citing it by the following BibTeX entry.

```bibtex
@article{chen2025dual,
  title={Dual-Flow: Transferable Multi-Target, Instance-Agnostic Attacks via In-the-wild Cascading Flow Optimization},
  author={Chen, Yixiao and Sun, Shikun and Li, Jianshu and Li, Ruoyu and Li, Zhe and Xing, Junliang},
  journal={arXiv preprint arXiv:2502.02096},
  year={2025}
}
```

## License
This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.
