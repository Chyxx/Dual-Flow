#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 Yixiao Chen, Shikun Sun, Jianshu Li, Ruoyu Li, Zhe Li, Junliang Xing
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Training script for Dual-Flow. Based on HuggingFace diffusers fine-tuning script."""

import argparse
import json
import math
import os
import random

import safetensors
import torch
import torch.nn.functional as F
import torch.utils.data
import torchvision
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed

from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

import diffusers
from diffusers import AutoencoderKL, StableDiffusionPipeline, UNet2DConditionModel,DDIMScheduler,DDIMInverseScheduler
from diffusers.optimization import get_scheduler
from diffusers.utils import convert_state_dict_to_diffusers, convert_all_state_dict_to_peft

from diffusers.utils.torch_utils import is_compiled_module

from utils import  get_classes, normalize, unnormalize_ddpm, budget
import torch.nn as nn


from tqdm import tqdm
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import argparse
Image.MAX_IMAGE_PIXELS = None


def parse_args():
    parser = argparse.ArgumentParser(description="Train Dual-Flow")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=4,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=5000,
        help=(
            "Save a checkpoint of the training state every X updates."
        ),
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=16,
        help=("The dimension of the LoRA update matrices."),
    )
    
    parser.add_argument('--eps', type=int, default=16, help='Perturbation budget')
    parser.add_argument('--label_flag', type=str, default='N8', help='Label nums: N8, C20,...,C200')
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument('--output_root', type=str, default='output')
    parser.add_argument('--model_type', type=str, default='res152', help='Source model')
    parser.add_argument('--target_class', type=int, default=150)
    parser.add_argument('--n_class', type=int, default=1000)
    parser.add_argument('--attack_mode', type=str, default="multi_targeted")
    parser.add_argument('--lora_path', type=str, default=None)
    parser.add_argument('--label_to_caption_path', type=str, default="imagenet_class_index.json")
    parser.add_argument('--s_for', type=int, default=6)
    parser.add_argument('--s_gen', type=int, default=6)
    parser.add_argument('--num_timesteps', type=int, default=20)
    
    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    return args

def main():
    torch.set_float32_matmul_precision('high')
    args = parse_args()
    if args.attack_mode == "single_targeted":
        output_dir = os.path.join(args.output_root, args.attack_mode, args.model_type, str(args.target_class))
    else:
        output_dir = os.path.join(args.output_root, args.attack_mode, args.model_type)
    eps = args.eps / 255.
    label_set = get_classes(args.label_flag)

    accelerator_project_config = ProjectConfiguration(project_dir=output_dir)
    accelerator = Accelerator(
        mixed_precision=args.mixed_precision,
        project_config=accelerator_project_config,
    )

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)

    weight_dtype = torch.float32

    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    unet_origin = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    
    ddim_scheduler = DDIMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    ddim_inv_scheduler = DDIMInverseScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

    ddim_inv_scheduler.set_timesteps(args.num_timesteps, device=accelerator.device)
    timesteps_inverse = ddim_inv_scheduler.timesteps[:args.s_for]
    ddim_scheduler.set_timesteps(args.num_timesteps, device=accelerator.device)
    timesteps = ddim_scheduler.timesteps[-args.s_gen:]

    if args.model_type == 'incv3':
        classifier = torchvision.models.inception_v3(pretrained=True)
    elif args.model_type == 'res152':
        classifier = torchvision.models.resnet152(pretrained=True)
    else:
        raise NotImplementedError

    classifier.eval()

    criterion = nn.CrossEntropyLoss()

    unet.requires_grad_(False)
    unet_origin.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    classifier.requires_grad_(False)

    for param in unet.parameters():
        param.requires_grad_(False)

    unet.to(accelerator.device, dtype=weight_dtype)
    unet_origin.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    classifier.to(accelerator.device, dtype=weight_dtype)

    unet_lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0", "add_k_proj", "add_v_proj"],
    )
    unet.add_adapter(unet_lora_config)

    if args.attack_mode == "single_targeted" and args.lora_path is not None:
        lora_state_dict = safetensors.torch.load_file(args.lora_path)
        unet_lora_state_dict = {}
        for key in lora_state_dict.keys():
            if key.startswith("unet."):
                new_key = key[len("unet."):]
                unet_lora_state_dict[new_key] = lora_state_dict[key]

        unet_lora_state_dict = convert_all_state_dict_to_peft(unet_lora_state_dict)
        set_peft_model_state_dict(unet, unet_lora_state_dict)

    lora_layers = list(filter(lambda p: p.requires_grad, unet.parameters()))

    optimizer = torch.optim.AdamW(
        lora_layers,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    def tokenize_captions(captions):
        inputs = tokenizer(
            captions, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return inputs.input_ids

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    if args.model_type == 'res152':
        scale_size = 224
        unet_in_transform = transforms.Resize(352)
        unet_out_transform = transforms.Resize(224)
    elif args.model_type == 'incv3':
        scale_size = 299
        unet_in_transform = transforms.Resize(352)
        unet_out_transform = transforms.Resize(299)
    else:
        raise NotImplementedError

    train_transforms = transforms.Compose(
        [
            transforms.Resize(scale_size),
            transforms.CenterCrop(scale_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    
    train_dataset = torchvision.datasets.ImageFolder(args.dataset_dir, train_transforms)

    with open(args.label_to_caption_path, 'r') as f:
        label_to_caption = json.load(f)

    def get_label_and_caption(attack_mode):
        if attack_mode == "multi_targeted":
            label = random.choice(label_set)
            label = int(label.item())
        elif attack_mode == "single_targeted":
            label = args.target_class
        else:
            raise NotImplementedError
        caption = f"a photo of {label_to_caption[str(label)][1]}"
        return label, caption
        

    def collate_fn(examples):
        pixel_values = torch.stack([example[0] for example in examples])
        pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
        labels = []
        captions = []
        for i in range(len(examples)):
            label, caption = get_label_and_caption(args.attack_mode)
            labels.append(label)
            captions.append(caption)
        labels = torch.IntTensor(labels)
        captions = tokenize_captions(captions)
        return {"imgs": pixel_values, "captions": captions, "labels": labels}

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )

    num_training_steps_for_scheduler = args.max_train_steps * accelerator.num_processes

    lr_scheduler = get_scheduler(
        "cosine",
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=num_training_steps_for_scheduler,
    )

    unet, unet_origin, text_encoder, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, unet_origin, text_encoder, optimizer, train_dataloader, lr_scheduler
    )

    num_update_steps_per_epoch = len(train_dataloader)
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)


    global_step = 0
    first_epoch = 0

    initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )
    ema_ddpm_loss = 0.2
    ema_adv_loss = 15.0
    alpha = 0.9999
    for epoch in range(first_epoch, args.num_train_epochs):
        unet.train()
        train_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(unet):
                with torch.no_grad():
                    imgs = batch["imgs"].to(dtype=weight_dtype)
                    latents = vae.encode(unet_in_transform(imgs)).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                    original_latents = latents.clone().detach()

                    encoder_hidden_states = text_encoder(batch["captions"], return_dict=False)[0]
                    encoder_hidden_states_empty = text_encoder(tokenize_captions(["" for i in range(imgs.size(0))]).to(accelerator.device), return_dict=False)[0]

                    for i, t in enumerate(timesteps_inverse):
                        model_pred = unet_origin(
                            latents,
                            t,
                            encoder_hidden_states=encoder_hidden_states_empty,
                            return_dict=False,
                        )[0]

                        latents = ddim_inv_scheduler.step(model_pred, t, latents, return_dict=False)[0]

                avg_adv_loss = 0.0
                avg_ddpm_loss = 0.0
                for i, t in enumerate(timesteps):
                
                    model_pred = unet(
                        latents,
                        t,
                        encoder_hidden_states=encoder_hidden_states.detach(),
                        return_dict=False,
                    )[0]

                    latents, pred_original_sample = ddim_scheduler.step(model_pred, t, latents, return_dict=False)
                    latents = latents.detach()
                    
                    ddpm_loss = F.mse_loss(pred_original_sample, original_latents, reduction="mean")

                    adv_imgs = vae.decode(pred_original_sample / vae.config.scaling_factor, return_dict=False)[0]
                    adv_imgs = budget(unet_out_transform(unnormalize_ddpm(adv_imgs)), unnormalize_ddpm(imgs), eps, args.attack_mode)
                    adv_out = classifier(normalize(adv_imgs))

                    label = batch["labels"].long()
                    adv_loss = criterion(adv_out, label)

                    avg_loss = accelerator.gather(adv_loss.repeat(args.train_batch_size)).mean()
                    train_loss += avg_loss.item()

                    accelerator.backward(adv_loss)
                    if accelerator.sync_gradients:
                        params_to_clip = lora_layers
                        accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
                    avg_adv_loss += adv_loss.detach() / len(timesteps)
                    avg_ddpm_loss += ddpm_loss.detach() / len(timesteps)

                adv_loss = avg_adv_loss
                ddpm_loss = avg_ddpm_loss
                                
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                train_loss = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if accelerator.is_main_process:
                        save_path = os.path.join(output_dir, f"checkpoint-{global_step}")
                        unwrapped_unet = unwrap_model(unet)
                        unet_lora_state_dict = convert_state_dict_to_diffusers(
                            get_peft_model_state_dict(unwrapped_unet)
                        )

                        StableDiffusionPipeline.save_lora_weights(
                            save_directory=save_path,
                            unet_lora_layers=unet_lora_state_dict,
                            text_encoder_lora_layers=None,
                            safe_serialization=True,
                        )
            
            ema_ddpm_loss = alpha * ddpm_loss.detach().item() + (1 - alpha) * ema_ddpm_loss
            ema_adv_loss = alpha * adv_loss.detach().item() + (1 - alpha) * ema_adv_loss
            
            logs = {"ddpm_loss": ddpm_loss.detach().item(), "adv_loss": adv_loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}

            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unet = unet.to(torch.float32)
        text_encoder = text_encoder.to(torch.float32)

        unwrapped_unet = unwrap_model(unet)

        unet_lora_state_dict = convert_state_dict_to_diffusers(
            get_peft_model_state_dict(unwrapped_unet)
        )

        StableDiffusionPipeline.save_lora_weights(
            save_directory=output_dir,
            unet_lora_layers=unet_lora_state_dict,
            text_encoder_lora_layers=None,
            safe_serialization=True,
        )

    accelerator.end_training()

if __name__ == "__main__":
    main()
