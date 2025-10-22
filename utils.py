import math
import torch
import torchvision
import pandas as pd
import os
import numpy as np
import torchvision.transforms as transforms

import timm
from torch.utils import model_zoo


def load_robust_model(model_name):
    if model_name in ['res50_sin', 'res50_sin_in', 'res50_sin_fine_in']:
        model_urls = {
                'res50_sin': 'https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/6f41d2e86fc60566f78de64ecff35cc61eb6436f/resnet50_train_60_epochs-c8e5653e.pth.tar',
                'res50_sin_in': 'https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/60b770e128fffcbd8562a3ab3546c1a735432d03/resnet50_train_45_epochs_combined_IN_SF-2a0d100e.pth.tar',
                'res50_sin_fine_in': 'https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/60b770e128fffcbd8562a3ab3546c1a735432d03/resnet50_finetune_60_epochs_lr_decay_after_30_start_resnet50_train_45_epochs_combined_IN_SF-ca06340c.pth.tar',
        }
        model_t = torchvision.models.resnet50(pretrained=False)
        model_t = torch.nn.DataParallel(model_t).cuda()
        checkpoint = model_zoo.load_url(model_urls[model_name])
        model_t.load_state_dict(checkpoint["state_dict"])
    elif model_name == 'res50_augmix':
        model_t = torchvision.models.resnet50(pretrained=False)
        model_t = torch.nn.DataParallel(model_t).cuda() # To use res50_augmix, see https://github.com/google-research/augmix to download the weights
        state_dict = torch.load("replace_weight_path_here", weights_only=False)["state_dict"]
        model_t.load_state_dict(state_dict)
    elif model_name == 'adv_incv3':
        model_t = timm.create_model('adv_inception_v3', pretrained=True)
    elif model_name == 'ens_inc_res_v2':
        model_t = timm.create_model('ens_adv_inception_resnet_v2', pretrained=True)
    return model_t


# Load ImageNet model to evaluate
def load_model(model_name):
    # Load Targeted Model
    if model_name == 'dense201':
        model_t = torchvision.models.densenet201(pretrained=True)
    elif model_name == 'vgg19':
        model_t = torchvision.models.vgg19(pretrained=True)
    elif model_name == 'vgg16':
        model_t = torchvision.models.vgg16(pretrained=True)
    elif model_name == 'googlenet':
        model_t = torchvision.models.googlenet(pretrained=True)
    elif model_name == 'incv3':
        model_t = torchvision.models.inception_v3(pretrained=True)
    elif model_name == 'res152':
        model_t = torchvision.models.resnet152(pretrained=True)
    elif model_name == 'dense121':
        model_t = torchvision.models.densenet121(pretrained=True)
    elif model_name == "incv4":
        model_t = timm.create_model('inception_v4', pretrained=True)
    elif model_name == "inc_res_v2":
        model_t = timm.create_model('inception_resnet_v2', pretrained=True)
    elif model_name == "vit_b":
        model_t = timm.create_model('vit_base_patch16_224.orig_in21k_ft_in1k', pretrained=True)
    elif model_name == "cait_s":
        model_t = timm.create_model('cait_s24_224.fb_dist_in1k', pretrained=True)
    elif model_name == "visformer_s":
        model_t = timm.create_model('visformer_small', pretrained=True)
    elif model_name == "deit_b":
        model_t = timm.create_model('deit_base_distilled_patch16_224.fb_in1k', pretrained=True)
    elif model_name == "levit_256":
        model_t = timm.create_model('levit_256', pretrained=True)
    elif model_name == "tnt_s":
        model_t = timm.create_model('tnt_s_legacy_patch16_224', pretrained=True)
    elif model_name in ['res50_augmix', 'res50_sin', 'res50_sin_in', 'res50_sin_fine_in', 'adv_incv3', 'ens_inc_res_v2']:
        model_t = load_robust_model(model_name)
    else:
        raise ValueError
    return model_t

def fix_labels(args, test_set):
    val_dict = {}
    with open("val.txt") as file:
        for line in file:
            (key, val) = line.split(',')
            val_dict[key.split('.')[0]] = int(val.strip())

    new_data_samples = []
    for i, j in enumerate(test_set.samples):
        org_label = val_dict[test_set.samples[i][0].split('/')[-1].split('.')[0]]
        new_data_samples.append((test_set.samples[i][0], org_label))

    test_set.samples = new_data_samples
    return test_set


# This will fix labels for NIPS ImageNet
def fix_labels_nips(args, test_set, pytorch=False, target_flag=False):
    '''
    :param pytorch: pytorch models have 1000 labels as compared to tensorflow models with 1001 labels
    '''

    filenames = [i.split('/')[-1] for i, j in test_set.samples]
    # Load provided files and get image labels and names
    image_classes = pd.read_csv(os.path.join(args.data_dir, "images.csv"))
    image_metadata = pd.DataFrame({"ImageId": [f[:-4] for f in filenames]}).merge(image_classes, on="ImageId")
    true_classes = image_metadata["TrueLabel"].tolist()
    target_classes = image_metadata["TargetClass"].tolist()
    val_dict = {}
    for f, i in zip(filenames, range(len(filenames))):
        val_dict[f] = [true_classes[i], target_classes[i]]
    
    new_data_samples = []
    for i, j in enumerate(test_set.samples):
        if target_flag:
            org_label = val_dict[test_set.samples[i][0].split('/')[-1]][1]
        else:
            org_label = val_dict[test_set.samples[i][0].split('/')[-1]][0]
        if pytorch:
            new_data_samples.append((test_set.samples[i][0], org_label-1))
        else:
            new_data_samples.append((test_set.samples[i][0], org_label))

    test_set.samples = new_data_samples
    return test_set


def get_classes(label_flag):
    if label_flag == 'N8':
        label_set = np.array([150, 426, 843, 715, 952, 507, 590, 62])
    else:
        raise ValueError
    return label_set

def unnormalize_ddpm(x):
    return (x * 0.5 + 0.5).clamp(0, 1)

def normalize_ddpm(x):
    return 2.0 * x - 1

def normalize(x):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    t = torch.zeros_like(x)
    t[:, 0, :, :] = (x[:, 0, :, :] - mean[0])/std[0]
    t[:, 1, :, :] = (x[:, 1, :, :] - mean[1])/std[1]
    t[:, 2, :, :] = (x[:, 2, :, :] - mean[2])/std[2]
    return t

def save_img(tensor, dir, name):
    
    g_img = transforms.ToPILImage('RGB')(tensor)
    if not os.path.exists(dir):
        os.makedirs(dir)
    g_img.save(os.path.join(dir, name))

def get_mask(batch_perturb, mask_ratio, device, patch_size=32):
    N, C, H, W = batch_perturb.shape
    assert patch_size <= H and patch_size <= W
    num_patch_h = H // patch_size
    num_path_w = W // patch_size
    mask = torch.zeros(patch_size, patch_size).unsqueeze(0).repeat(C, 1, 1).to(device)  # 3 channel noise
    mask_patch_num = int(num_patch_h * num_path_w * mask_ratio)

    if mask_patch_num <= 0:
        return batch_perturb

    noise = torch.rand(N, num_patch_h * num_path_w).to(device)
    mask_path = torch.argsort(noise, dim=1)[:, :mask_patch_num]  # mask the first several patches in ascending order
    for i in range(len(batch_perturb)):
        for patch_idx in mask_path[i]:
            row = patch_idx // num_path_w
            col = patch_idx - row * num_path_w
            batch_perturb[i, :, row * patch_size: (row + 1) * patch_size,
            col * patch_size: (col + 1) * patch_size] *= mask

    return batch_perturb

 
def get_gaussian_kernel(kernel_size=3, pad=2, sigma=1, channels=3):
    x_coord = torch.arange(kernel_size)
    x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
    y_grid = x_grid.t()
    xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()

    mean = (kernel_size - 1) / 2.
    variance = sigma ** 2.
    gaussian_kernel = (1. / (2. * math.pi * variance)) * \
                      torch.exp(
                          -torch.sum((xy_grid - mean) ** 2., dim=-1) / \
                          (2 * variance)
                      )
    gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)
    gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
    gaussian_kernel = gaussian_kernel.repeat(channels, 1, 1, 1)

    gaussian_filter = torch.nn.Conv2d(in_channels=channels, out_channels=channels,
                                      kernel_size=kernel_size, groups=channels, padding=kernel_size - pad, bias=False)

    gaussian_filter.weight.data = gaussian_kernel
    gaussian_filter.weight.requires_grad = False

    return gaussian_filter

alf_layer = get_gaussian_kernel(kernel_size=3, pad=2, sigma=1)

def clp(x):
    """Limit value between 0 and 1"""
    return torch.clamp(x, 0, 1)

def budget(x, origin_img, eps, attack_mode="multi_targeted"):
    x = clp(x)
    if attack_mode == "single_targeted":
        x = get_mask(x - origin_img, 0.2, x.device, 32) + origin_img
    x = crop(x, origin_img, eps)
    return x
    
def crop(x, origin_img, eps):
    return origin_img + torch.clamp(x - origin_img, min=-1*eps, max=eps)
