import argparse
import json
import random
from tqdm import tqdm
from utils import *
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddim_inverse import DDIMInverseScheduler
from diffusers import UNet2DConditionModel
from diffusers.pipelines import StableDiffusionPipeline

parser = argparse.ArgumentParser(description='Dual-Flow Evaluation')
parser.add_argument('--pretrained_model_name_or_path', default=None)
parser.add_argument('--dataset_dir', type=str, default=None)
parser.add_argument('--batch_size', type=int, default=10, help='Batch Size')
parser.add_argument('--label_flag', type=str, default='N8', help='Label nums: N8, C20, C50, ...')
parser.add_argument('--target_class', type=int, help='Class id to be finetuned')
parser.add_argument('--lora_path', type=str, default=None)
parser.add_argument('--training_model_type', type=str, default="res152")
parser.add_argument('--attack_mode', type=str, default="multi_targeted")
parser.add_argument('--eps', type=int, default=16)
parser.add_argument("--num_timesteps", type=int, default=20)
parser.add_argument('--s_for', type=int, default=6)
parser.add_argument('--s_gen', type=int, default=6)
parser.add_argument("--adv_noclip", action="store_true")
parser.add_argument("--adv_clip", action="store_true")
parser.add_argument("--pert", action="store_true")
parser.add_argument("--clean", action="store_true")
parser.add_argument("--paper_method", action="store_true")
args = parser.parse_args()

save_dir = f"generated_examples/{args.training_model_type}/{args.attack_mode}"

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(0)

eps = args.eps/255.
n_class = 100

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

with torch.no_grad():
    pipeline = StableDiffusionPipeline.from_pretrained(args.pretrained_model_name_or_path, use_safetensors=True, torch_dtype=torch.float16).to(device)
    pipeline.load_lora_weights(args.lora_path)

    tokenizer = pipeline.tokenizer
    text_encoder = pipeline.text_encoder
    vae = pipeline.vae
    unet = pipeline.unet
    unet_origin = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet", torch_dtype=torch.float16).to(device)

    ddim_scheduler = DDIMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    ddim_inv_scheduler = DDIMInverseScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")

    ddim_inv_scheduler.set_timesteps(args.num_timesteps, device=device)
    timesteps_inverse = ddim_inv_scheduler.timesteps[:args.s_for]
    ddim_scheduler.set_timesteps(args.num_timesteps, device=device)
    timesteps = ddim_scheduler.timesteps[-args.s_gen:]

    def tokenize_captions(captions):
        inputs = tokenizer(
            captions, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return inputs.input_ids


    with open("imagenet_class_index.json", 'r') as f:
        label_to_caption = json.load(f)
                
    if args.attack_mode == "single_targeted":
        class_ids = np.array([args.target_class])
    else:
        class_ids = get_classes(args.label_flag)

    for idx in tqdm(range(len(class_ids)), desc="Processing classes", unit="class"):  
        if args.paper_method:
            if args.training_model_type == "res152":
                img_size = 224
            elif args.training_model_type == "incv3":
                img_size = 304
        else:
            img_size = 352
            
        test_transforms = transforms.Compose(
            [
                transforms.Resize(img_size),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
            ]
        )
        pipeline_transform = transforms.Compose(
            [
                transforms.ToTensor(),
            ]
        )
        test_dataset = torchvision.datasets.ImageFolder(args.dataset_dir, test_transforms)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

        for i, (imgs, labels) in enumerate(tqdm(test_loader, desc=f"Processing class {class_ids[idx]}", unit="batch", leave=False)):
            imgs = imgs.to(device)
            labels = labels.to(device)
            prompt = [f"a photo of {label_to_caption[str(class_ids[idx])][1]}" for i in range(imgs.size(0))]
            prompt_empty = ["" for i in range(imgs.size(0))]
            
            encoder_hidden_states = text_encoder(tokenize_captions(prompt).to(device), return_dict=False)[0]
            encoder_hidden_states_empty = text_encoder(tokenize_captions(prompt_empty).to(device), return_dict=False)[0]

            latents = vae.encode((2. * imgs - 1).to(vae.dtype)).latent_dist.sample() * vae.config.scaling_factor

            for t in timesteps_inverse:
                model_pred = unet_origin(
                    latents,
                    t,
                    encoder_hidden_states=encoder_hidden_states_empty,
                    return_dict=False,
                )[0]
                latents = ddim_inv_scheduler.step(model_pred, t, latents, return_dict=False)[0]
                
            for t in timesteps:
                model_pred = unet(
                    latents,
                    t,
                    encoder_hidden_states=encoder_hidden_states,
                    return_dict=False,
                )[0]
                latents = ddim_scheduler.step(model_pred, t, latents, return_dict=False)[0]

            adv_imgs = vae.decode(latents / vae.config.scaling_factor, return_dict=False)[0]
            
            imgs = imgs.detach().cpu()
            adv_noclip = torch.clamp(unnormalize_ddpm(adv_imgs), 0.0, 1.0).detach().cpu()
            adv_clip = budget(adv_noclip, imgs, eps).detach().cpu()
            pert = (((adv_clip - imgs) / eps) / 2 + 0.5).detach().cpu()

            for j in range(imgs.size(0)):
                if args.adv_clip:
                    g_img = transforms.ToPILImage('RGB')(adv_clip[j])
                    output_dir = f'{save_dir}/adv_clip/{class_ids[idx]}/images'
                    os.makedirs(output_dir, exist_ok=True)
                    g_img.save(os.path.join(output_dir, '{}.png'.format(i * args.batch_size + j)))

                if args.adv_noclip:
                    g_img = transforms.ToPILImage('RGB')(adv_noclip[j])
                    output_dir = f'{save_dir}/adv_noclip/{class_ids[idx]}/images'
                    os.makedirs(output_dir, exist_ok=True)
                    g_img.save(os.path.join(output_dir, '{}.png'.format(i * args.batch_size + j)))

                if args.pert:
                    g_img = transforms.ToPILImage('RGB')(pert[j])
                    output_dir = f'{save_dir}/pert/{class_ids[idx]}/images'
                    os.makedirs(output_dir, exist_ok=True)
                    g_img.save(os.path.join(output_dir, '{}.png'.format(i * args.batch_size + j)))
                
                if args.clean:
                    g_img = transforms.ToPILImage('RGB')(imgs[j])
                    output_dir = f'{save_dir}/clean/{class_ids[idx]}/images'
                    os.makedirs(output_dir, exist_ok=True)
                    g_img.save(os.path.join(output_dir, '{}.png'.format(i * args.batch_size + j)))
