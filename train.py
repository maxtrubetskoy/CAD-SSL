import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import yaml
import argparse
import os
from tqdm import tqdm

from jepa_model import IJEPAModel
from jepa_utils import EMA, PatchMasking, DataCollator

def main(args):
    # --- 1. Load Configuration ---
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # --- 2. Setup Device, Model, and Optimizer ---
    device_str = config['training']['device']
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA specified but not available. Falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # Instantiate the custom I-JEPA model
    model = IJEPAModel(
        backbone_config=config['model']['backbone'],
        predictor_config=config['model']['predictor']
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        betas=(config['training']['beta1'], config['training']['beta2']),
        weight_decay=config['training']['weight_decay']
    )

    target_encoder_ema = EMA(model.target_encoder, config['training']['ema_decay'])
    loss_fn = nn.MSELoss()

    # --- 3. Setup Dataset and DataLoader ---
    transform = transforms.Compose([
        transforms.Resize((config['data']['img_size'], config['data']['img_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = ImageFolder(root=args.data_path, transform=transform)

    patch_masking = PatchMasking(
        patch_size=config['data']['patch_size'],
        img_size=config['data']['img_size'],
        context_scale_range=config['data']['masking']['context_scale_range'],
        target_scale_range=config['data']['masking']['target_scale_range'],
        target_aspect_ratio_range=config['data']['masking']['target_aspect_ratio_range'],
        num_targets=config['data']['masking']['num_targets']
    )

    collator = DataCollator(patch_masking)

    dataloader = DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        collate_fn=collator,
        num_workers=2, # Reduced for more general compatibility
        pin_memory=True
    )

    # --- 4. Training Loop ---
    print("Starting I-JEPA training with custom ViT...")
    step = 0
    for epoch in range(config['training']['epochs']):
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{config['training']['epochs']}"):
            if step >= config['training']['max_steps']:
                print(f"Reached max steps ({config['training']['max_steps']}). Stopping training.")
                break

            # Since the number of patches varies per image, we process one image at a time.
            # This is less efficient but simpler than complex padding and attention masking.
            total_loss = 0
            optimizer.zero_grad()

            images = batch['images'].to(device)
            context_indices_list = batch['context_indices']
            target_indices_list = batch['target_indices']

            for i in range(len(images)):
                image = images[i].unsqueeze(0)
                context_indices = context_indices_list[i].unsqueeze(0).to(device)
                target_indices = target_indices_list[i].unsqueeze(0).to(device)

                predicted_features, target_features = model(image, context_indices, target_indices)

                loss = loss_fn(predicted_features, target_features)
                total_loss += loss.item()

                # Scale loss for accumulation
                loss = loss / len(images)
                loss.backward()

            optimizer.step()

            target_encoder_ema.update(model.context_encoder)
            target_encoder_ema.apply_shadow()

            if step % config['training']['print_interval'] == 0:
                print(f"Step {step}, Loss: {loss.item():.4f}")

            step += 1

        if step >= config['training']['max_steps']:
            break

    print("Training finished.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="I-JEPA Training Script with Custom ViT")
    parser.add_argument('--data_path', type=str, required=True, help="Path to the directory containing image data.")
    parser.add_argument('--config', type=str, default='config.yaml', help="Path to the configuration file.")

    args = parser.parse_args()

    if not os.path.isdir(args.data_path):
        print(f"Error: Data path '{args.data_path}' not found.")
        exit(1)

    main(args)
