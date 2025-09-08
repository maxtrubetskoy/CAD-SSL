import torch
import torch.nn as nn
import math
import numpy as np

class EMA:
    """
    Helper class for updating model weights using an exponential moving average.
    """
    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.shadow = {name: param.clone().detach() for name, param in model.named_parameters()}

    def update(self, new_model):
        with torch.no_grad():
            for name, param in new_model.named_parameters():
                if param.requires_grad:
                    assert name in self.shadow
                    new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                    self.shadow[name] = new_average.clone()

    def apply_shadow(self):
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    assert name in self.shadow
                    param.data = self.shadow[name]


class PatchMasking:
    """
    A class to handle the creation of context and target masks for I-JEPA.
    """
    def __init__(self, patch_size, img_size, context_scale_range, target_scale_range, target_aspect_ratio_range, num_targets):
        self.patch_size = patch_size
        self.img_size = img_size
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.context_scale_range = context_scale_range
        self.target_scale_range = target_scale_range
        self.target_aspect_ratio_range = target_aspect_ratio_range
        self.num_targets = num_targets

    def _sample_block(self, scale_range, aspect_ratio_range):
        """Samples a single block's dimensions and position."""
        rand_scale = np.random.uniform(low=scale_range[0], high=scale_range[1])
        log_aspect_ratio = math.log(aspect_ratio_range[0]), math.log(aspect_ratio_range[1])
        rand_aspect_ratio = math.exp(np.random.uniform(low=log_aspect_ratio[0], high=log_aspect_ratio[1]))

        block_h = int(round(math.sqrt(rand_scale * rand_aspect_ratio) * self.grid_size[0]))
        block_w = int(round(math.sqrt(rand_scale / rand_aspect_ratio) * self.grid_size[1]))

        block_h = max(1, min(block_h, self.grid_size[0]))
        block_w = max(1, min(block_w, self.grid_size[1]))

        top = np.random.randint(0, self.grid_size[0] - block_h + 1)
        left = np.random.randint(0, self.grid_size[1] - block_w + 1)

        return (top, left, block_h, block_w)

    def generate_masks(self):
        """Generates one context mask and a list of target masks."""
        context_block = self._sample_block(self.context_scale_range, (1.0, 1.0))

        target_blocks = []
        for _ in range(self.num_targets):
            block = self._sample_block(self.target_scale_range, self.target_aspect_ratio_range)
            target_blocks.append(block)

        context_mask = torch.zeros(self.grid_size, dtype=torch.bool)
        t, l, h, w = context_block
        context_mask[t:t+h, l:l+w] = True

        target_masks = []
        for t, l, h, w in target_blocks:
            mask = torch.zeros(self.grid_size, dtype=torch.bool)
            mask[t:t+h, l:l+w] = True
            mask[context_mask] = False  # Ensure no overlap
            target_masks.append(mask)

        return context_mask, target_masks


class DataCollator:
    """
    Data collator that applies I-JEPA masking and returns patch indices.
    """
    def __init__(self, patch_masking):
        self.patch_masking = patch_masking

    def __call__(self, batch):
        images, _ = torch.utils.data.default_collate(batch)
        B = len(images)

        collated_batch = {
            'images': images,
            'context_indices': [],
            'target_indices': []
        }

        for _ in range(B):
            context_mask, target_masks = self.patch_masking.generate_masks()

            # Convert boolean masks to patch indices
            context_indices = torch.nonzero(context_mask.flatten(), as_tuple=False).squeeze(-1)

            # Combine all target masks into one and get indices
            combined_target_mask = torch.zeros_like(context_mask)
            for m in target_masks:
                combined_target_mask.logical_or_(m)
            target_indices = torch.nonzero(combined_target_mask.flatten(), as_tuple=False).squeeze(-1)

            collated_batch['context_indices'].append(context_indices)
            collated_batch['target_indices'].append(target_indices)

        # The collator returns lists of tensors, which will be processed one by one in the training loop.
        # This avoids the complexity of padding and attention masks for this implementation.
        return collated_batch
