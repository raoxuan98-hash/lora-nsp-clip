import logging
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, _LRScheduler
from torch.utils.data import DataLoader
from models.clip import get_clip_model
from models.utils import feature_distillation_loss, EMASmooth
from tqdm import tqdm

class Trainer:
    """Manages training loop and reference data for SubspaceLoRA CLIP."""
    def __init__(self, args):
        self.args = args
        self.device = args.device
        self.templates = {
            lambda x: f"a photo of a {x}."
        }

        self.model, self.processor = get_clip_model(args, train_mode='lora')
        self.model.to(self.device)
        self.model_pretrain, _ = get_clip_model(args, train_mode="frozen")
        self.model_pretrain.to(self.device)

    def get_optimizer(self, params, args):
        optimizer = optim.AdamW(params, args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.iterations, eta_min=args.lr/3)
        return optimizer, scheduler
    
    def encode_text(self, model, text):
        text_inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True)
        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
        text_features = model.get_text_features(**text_inputs)
        return text_features
    
    def encode_image(self, model, img):
        return model.get_image_features(img)
    
    @torch.no_grad()
    def zeroshot_classifier(self, model, classnames: Iterable[str], templates: Iterable[Any],
    ) -> torch.Tensor:
        """Build a zeroshot classifier from CLIP text embedddings."""
        zeroshot_weights = []
        for classname in classnames:
            classname = classname.replace('_', ' ')
            texts = [template(classname) for template in templates]
            class_embeddings = self.encode_text(model, texts)
            class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(self.device)
        return zeroshot_weights
    
    @torch.no_grad()
    def evaluate(self, test_loader, class_names):
        zeroshot_weights = self.zeroshot_classifier(model=self.model, classnames=class_names, templates=self.templates)
        logit_scale = self.model.logit_scale.detach()

        total_samples = 0
        correct_predictions = 0

        for images, labels in tqdm(test_loader, desc="Evaluating..."):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            img_feats = self.encode_image(self.model, images)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            logits_per_image = logit_scale.exp() * (img_feats @ zeroshot_weights)
            predictions = logits_per_image.argmax(dim=-1)

            total_samples += labels.size(0)
            correct_predictions += (predictions == labels).sum().item()

        accuracy = correct_predictions / total_samples
        return accuracy
    
    def train(self, train_loader, class_names):
        zeroshot_weights = self.zeroshot_classifier(model=self.model, classnames=class_names, templates=self.templates)
        optimizer, scheduler = self.get_optimizer(params=self.model.vision_model.get_params(), args=self.args)
        logit_scale = self.model.logit_scale.detach()

        ema_acc = EMASmooth(alpha=0.95)
        ema_loss = EMASmooth(alpha=0.95)

        current_iteration = 0
        while current_iteration < self.args.iterations:
            for images, labels in train_loader:
                images = images.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                img_feats = self.encode_image(self.model, images)
                img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
                logits_per_image = logit_scale.exp() * (img_feats @ zeroshot_weights)
                loss = F.cross_entropy(logits_per_image, labels, label_smoothing=0.1)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                current_iteration += 1

                ema_loss.update(loss.item())
                ema_acc.update((logits_per_image.argmax(dim=-1) == labels).float().mean().item())

                if current_iteration % 50 == 0:
                    logging.info(f"Iteration {current_iteration}, Train_loss: {ema_loss.get():.4f}, Train_acc: {ema_acc.get():.4f}")
                if current_iteration >= self.args.iterations:
                    break
                scheduler.step()
