import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau


class ModelTrainer:
    """
    Unified trainer for all segmentation models
    """

    def __init__(self, model, train_loader, val_loader=None,
                 mode='standard', loss_fn=None,
                 optimizer_type='adam', learning_rate=1e-3,
                 weight_decay=1e-5, device='cuda',
                 adversarial_lambda=0.1, lambda_schedule='linear'):
        self.model = model.to(device)
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.mode = mode
        self.lambda_schedule = lambda_schedule

        # Initialize loss function
        if loss_fn is None:
            if mode == 'adversarial':
                self.criterion = AdversarialSegmentationLoss()
            else:
                self.criterion = DiceBCELoss()
        else:
            self.criterion = loss_fn

        # Initialize optimizer
        self.optimizer = self._get_optimizer(optimizer_type, learning_rate, weight_decay)

        # Initialize scheduler
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min',
                                          factor=0.5, patience=5)

        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_dice_scores = []
        self.val_dice_scores = []
        self.train_pop_accuracies = []
        self.val_pop_accuracies = []

        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_epoch = 0

        # Custom tracking for WaveletAdversarialUNet
        self.best_val_loss_with_pop_constraint = float('inf')
        self.best_epoch_with_pop_constraint = 0

        # Get population mapping from train_loader if available
        if hasattr(train_loader.dataset, 'population_mapping'):
            self.population_mapping = train_loader.dataset.population_mapping
        else:
            self.population_mapping = None

        # Adversarial training parameters
        self.adversarial_lambda = adversarial_lambda

        print(f"Trainer initialized:")
        print(f" Model: {model.__class__.__name__}")
        print(f"  Mode: {mode}")
        print(f"  Loss: {self.criterion.__class__.__name__}")
        print(f"  Optimizer: {optimizer_type}")
        print(f"  Device: {device}")
        if mode == 'adversarial':
            print(f"  Adversarial lambda: {adversarial_lambda}")
            print(f"  Lambda schedule: {lambda_schedule}")

    def _get_optimizer(self, optimizer_type, lr, weight_decay):
        """Select and initialize optimizer"""
        if optimizer_type == 'adam':
            return Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'adamw':
            return AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_type == 'sgd':
            return SGD(self.model.parameters(), lr=lr, momentum=0.9,
                      weight_decay=weight_decay, nesterov=True)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")

    def _get_adversarial_lambda(self, epoch, num_epochs):
        if self.lambda_schedule == 'constant':
            return self.adversarial_lambda

        progress = epoch / max(num_epochs, 1)

        if self.lambda_schedule == 'linear':
            # FIXED: Don't start from 0, start from 10% of target
            min_lambda = self.adversarial_lambda * 0.1
            return min_lambda + (self.adversarial_lambda - min_lambda) * progress
        elif self.lambda_schedule == 'warmup':
            # Warmup schedule: gentle start, then constant
            if progress < 0.2:  # First 20% of training
                return self.adversarial_lambda * (progress / 0.2)
            else:
                return self.adversarial_lambda
        elif self.lambda_schedule == 'exp':
            import numpy as np
            return self.adversarial_lambda * (2.0 / (1.0 + np.exp(-15 * progress)) - 1.0)
        elif self.lambda_schedule == 'step':
            # FIXED: Don't use 0.0, use small value
            if progress < 0.3:
                return self.adversarial_lambda * 0.2
            elif progress < 0.6:
                return self.adversarial_lambda * 0.5
            else:
                return self.adversarial_lambda
        else:
            return self.adversarial_lambda

    def _compute_dice_score(self, pred, target, threshold=0.5):
        """Compute Dice score for a batch"""
        pred = torch.sigmoid(pred)
        pred = (pred > threshold).float()

        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()

        if union == 0:
            return 1.0 if target.sum() == 0 else 0.0

        dice = (2. * intersection) / union
        return dice.item()

    def _compute_metrics(self, data_loader):
        self.model.eval()
        dice_scores = []
        correct_preds = 0
        total_samples = 0

        with torch.no_grad():
            for images, masks, population_labels, radiomics in data_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                population_labels = population_labels.to(self.device)
                radiomics = radiomics.to(self.device)

                # Forward pass
                return_pop_pred = (self.mode == 'adversarial')
                outputs = self.model(images, radiomics=radiomics, return_population_pred=return_pop_pred)

                seg_pred = outputs['segmentation']

                # Compute dice for each sample in batch
                for i in range(seg_pred.shape[0]):
                    dice = self._compute_dice_score(seg_pred[i:i+1], masks[i:i+1])
                    dice_scores.append(dice)

                # Compute population accuracy if in adversarial mode
                if self.mode == 'adversarial' and outputs['population_logits'] is not None:
                    pop_pred = outputs['population_logits'].argmax(dim=1)
                    correct_preds += (pop_pred == population_labels).sum().item()
                    total_samples += population_labels.size(0)

        avg_dice = sum(dice_scores) / len(dice_scores) if dice_scores else 0.0
        pop_accuracy = correct_preds / total_samples if total_samples > 0 else None

        return avg_dice, pop_accuracy

    def train_epoch(self, epoch=0, num_epochs=1, verbose_adversarial=False):
        """Train for one epoch"""
        self.model.train()
        epoch_loss = 0.0

        # Update adversarial lambda if in adversarial mode
        if self.mode == 'adversarial' and hasattr(self.model, 'set_adversarial_lambda'):
            current_lambda = self._get_adversarial_lambda(epoch, num_epochs)
            self.model.set_adversarial_lambda(current_lambda)
            if verbose_adversarial and epoch % 5 == 0:
                print(f"  [Epoch {epoch+1}] Adversarial lambda set to: {current_lambda:.4f}")

        for batch_idx, (images, masks, population_labels, radiomics) in enumerate(self.train_loader):
            images = images.to(self.device)
            masks = masks.to(self.device)
            population_labels = population_labels.to(self.device)
            radiomics = radiomics.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()

            # Call model with appropriate parameters
            if self.mode == 'adversarial':
                outputs = self.model(images, radiomics=radiomics, return_population_pred=True)
            else:
                outputs = self.model(images, radiomics=radiomics, return_population_pred=False)

            # Calculate loss
            if self.mode == 'adversarial':
                losses = self.criterion(
                    outputs['segmentation'], masks,
                    outputs['population_logits'], population_labels
                )
                loss = losses['total']
            else:
                loss = self.criterion(outputs['segmentation'], masks)

            # Backward pass
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(self.train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss

    def validate_epoch(self):
        """Validate for one epoch"""
        if self.val_loader is None:
            return None

        self.model.eval()
        epoch_loss = 0.0

        with torch.no_grad():
            for images, masks, population_labels, radiomics in self.val_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                population_labels = population_labels.to(self.device)
                radiomics = radiomics.to(self.device)

                # Forward pass
                if self.mode == 'adversarial':
                    outputs = self.model(images, radiomics=radiomics, return_population_pred=True)
                else:
                    outputs = self.model(images, radiomics=radiomics, return_population_pred=False)

                # Calculate loss
                if self.mode == 'adversarial':
                    losses = self.criterion(
                        outputs['segmentation'], masks,
                        outputs['population_logits'], population_labels
                    )
                    loss = losses['total']
                else:
                    loss = self.criterion(outputs['segmentation'], masks)

                epoch_loss += loss.item()

        avg_loss = epoch_loss / len(self.val_loader)
        self.val_losses.append(avg_loss)
        return avg_loss

    def train(self, num_epochs, verbose=True, save_best_path=None):

        for epoch in range(num_epochs):
            train_loss = self.train_epoch(epoch, num_epochs)
            val_loss = self.validate_epoch()

            # Compute metrics (dice and population accuracy)
            train_dice, train_pop_acc = self._compute_metrics(self.train_loader)
            self.train_dice_scores.append(train_dice)
            if train_pop_acc is not None:
                self.train_pop_accuracies.append(train_pop_acc)

            val_dice = None
            val_pop_acc = None
            if self.val_loader is not None:
                val_dice, val_pop_acc = self._compute_metrics(self.val_loader)
                self.val_dice_scores.append(val_dice)
                if val_pop_acc is not None:
                    self.val_pop_accuracies.append(val_pop_acc)

            # Update scheduler
            if val_loss is not None:
                self.scheduler.step(val_loss)

                # Save best model based on validation loss
                if save_best_path is not None and val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_epoch = epoch + 1
                    self.save_checkpoint(save_best_path)
                    if verbose:
                        if val_pop_acc is not None:
                            print(f" New best model saved! Val Loss: {val_loss:.4f}, Pop Acc: {val_pop_acc:.4f}")
                        else:
                            print(f" New best model saved! Val Loss: {val_loss:.4f}")

            if verbose:
                # Build progress string
                progress_str = f"Epoch [{epoch+1}/{num_epochs}]"
                progress_str += f" - Train Loss: {train_loss:.4f}, Dice: {train_dice:.4f}"

                if train_pop_acc is not None:
                    progress_str += f", Pop Acc: {train_pop_acc:.4f}"

                if val_loss is not None:
                    progress_str += f" | Val Loss: {val_loss:.4f}, Dice: {val_dice:.4f}"
                    if val_pop_acc is not None:
                        progress_str += f", Pop Acc: {val_pop_acc:.4f}"

                        # Add warning if population accuracy is trending wrong direction
                        if self.mode == 'adversarial' and val_pop_acc is not None:
                            if len(self.val_pop_accuracies) > 3:
                                recent_trend = self.val_pop_accuracies[-1] - self.val_pop_accuracies[-4]
                                if recent_trend > 0.05:  # Increasing by more than 5%
                                    progress_str += " ⚠️ [Pop Acc increasing - check adversarial params]"

                print(progress_str)

        if verbose:
            print("Training completed!")
            if save_best_path is not None and self.val_loader is not None:
                print(f"Best model at epoch {self.best_epoch} with Val Loss: {self.best_val_loss:.4f}")

    def save_checkpoint(self, filepath):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_dice_scores': self.train_dice_scores,
            'val_dice_scores': self.val_dice_scores,
            'train_pop_accuracies': self.train_pop_accuracies,
            'val_pop_accuracies': self.val_pop_accuracies,
            'mode': self.mode
        }
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.train_dice_scores = checkpoint.get('train_dice_scores', [])
        self.val_dice_scores = checkpoint.get('val_dice_scores', [])
        self.train_pop_accuracies = checkpoint.get('train_pop_accuracies', [])
        self.val_pop_accuracies = checkpoint.get('val_pop_accuracies', [])
        print(f"Checkpoint loaded from {filepath}")


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

class DiceLoss(nn.Module):

    def __init__(self, smooth=0.1):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice


class DiceBCELoss(nn.Module):

    def __init__(self, dice_weight=0.6, bce_weight=0.4):
        super(DiceBCELoss, self).__init__()
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, pred, target):
        dice = self.dice_loss(pred, target)
        bce = self.bce_loss(pred, target)
        return self.dice_weight * dice + self.bce_weight * bce


class AdversarialSegmentationLoss(nn.Module):

    def __init__(self, seg_loss_weight=1.0, adv_loss_weight=0.2,
                 dice_weight=0.6, bce_weight=0.4):
        super(AdversarialSegmentationLoss, self).__init__()

        self.seg_loss = DiceBCELoss(dice_weight, bce_weight)
        self.adv_loss = nn.CrossEntropyLoss()

        self.seg_weight = seg_loss_weight
        self.adv_weight = adv_loss_weight

    def forward(self, seg_pred, seg_target, pop_logits, pop_labels):
        seg_loss = self.seg_loss(seg_pred, seg_target)

        if pop_logits is not None and pop_labels is not None:
            adv_loss = self.adv_loss(pop_logits, pop_labels)
            total_loss = self.seg_weight * seg_loss + self.adv_weight * adv_loss
        else:
            adv_loss = torch.tensor(0.0, device=seg_pred.device)
            total_loss = self.seg_weight * seg_loss

        return {
            'total': total_loss,
            'segmentation': seg_loss,
            'adversarial': adv_loss
        }
