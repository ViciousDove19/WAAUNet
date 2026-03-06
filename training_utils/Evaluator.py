import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
from scipy.spatial.distance import directed_hausdorff


class ModelEvaluator:
    """
    Unified evaluator for all segmentation models.
    Computes segmentation metrics and optionally population classification metrics.
    """

    def __init__(self, model, test_loader, device='cuda', population_mapping=None):
        """
        Args:
            model: Trained model with unified interface
            test_loader: PyTorch DataLoader for test data
            device: 'cuda' or 'cpu'
            population_mapping: Dictionary mapping source names to integer labels (from dataset)
        """
        self.model = model.to(device)
        self.device = device
        self.test_loader = test_loader
        self.model.eval()

        # Use provided mapping or try to get it from the test_loader's dataset
        if population_mapping is not None:
            self.population_mapping = population_mapping
        elif hasattr(test_loader.dataset, 'population_mapping'):
            self.population_mapping = test_loader.dataset.population_mapping
        else:
            # Fallback to default mapping
            self.population_mapping = {'AIIMS': 0, 'BUSI': 1, 'BREAST': 2}

        # Create reverse mapping (label -> name)
        self.pop_names = {v: k for k, v in self.population_mapping.items()}

    def compute_dice_score(self, pred, target, threshold=0.5):
        """Compute Dice score for a batch"""
        pred = torch.sigmoid(pred)
        pred = (pred > threshold).float()

        intersection = (pred * target).sum()
        union = pred.sum() + target.sum()

        if union == 0:
            return 1.0 if target.sum() == 0 else 0.0

        dice = (2. * intersection) / union
        return dice.item()

    def compute_iou(self, pred, target, threshold=0.5):
        """Compute Intersection over Union (IoU)"""
        pred = torch.sigmoid(pred)
        pred = (pred > threshold).float()

        intersection = (pred * target).sum()
        union = pred.sum() + target.sum() - intersection

        if union == 0:
            return 1.0 if target.sum() == 0 else 0.0

        iou = intersection / union
        return iou.item()

    def compute_pixel_accuracy(self, pred, target, threshold=0.5):
        """Compute pixel-wise accuracy"""
        pred = torch.sigmoid(pred)
        pred = (pred > threshold).float()

        correct = (pred == target).sum()
        total = target.numel()

        return (correct / total).item()

    def compute_jaccard_index(self, pred, target, threshold=0.5):
        """Compute Jaccard index (same as IoU)"""
        return self.compute_iou(pred, target, threshold)

    def compute_precision(self, pred, target, threshold=0.5):
        """Compute precision (positive predictive value)"""
        pred = torch.sigmoid(pred)
        pred = (pred > threshold).float()

        true_positive = (pred * target).sum()
        predicted_positive = pred.sum()

        if predicted_positive == 0:
            return 1.0 if target.sum() == 0 else 0.0

        precision = true_positive / predicted_positive
        return precision.item()

    def compute_recall(self, pred, target, threshold=0.5):
        """Compute recall (sensitivity, true positive rate)"""
        pred = torch.sigmoid(pred)
        pred = (pred > threshold).float()

        true_positive = (pred * target).sum()
        actual_positive = target.sum()

        if actual_positive == 0:
            return 1.0 if pred.sum() == 0 else 0.0

        recall = true_positive / actual_positive
        return recall.item()

    def compute_hausdorff_distance(self, pred, target, threshold=0.5):
        """
        Compute Hausdorff distance between predicted and target masks.
        Returns the maximum of the directed Hausdorff distances in both directions.
        """
        pred = torch.sigmoid(pred)
        pred = (pred > threshold).float()

        # Convert to numpy and get boundary points
        pred_np = pred.cpu().numpy().squeeze()
        target_np = target.cpu().numpy().squeeze()

        # Get coordinates of boundary points
        pred_points = np.argwhere(pred_np > 0)
        target_points = np.argwhere(target_np > 0)

        # Handle edge cases
        if len(pred_points) == 0 and len(target_points) == 0:
            return 0.0
        if len(pred_points) == 0 or len(target_points) == 0:
            # Return maximum possible distance (diagonal of image)
            return np.sqrt(pred_np.shape[0]**2 + pred_np.shape[1]**2)

        # Compute Hausdorff distance
        hausdorff_dist = max(
            directed_hausdorff(pred_points, target_points)[0],
            directed_hausdorff(target_points, pred_points)[0]
        )

        return float(hausdorff_dist)

    def evaluate(self, threshold=0.5, evaluate_population=False):
        """
        Evaluate model on test set.

        Args:
            threshold: Threshold for binary segmentation
            evaluate_population: Whether to evaluate population classification

        Returns:
            Dictionary with evaluation metrics
        """
        dice_scores = []
        iou_scores = []
        pixel_accuracies = []
        jaccard_scores = []
        precision_scores = []
        recall_scores = []
        hausdorff_distances = []
        population_preds = []
        population_labels_list = []

        with torch.no_grad():
            for images, masks, population_labels, radiomics in self.test_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                radiomics = radiomics.to(self.device)

                # Forward pass
                outputs = self.model(images, radiomics=radiomics,
                                   return_population_pred=evaluate_population)

                seg_pred = outputs['segmentation']

                # Compute segmentation metrics for each sample in batch
                for i in range(seg_pred.shape[0]):
                    dice = self.compute_dice_score(seg_pred[i:i+1], masks[i:i+1], threshold)
                    iou = self.compute_iou(seg_pred[i:i+1], masks[i:i+1], threshold)
                    acc = self.compute_pixel_accuracy(seg_pred[i:i+1], masks[i:i+1], threshold)
                    jaccard = self.compute_jaccard_index(seg_pred[i:i+1], masks[i:i+1], threshold)
                    precision = self.compute_precision(seg_pred[i:i+1], masks[i:i+1], threshold)
                    recall = self.compute_recall(seg_pred[i:i+1], masks[i:i+1], threshold)
                    hausdorff = self.compute_hausdorff_distance(seg_pred[i:i+1], masks[i:i+1], threshold)

                    dice_scores.append(dice)
                    iou_scores.append(iou)
                    pixel_accuracies.append(acc)
                    jaccard_scores.append(jaccard)
                    precision_scores.append(precision)
                    recall_scores.append(recall)
                    hausdorff_distances.append(hausdorff)

                # Collect population predictions if requested
                if evaluate_population and outputs['population_logits'] is not None:
                    pop_pred = outputs['population_logits'].argmax(dim=1).cpu().numpy()
                    population_preds.extend(pop_pred)
                    population_labels_list.extend(population_labels.cpu().numpy())

        # Compute aggregate metrics
        results = {
            'dice_mean': np.mean(dice_scores),
            'dice_std': np.std(dice_scores),
            'iou_mean': np.mean(iou_scores),
            'iou_std': np.std(iou_scores),
            'pixel_accuracy_mean': np.mean(pixel_accuracies),
            'pixel_accuracy_std': np.std(pixel_accuracies),
            'jaccard_mean': np.mean(jaccard_scores),
            'jaccard_std': np.std(jaccard_scores),
            'precision_mean': np.mean(precision_scores),
            'precision_std': np.std(precision_scores),
            'recall_mean': np.mean(recall_scores),
            'recall_std': np.std(recall_scores),
            'hausdorff_mean': np.mean(hausdorff_distances),
            'hausdorff_std': np.std(hausdorff_distances),
            'dice_scores': dice_scores,
            'iou_scores': iou_scores,
            'pixel_accuracies': pixel_accuracies,
            'jaccard_scores': jaccard_scores,
            'precision_scores': precision_scores,
            'recall_scores': recall_scores,
            'hausdorff_distances': hausdorff_distances
        }

        # Add population classification metrics if applicable
        if evaluate_population and len(population_preds) > 0:
            population_preds = np.array(population_preds)
            population_labels_list = np.array(population_labels_list)

            # Population classification accuracy
            pop_accuracy = (population_preds == population_labels_list).mean()
            results['population_accuracy'] = pop_accuracy

            # Confusion matrix
            results['population_confusion_matrix'] = confusion_matrix(
                population_labels_list, population_preds
            )

            # Classification report - use actual population names from mapping
            target_names = [self.pop_names[i] for i in sorted(self.pop_names.keys())]
            results['population_classification_report'] = classification_report(
                population_labels_list, population_preds,
                target_names=target_names,
                output_dict=True,
                zero_division=0
            )

        return results

    def print_results(self, results):
        """Print evaluation results in a readable format"""
        print("=" * 60)
        print("SEGMENTATION METRICS")
        print("=" * 60)
        print(f"Dice Score:       {results['dice_mean']:.4f} ± {results['dice_std']:.4f}")
        print(f"IoU Score:        {results['iou_mean']:.4f} ± {results['iou_std']:.4f}")
        print(f"Jaccard Index:    {results['jaccard_mean']:.4f} ± {results['jaccard_std']:.4f}")
        print(f"Precision:        {results['precision_mean']:.4f} ± {results['precision_std']:.4f}")
        print(f"Recall:           {results['recall_mean']:.4f} ± {results['recall_std']:.4f}")
        print(f"Pixel Accuracy:   {results['pixel_accuracy_mean']:.4f} ± {results['pixel_accuracy_std']:.4f}")
        print(f"Hausdorff Dist:   {results['hausdorff_mean']:.4f} ± {results['hausdorff_std']:.4f}")

        if 'population_accuracy' in results:
            print("\n" + "=" * 60)
            print("POPULATION CLASSIFICATION METRICS")
            print("=" * 60)
            print(f"Population Classification Accuracy: {results['population_accuracy']:.4f}")
            print("\nConfusion Matrix:")
            print(results['population_confusion_matrix'])
            print("\nClassification Report:")
            report = results['population_classification_report']
            for pop in sorted(self.population_mapping.keys()):
                if pop in report:
                    print(f"\n{pop}:")
                    print(f"  Precision: {report[pop]['precision']:.4f}")
                    print(f"  Recall:    {report[pop]['recall']:.4f}")
                    print(f"  F1-Score:  {report[pop]['f1-score']:.4f}")

    def visualize_predictions(self, num_samples=4, save_path=None):
        """
        Visualize predictions on random test samples.

        Args:
            num_samples: Number of samples to visualize
            save_path: Path to save the figure (optional)
        """
        sample_count = 0
        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))

        if num_samples == 1:
            axes = axes.reshape(1, -1)

        with torch.no_grad():
            for images, masks, population_labels, radiomics in self.test_loader:
                if sample_count >= num_samples:
                    break

                images = images.to(self.device)
                radiomics = radiomics.to(self.device)

                # Forward pass
                outputs = self.model(images, radiomics=radiomics, return_population_pred=False)
                seg_pred = torch.sigmoid(outputs['segmentation'])

                # Visualize samples from this batch
                batch_size = images.shape[0]
                for i in range(min(batch_size, num_samples - sample_count)):
                    idx = sample_count

                    # Original image
                    img = images[i, 0].cpu().numpy()
                    axes[idx, 0].imshow(img, cmap='gray')
                    axes[idx, 0].set_title('Input Image')
                    axes[idx, 0].axis('off')

                    # Ground truth mask
                    gt_mask = masks[i, 0].cpu().numpy()
                    axes[idx, 1].imshow(gt_mask, cmap='gray')
                    axes[idx, 1].set_title('Ground Truth')
                    axes[idx, 1].axis('off')

                    # Predicted mask
                    pred_mask = seg_pred[i, 0].cpu().numpy()
                    axes[idx, 2].imshow(pred_mask, cmap='gray')
                    axes[idx, 2].set_title('Prediction')
                    axes[idx, 2].axis('off')

                    sample_count += 1

                if sample_count >= num_samples:
                    break

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")

        plt.show()

    def evaluate_by_population(self, threshold=0.5):
        """
        Evaluate model separately for each population.

        Args:
            threshold: Threshold for binary segmentation

        Returns:
            Dictionary with metrics for each population
        """
        # Initialize metrics dictionary with all possible population labels
        population_metrics = {label: {
            'dice': [], 'iou': [], 'jaccard': [],
            'precision': [], 'recall': [],
            'pixel_accuracy': [], 'hausdorff': []
        } for label in self.pop_names.keys()}

        with torch.no_grad():
            for images, masks, population_labels, radiomics in self.test_loader:
                images = images.to(self.device)
                masks = masks.to(self.device)
                radiomics = radiomics.to(self.device)

                # Forward pass
                outputs = self.model(images, radiomics=radiomics, return_population_pred=False)
                seg_pred = outputs['segmentation']

                # Compute metrics for each sample
                for i in range(seg_pred.shape[0]):
                    pop_label = population_labels[i].item()

                    if pop_label in population_metrics:
                        dice = self.compute_dice_score(seg_pred[i:i+1], masks[i:i+1], threshold)
                        iou = self.compute_iou(seg_pred[i:i+1], masks[i:i+1], threshold)
                        jaccard = self.compute_jaccard_index(seg_pred[i:i+1], masks[i:i+1], threshold)
                        precision = self.compute_precision(seg_pred[i:i+1], masks[i:i+1], threshold)
                        recall = self.compute_recall(seg_pred[i:i+1], masks[i:i+1], threshold)
                        pixel_acc = self.compute_pixel_accuracy(seg_pred[i:i+1], masks[i:i+1], threshold)
                        hausdorff = self.compute_hausdorff_distance(seg_pred[i:i+1], masks[i:i+1], threshold)

                        population_metrics[pop_label]['dice'].append(dice)
                        population_metrics[pop_label]['iou'].append(iou)
                        population_metrics[pop_label]['jaccard'].append(jaccard)
                        population_metrics[pop_label]['precision'].append(precision)
                        population_metrics[pop_label]['recall'].append(recall)
                        population_metrics[pop_label]['pixel_accuracy'].append(pixel_acc)
                        population_metrics[pop_label]['hausdorff'].append(hausdorff)

        # Compute statistics for each population
        results = {}

        for pop_id, metrics in population_metrics.items():
            if len(metrics['dice']) > 0:
                results[self.pop_names[pop_id]] = {
                    'dice_mean': np.mean(metrics['dice']),
                    'dice_std': np.std(metrics['dice']),
                    'iou_mean': np.mean(metrics['iou']),
                    'iou_std': np.std(metrics['iou']),
                    'jaccard_mean': np.mean(metrics['jaccard']),
                    'jaccard_std': np.std(metrics['jaccard']),
                    'precision_mean': np.mean(metrics['precision']),
                    'precision_std': np.std(metrics['precision']),
                    'recall_mean': np.mean(metrics['recall']),
                    'recall_std': np.std(metrics['recall']),
                    'pixel_accuracy_mean': np.mean(metrics['pixel_accuracy']),
                    'pixel_accuracy_std': np.std(metrics['pixel_accuracy']),
                    'hausdorff_mean': np.mean(metrics['hausdorff']),
                    'hausdorff_std': np.std(metrics['hausdorff']),
                    'num_samples': len(metrics['dice'])
                }

        return results

    def print_population_results(self, results):
        """Print per-population evaluation results"""
        print("=" * 60)
        print("PER-POPULATION SEGMENTATION METRICS")
        print("=" * 60)
        for pop_name, metrics in results.items():
            print(f"\n{pop_name}:")
            print(f"  Dice Score:       {metrics['dice_mean']:.4f} ± {metrics['dice_std']:.4f}")
            print(f"  IoU Score:        {metrics['iou_mean']:.4f} ± {metrics['iou_std']:.4f}")
            print(f"  Jaccard Index:    {metrics['jaccard_mean']:.4f} ± {metrics['jaccard_std']:.4f}")
            print(f"  Precision:        {metrics['precision_mean']:.4f} ± {metrics['precision_std']:.4f}")
            print(f"  Recall:           {metrics['recall_mean']:.4f} ± {metrics['recall_std']:.4f}")
            print(f"  Pixel Accuracy:   {metrics['pixel_accuracy_mean']:.4f} ± {metrics['pixel_accuracy_std']:.4f}")
            print(f"  Hausdorff Dist:   {metrics['hausdorff_mean']:.4f} ± {metrics['hausdorff_std']:.4f}")
            print(f"  Samples:          {metrics['num_samples']}")
