import matplotlib
matplotlib.use('Agg')  
import os
import copy
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
import numpy as np
import cv2
from collections import Counter

from models import get_model
from dataloader import get_dataloaders


def plot_metrics(train_values, val_values, metric_name, save_dir, model_name):
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_values) + 1)
    plt.plot(epochs, train_values, 'bo-', label=f'Train {metric_name}', linewidth=2)
    plt.plot(epochs, val_values, 'ro-', label=f'Val {metric_name}', linewidth=2)
    plt.title(f'{model_name} {metric_name} over Epochs', fontsize=14)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel(metric_name, fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"{model_name}_{metric_name.lower().replace(' ', '_')}.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()


def print_class_distribution(dataloader, phase):
    all_labels = []
    for _, labels, _ in dataloader:
        all_labels.extend(labels.numpy())
    counter = Counter(all_labels)
    print(f"\nClass distribution in {phase} set: {counter}")
    total = sum(counter.values())
    for k, v in counter.items():
        print(f"  Class {k}: {v} ({v/total:.2%})")


def get_class_weights(dataloader, num_classes):
    all_labels = []
    for _, labels, _ in dataloader:
        all_labels.extend(labels.numpy())
    counter = Counter(all_labels)
    counts = [counter[i] if i in counter else 0 for i in range(num_classes)]
    print("Class counts:", counts)
    
    #inverse frequency weights
    weights = []
    for c in counts:
        weights.append(1.0 / c if c > 0 else 0.0)
    weights = torch.FloatTensor(weights)
    weights = weights / weights.sum() * num_classes  # Normalize
    print("Class weights:", weights)
    return weights


def train_model(model, dataloaders, dataset_sizes, device, criterion, optimizer, scheduler, num_epochs, save_dir, model_name):
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-" * 40)

        for phase in ['train', 'val']:
            if phase not in dataloaders or dataloaders[phase] is None:
                continue

            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            for batch_idx, (inputs, labels, _) in enumerate(dataloaders[phase]):
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            if phase == 'train':
                train_losses.append(epoch_loss)
                train_accuracies.append(epoch_acc.item())
            elif phase == 'val':
                val_losses.append(epoch_loss)
                val_accuracies.append(epoch_acc.item())
                scheduler.step(epoch_loss)
                
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    print(f"New best model! Validation accuracy: {best_acc:.4f}")
            
        print()

    plot_metrics(train_losses, val_losses, "Loss", save_dir, model_name)
    plot_metrics(train_accuracies, val_accuracies, "Accuracy", save_dir, model_name)

    print(f"Best validation accuracy: {best_acc:.4f}")
    model.load_state_dict(best_model_wts)
    return model


def evaluate_model(model, dataloader, device, class_names, save_dir, model_name):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for inputs, labels, _ in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)


    report = classification_report(all_labels, all_preds, target_names=class_names, 
                                 output_dict=False, digits=4)
    print("Classification Report:")
    print(report)
    
    with open(os.path.join(save_dir, f"{model_name}_classification_report.txt"), 'w') as f:
        f.write(f"Classification Report for {model_name}\n")
        f.write("=" * 50 + "\n")
        f.write(report)

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{model_name}_confusion_matrix.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()

    try:
        if len(class_names) == 2:
            roc_auc = roc_auc_score(all_labels, all_probs[:, 1])
            print(f"ROC-AUC Score: {roc_auc:.4f}")
            
            fpr, tpr, _ = roc_curve(all_labels, all_probs[:, 1])
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate', fontsize=12)
            plt.ylabel('True Positive Rate', fontsize=12)
            plt.title(f'ROC Curve - {model_name}', fontsize=14)
            plt.legend(loc="lower right", fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{model_name}_roc_curve.png"), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            

            precision, recall, _ = precision_recall_curve(all_labels, all_probs[:, 1])
            avg_precision = average_precision_score(all_labels, all_probs[:, 1])
            
            plt.figure(figsize=(8, 6))
            plt.plot(recall, precision, color='blue', lw=2,
                    label=f'PR curve (AP = {avg_precision:.3f})')
            plt.xlabel('Recall', fontsize=12)
            plt.ylabel('Precision', fontsize=12)
            plt.title(f'Precision-Recall Curve - {model_name}', fontsize=14)
            plt.legend(loc="lower left", fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{model_name}_pr_curve.png"), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        else:
            one_hot_labels = np.eye(len(class_names))[all_labels]
            roc_auc = roc_auc_score(one_hot_labels, all_probs, average='macro', multi_class='ovr')
            print(f"ROC-AUC Score (macro average): {roc_auc:.4f}")


            plt.figure(figsize=(10, 8))
            for i, class_name in enumerate(class_names):
                fpr, tpr, _ = roc_curve(one_hot_labels[:, i], all_probs[:, i])
                class_auc = roc_auc_score(one_hot_labels[:, i], all_probs[:, i])
                plt.plot(fpr, tpr, lw=2, 
                        label=f'{class_name} (AUC = {class_auc:.3f})')
            
            plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate', fontsize=12)
            plt.ylabel('True Positive Rate', fontsize=12)
            plt.title(f'Multi-class ROC Curves - {model_name}', fontsize=14)
            plt.legend(loc='lower right', fontsize=10)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"{model_name}_roc_curves.png"), 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
    except Exception as e:
        print(f"ROC-AUC calculation failed: {e}")

 
    print("\nMedical Performance Metrics:")
    print("-" * 30)
    
    if len(class_names) == 2:
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        print(f"Sensitivity (Recall): {sensitivity:.4f}")
        print(f"Specificity: {specificity:.4f}")
        print(f"Positive Predictive Value (Precision): {ppv:.4f}")
        print(f"Negative Predictive Value: {npv:.4f}")


def main(args):
    torch.manual_seed(42)
    np.random.seed(42)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Memory Available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    dataloaders, dataset_sizes, class_names = get_dataloaders(
        args.data_dir, args.batch_size, args.img_size, args.num_workers
    )

    for phase in ['train', 'val', 'test']:
        if phase in dataloaders:
            print_class_distribution(dataloaders[phase], phase)

    model = get_model(args.model_name, num_classes=len(class_names), 
                     pretrained=True, tune_level=args.tune_level).to(device)
    

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {args.model_name}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    class_weights = get_class_weights(dataloaders['train'], len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)


    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, 
                                                   patience=3)

    os.makedirs(args.save_dir, exist_ok=True)


    model = train_model(
        model, dataloaders, dataset_sizes, device, criterion,
        optimizer, scheduler, args.epochs, args.save_dir, args.model_name
    )


    torch.save(model.state_dict(), os.path.join(args.save_dir, f"{args.model_name}_best.pth"))
    print(f"Model saved to: {os.path.join(args.save_dir, f'{args.model_name}_best.pth')}")

    print("\n" + "="*50)
    print("FINAL EVALUATION ON TEST SET")
    print("="*50)
    evaluate_model(model, dataloaders['test'], device, class_names, args.save_dir, args.model_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train CNN model for breast cancer mammogram classification')
    parser.add_argument('--data_dir', type=str, required=True, 
                       help='Path to dataset folder containing train/val/test subdirs')
    parser.add_argument('--batch_size', type=int, default=32, 
                       help='Batch size for training')
    parser.add_argument('--img_size', type=int, default=224, 
                       help='Input image size')
    parser.add_argument('--num_workers', type=int, default=4, 
                       help='Number of data loading workers')
    parser.add_argument('--epochs', type=int, default=20, 
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4, 
                       help='Learning rate')
    parser.add_argument('--model_name', type=str, default='resnet18',
                       choices=['resnet18', 'resnet50', 'efficientnet_b0', 'efficientnet_b1',
                               'mobilenet_v3_large', 'densenet121', 'vgg16', 'alexnet',
                               'squeezenet1_0', 'maxvit', 'simplecnn'],
                       help='Model architecture to use')
    parser.add_argument('--tune_level', type=str, default='full', choices=['full', 'partial'],
                       help='Fine-tuning level: full or partial (classifier only)')
    parser.add_argument('--save_dir', type=str, default='results', 
                       help='Directory to save results')

    args = parser.parse_args()
    main(args)

