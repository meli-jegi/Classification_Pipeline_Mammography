import torch
import torch.nn as nn
import torchvision.models as models
import timm
from torchvision.models import (
    resnet18, ResNet18_Weights,
    resnet50, ResNet50_Weights,
    mobilenet_v3_large, MobileNet_V3_Large_Weights,
    alexnet, AlexNet_Weights,
    vgg16, VGG16_Weights,
    densenet121, DenseNet121_Weights,
    squeezenet1_0, SqueezeNet1_0_Weights
)

#custom small CNN 
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

class ModifiedSqueezeNet(nn.Module):
    def __init__(self, original_model, num_classes, dropout_rate):
        super(ModifiedSqueezeNet, self).__init__()
        self.features = original_model.features
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Conv2d(512, num_classes, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def get_model(name, num_classes=2, pretrained=True, tune_level='full'):
    name = name.lower()
    dropout_rate = 0.5
    hidden_dim = 512

    if name == 'simplecnn':
        model = SimpleCNN(num_classes=num_classes)
        return model

    elif name == 'resnet18':
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.fc.in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(hidden_dim, num_classes)
        )

    elif name == 'resnet50':
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = resnet50(weights=weights)
        model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.fc.in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(hidden_dim, num_classes)
        )

    elif name == 'mobilenet_v3_large':
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = mobilenet_v3_large(weights=weights)
        # MobileNetV3 classifier is a Sequential with Linear layer at index 3
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.classifier[3].in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.Hardswish(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(hidden_dim, num_classes)
        )

    elif name == 'efficientnet_b0':
        model = timm.create_model('efficientnet_b0', pretrained=pretrained, drop_path_rate=0.2)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.classifier.in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(hidden_dim, num_classes)
        )

    elif name == 'efficientnet_b1':
        model = timm.create_model('efficientnet_b1', pretrained=pretrained, drop_path_rate=0.2)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.classifier.in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(hidden_dim, num_classes)
        )

    elif name == 'squeezenet1_0':
        weights = SqueezeNet1_0_Weights.DEFAULT if pretrained else None
        original_model = squeezenet1_0(weights=weights)
        # Use custom wrapper for SqueezeNet
        model = ModifiedSqueezeNet(original_model, num_classes, dropout_rate)

    elif name == 'densenet121':
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        model = densenet121(weights=weights)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.classifier.in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(hidden_dim, num_classes)
        )

    elif name == 'alexnet':
        weights = AlexNet_Weights.DEFAULT if pretrained else None
        model = alexnet(weights=weights)
        # AlexNet classifier expects flattened features, first layer takes 256*6*6 = 9216
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(9216, hidden_dim),  # Fixed input size
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(hidden_dim, num_classes)
        )

    elif name == 'vgg16':
        weights = VGG16_Weights.DEFAULT if pretrained else None
        model = vgg16(weights=weights)
        # VGG16 classifier expects flattened features, first layer takes 512*7*7 = 25088
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(25088, hidden_dim),  # Fixed input size for VGG16
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(hidden_dim, num_classes)
        )

    elif name == 'maxvit':
        model = timm.create_model('maxvit_tiny_rw_224', pretrained=pretrained, drop_rate=dropout_rate)
        model.head = nn.Sequential(
            nn.Linear(model.head.in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes)
        )

    else:
        raise ValueError(f"Unsupported model: {name}")

    if pretrained:
        # First freeze all parameters
        for param in model.parameters():
            param.requires_grad = False

        if tune_level == 'full':
            # Unfreeze all parameters for full fine-tuning
            for param in model.parameters():
                param.requires_grad = True
        elif tune_level == 'partial':
            # Only unfreeze the classifier/head layers
            if hasattr(model, 'classifier'):
                for param in model.classifier.parameters():
                    param.requires_grad = True
            elif hasattr(model, 'fc'):
                for param in model.fc.parameters():
                    param.requires_grad = True
            elif hasattr(model, 'head'):
                for param in model.head.parameters():
                    param.requires_grad = True
        # For SqueezeNet, handle the special case
        if name == 'squeezenet1_0' and tune_level == 'partial':
            for param in model.classifier.parameters():
                param.requires_grad = True

    return model
