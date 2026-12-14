
from torch import nn
import torch
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

class SkinLesionClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        # TODO: Define a small CNN or adapt a torchvision backbone.
        # TODO: Define a classification head with one output per image.
        self.features = nn.Sequential(
            #convolutional layer 1
            nn.Conv2d(in_channels=3, out_channels=15, kernel_size=3, padding=1), #herkent beeldkenmerken zoals randen en texturen
            nn.ReLU(), #introduceert niet-lineariteit
            nn.MaxPool2d(2), #verkleint de ruimtelijke dimensies waardoor computatie efficienter wordt en overfitting wordt verminderd
            #convolutional layer 2
            nn.Conv2d(in_channels=15, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            #convolutional layer 3
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            #convolutional layer 4
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            #convolutional layer 5
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)) #reduce the spatial dimensions to 1x1
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),  # Assuming binary classification
            nn.ReLU(),  # Use ReLU or remove if you want raw logits
            nn.Linear(64, 1)
        )

    def forward(self, images):
        """Return raw logits.

        Args:
            images: float tensor with shape [B, 3, H, W].

        Returns:
            Float tensor with shape [B], including when B equals 1.
        """
        # TODO: Extract image features.
        # TODO: Apply the classification head.
        # TODO: Return logits with the required shape.
        #
        # Do not apply sigmoid here when using BCEWithLogitsLoss.
        features = self.features(images) # extract features from the images using the CNN layers
        logits = self.classifier(features) #apply classification head
        return logits.squeeze(1)  # Ensure shape is [B] instead of [B, 1]

class ResNet18Classifier(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.model = resnet18(weights=weights)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Linear(num_features, 1)  # Binary classification

    def forward(self, images):
        logits = self.model(images)
        return logits.squeeze(1)  # Ensure shape is [B] instead of [B, 1]
class efficientNetB0Classifier(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.model = efficientnet_b0(weights=weights)
        num_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(num_features, 1)  # Binary classification

    def forward(self, images):
        logits = self.model(images)
        return logits.squeeze(1)  # Ensure shape is [B] instead of [B, 1]

def predict(model, loader, device):
    """Generate predictions."""

    model.eval() #zet model in evalutie mode, zodat dropout en batchnorm layers anders werken dan tijdens training
    isic_ids = []
    probabilities = []

    with torch.no_grad():
        for batch in loader: 
            images = batch["image"].to(device) # zet de images op het juiste device (CPU of GPU)
            probs1 = torch.sigmoid(model(images)) #voer de images door het model en pas sigmoid toe om de kansen te krijgen dat de images tot de positieve klasse behoren
            probs2 = torch.sigmoud(model(torch.flip(images, dims=[3]))) #voer de horizontaal gespiegeld images door het model en pas sigmoid toe om de kansen te krijgen dat de images tot de positieve klasse behoren
            probs3 = torch.sigmoid(model(torch.flip(images, dims=[2]))) #voer de verticaal gespiegeld images door het model en pas sigmoid toe om de kansen te krijgen dat de images tot de positieve klasse behoren
            probs4 = torch.sigmoid(model(torch.flip(images, dims=[2, 3]))) #voer de horizontaal en verticaal gespiegeld images door het model en pas sigmoid toe om de kansen te krijgen dat de images tot de positieve klasse behoren
            probs = (probs1 + probs2 + probs3 + probs4) / 4 #gemiddelde van de kansen van de originele en gespiegeld images

            isic_ids.extend(batch["isic_id"]) # voeg de isic_ids van de batch toe aan de lijst van alle isic_ids
            probabilities.extend(probs.cpu().tolist()) #voeg de kansen van de batch toe aan de lijst van alle kansen, eerst omzetten naar CPU en dan naar een lijst

    return isic_ids, probabilities


 