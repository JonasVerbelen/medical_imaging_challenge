from torch import nn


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
            nn.ReLU()  # Use ReLU or remove if you want raw logits
        )
        raise NotImplementedError("TODO: define model layers")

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

        raise NotImplementedError("TODO: implement the forward pass")


def predict(model, loader, device):
  """Generate predictions.

  Returns:
      A tuple (isic_ids, probabilities) containing aligned lists.
      Each probability must be a finite number in [0, 1].
  """
  # TODO: Enable evaluation mode and disable gradient computation.
  # TODO: Compute logits and convert them to probabilities.
  # TODO: Preserve the association between image IDs and predictions.

  raise NotImplementedError("TODO: implement prediction")