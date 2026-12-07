import argparse
from pathlib import Path
from dataset import (
    ISICDataset,
    build_transforms,
    read_metadata,
    split_metadata,
)
import torch
from torch.utils.data import DataLoader
from torch import nn
from model import SkinLesionClassifier

def run_training(args):
    """Build the training pipeline and save the best checkpoint."""
    # TODO:
    torch.manual_seed(args.seed) #set random seed for reproducibility
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #set device to GPU if available, otherwise CPU
    print(f"Using device: {device}")

    metadata = read_metadata(args.data_dir / "train-metadata.csv", training=True) #read metadata from CSV file
    train_metadata, val_metadata = split_metadata(metadata, seed=args.seed) #split metadata into training and validation sets

    train_transforms = build_transforms(args.image_size, training=True) #build data augmentation transforms for training
    val_transforms = build_transforms(args.image_size, training=False) #build data augmentation transforms for validation

    train_dataset = ISICDataset(train_metadata, args.data_dir / "train-images", train_transforms, training=True) #create training dataset
    val_dataset = ISICDataset(val_metadata, args.data_dir / "train-images", val_transforms, training=False) #create validation dataset

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers) #create training dataloader
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers) #create validation dataloader

    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    model = SkinLesionClassifier().to(device) #initialize the model and move it to the specified device
    criterion = nn.BCEWithLogitsLoss() #define the loss function for binary classification
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr) #define the optimizer
    print("Model initialized and ready for training.")

    for epoch in range(args.epochs):
       model.train() #set model to training mode
       running_loss = 0.0
       for batch in train_loader:
           images = batch["image"].to(device) #move images to the specified device
           targets = batch["target"].float().to(device) #move targets to the specified device and convert to float
           optimizer.zero_grad() #zero the gradients
           logits = model(images) #forward pass through the model
           loss = criterion(logits, targets) #compute the loss
           loss.backward() #backward pass to compute gradients
           optimizer.step() #update model parameters
           running_loss += loss.item() * images.size(0) #accumulate the loss
    train_loss = running_loss / len(train_dataset)
    print(f"Epoch {epoch+1}/{args.epochs}, Training Loss: {train_loss:.4f}")


def run_prediction(args):
  """Load a checkpoint and export submission.csv."""
  # TODO:



if __name__ == "__main__":

  parser = argparse.ArgumentParser(description="ISIC 2024 student lab")

  parser.add_argument(
      "--mode", choices=("train", "predict"), default="train"
  )
  parser.add_argument("--data-dir", type=Path, default=Path("data"))
  parser.add_argument(
      "--checkpoint", type=Path, default=Path("outputs/model.pt")
  )
  parser.add_argument(
      "--output-dir", type=Path, default=Path("outputs")
  )
  parser.add_argument("--epochs", type=int, default=5)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--image-size", type=int, default=224)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--num-workers", type=int, default=0)

  args = parser.parse_args()

  if args.mode == "train":
      run_training(args)
  else:
      run_prediction(args)
