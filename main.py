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
