import argparse
from pathlib import Path
from dataset import (
    ISICDataset,
    build_transforms,
    read_metadata,
    split_metadata,
)
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch import nn
from model import SkinLesionClassifier, predict, ResNet18Classifier, efficientNetB0Classifier
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

def compute_auc(targets, probabilities):
   targets = np.array(targets)
   probabilities = np.array(probabilities)
   min_tpr = 0.8
   max_fpr = 0.2
   inverted_targets = 1 - targets
   inverted_probabilities = 1 - probabilities
   standard_auc = roc_auc_score(inverted_targets, inverted_probabilities, max_fpr=max_fpr)
   pauc = (0.5 * max_fpr**2 + (max_fpr-0.5*max_fpr**2)/0.5 * (standard_auc-0.5))
   return pauc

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

    train_dataset = ISICDataset(train_metadata, args.data_dir / "train-image.hdf5", train_transforms, training=True) #create training dataset
    val_dataset = ISICDataset(val_metadata, args.data_dir / "train-image.hdf5", val_transforms, training=True) #create validation dataset

    num_positive = (train_metadata["target"]==1).sum() #count number of positive samples in training set
    num_negative = (train_metadata["target"]==0).sum() #count number of
    positive_fraction = 0.015
    positive_weight = positive_fraction / num_positive #calculate weight for positive samples
    negative_weight = (1 - positive_fraction) / num_negative #calculate weight for negative samples
    sample_weights = torch.tensor([positive_weight if target == 1 else negative_weight for target in train_metadata["target"]], dtype=torch.float32) #create a tensor of sample weights based on the target labels
    epoch_samples = min(len(sample_weights), 80000)
    sampler = WeightedRandomSampler(sample_weights, epoch_samples, replacement=True)
    
    print(f"Target positive sampling fraction: {positive_fraction:.1%}")

    use_persistent = args.num_workers > 0
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=True, persistent_workers=use_persistent)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=use_persistent)

    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    model = efficientNetB0Classifier(pretrained=True).to(device) #initialize the model and move it to the specified device

    # num_positive = (train_metadata["target"]==1).sum() #eerste aanpassing: class imbalance
    # num_negative = (train_metadata["target"]==0).sum()
    # pos_weight = torch.tensor([100.0], dtype=torch.float32, device=device) #calculate positive class weight for BCEWithLogitsLoss to handle class imbalance
    # print(f"Positive class weight: {pos_weight.item():.4f}")


    criterion = nn.BCEWithLogitsLoss() #define the loss function for binary classification
    val_criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    print("Model initialized and ready for training.")

    best_pauc = -float("inf")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True) #create output directory if it doesn't exist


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
       train_loss = running_loss / epoch_samples
       print(f"Epoch {epoch+1}/{args.epochs}, Training Loss: {train_loss:.4f}")

       model.eval()
       val_running_loss = 0.0
       all_targets = []
       all_probabilities = []
       with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device) #move images to the specified device
                targets = batch["target"].float().to(device) #move targets to the specified device and convert to float
                logits = model(images) #forward pass through the model
                loss = val_criterion(logits, targets) #compute the loss
                val_running_loss += loss.item() * images.size(0) #accumulate the loss
                probabilities = torch.sigmoid(logits) #convert logits to probabilities using sigmoid
                all_targets.extend(targets.cpu().tolist()) #move targets to CPU and convert to list
                all_probabilities.extend(probabilities.cpu().tolist()) #move probabilities to CPU and convert to list
       val_loss = val_running_loss / len(val_dataset)
       auc = roc_auc_score(all_targets, all_probabilities) #compute AUC score
       pauc = compute_auc(all_targets, all_probabilities) #compute pAUC score
       print(f"Epoch {epoch+1}/{args.epochs}, Validation Loss: {val_loss:.4f}, AUC: {auc:.4f}, pAUC: {pauc:.4f}")

       if pauc > best_pauc:
           best_pauc = pauc
           torch.save(model.state_dict(), args.checkpoint) #save the model checkpoint
           print(f"New best pAUC: {best_pauc:.4f}")

       scheduler.step()

def run_prediction(args):
    """Load a checkpoint and export submission.csv."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #set device to GPU if available, otherwise CPU
    test_metadata = read_metadata(args.data_dir / "test-metadata.csv", training=False) #read test metadata from CSV file
    test_transforms = build_transforms(args.image_size, training=False) #build data augmentation transforms for testing
    test_dataset = ISICDataset(test_metadata, args.data_dir / "test-image.hdf5", test_transforms, training=False) #create test dataset
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers) #create test dataloader
    model = efficientNetB0Classifier(pretrained=False).to(device) #initialize the model and move it to the specified device
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)) #load the model checkpoint

    isic_ids, probabilities = predict(model, test_loader, device) #generate predictions using the model
    submission_df = pd.DataFrame({"isic_id": isic_ids, "target": probabilities}) #create a DataFrame for submission
    args.output_dir.mkdir(parents=True, exist_ok=True) #create output directory if it doesn't exist
    submission_df.to_csv(args.output_dir / "submission.csv", index=False) #save the submission DataFrame to a CSV file
    print(f"Submission saved to {args.output_dir / 'submission.csv'}")

  
 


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
  parser.add_argument("--lr", type=float, default=1e-4)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--num-workers", type=int, default=0)

  args = parser.parse_args()

  if args.mode == "train":
      run_training(args)
  else:
      run_prediction(args)
