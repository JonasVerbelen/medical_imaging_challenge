from pathlib import Path

import h5py
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedGroupKFold
import io
from torchvision import transforms
from PIL import Image


def read_metadata(path, training=True):
    """Read metadata and return a pandas DataFrame.

    Required columns:
        Training: isic_id, patient_id, target
        Test: isic_id
    """
    metadata = pd.read_csv(path) #read the CSV file into a dataframe
    required_columns = ["isic_id"] 
    if training:
        required_columns += ["patient_id", "target"]
    for col in required_columns:
        if col not in metadata.columns: #check required columns
            raise ValueError(f"Missing required column: {col}")
    if metadata[required_columns].isnull().any().any(): #check for missing indentifiers
        raise ValueError("Missing identifiers in required columns")
    if training and not metadata["target"].isin([0,1]).all(): #check that training targets contain only 0 and 1
        raise ValueError("Training targets must contain only 0 and 1")

    return metadata
    # TODO: Read the CSV file.
    # TODO: Check required columns and missing identifiers.
    # TODO: Check that training targets contain only 0 and 1.
    raise NotImplementedError("TODO: read and validate metadata")


def split_metadata(metadata, seed=42):
    """Return training and validation DataFrames.

    Requirements:
        - No patient appears in both splits.
        - Both splits contain both target classes.
        - Every input row belongs to exactly one split.
        - The split is reproducible.
    """
    splitter = StratifiedGroupKFold(n_splits=5, shuffle = True, random_state=seed)
    train_idx, val_idx = next(splitter.split(metadata, y=metadata["target"], groups=metadata["patient_id"])) #split the data into training and validation sets using StratifiedGroupKFold to ensure no patient overlaps

    #check patient overlap
    train_metadata = metadata.iloc[train_idx].reset_index(drop=True)
    val_metadata = metadata.iloc[val_idx].reset_index(drop=True)
    train_patients = set(train_metadata["patient_id"])
    val_patients = set(val_metadata["patient_id"])

    if train_patients & val_patients:
        raise ValueError("Patients appear in both training and validation sets")

    #check class distributions
    if train_metadata["target"].nunique() != 2 or val_metadata["target"].nunique() != 2:
        raise ValueError("Both splits must contain both target classes")
    #check that every input row belongs to exactly one split
    if len(train_metadata) + len(val_metadata) != len(metadata):
        raise ValueError("Every input row must belong to exactly one split")
    return train_metadata, val_metadata 

    # TODO: Split the data using patient_id as the grouping variable.
    # Hint: Consider sklearn.model_selection.StratifiedGroupKFold.
    # TODO: Check patient overlap and class distributions.
    raise NotImplementedError("TODO: implement a patient-level split")


def build_transforms(image_size=224, training=True):
    """Return a transform mapping an RGB PIL image to a tensor [3, H, W]."""
    transform_list = [transforms.Resize((image_size, image_size))]
    if training: #define data augmentation transforms only for training
        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),transforms.RandomVerticalFlip(p=0.5),transforms.RandomRotation(degrees=15),transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)])
    #convert to tensor and normalize
    transform_list.extend([transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    return transforms.Compose(transform_list)
        
    # TODO: Resize the image.
    # TODO: Apply augmentation only during training.
    # TODO: Convert to a tensor and normalize.
    raise NotImplementedError("TODO: define image transforms")
    #deze code gaat voor trainingdata de afbeelding resizen naar 224X224 pixels, vervolgens augmentatie toepassen zoals horizontaal en verticaal flippen, roteren tot 15 graden en de helderheid en contrast aanpassen. 
    #Daarna zet het de afbeelding om naar een tensor en normaliseert dit. De validatie data wordt alleen geresized en omgezet naar een tensor en genormaliseerd.

class ISICDataset(Dataset):
    """Load images from a competition HDF5 file.

    Each item must contain:
        image: float32 tensor with shape [3, H, W]
        isic_id: string

    Training items must also contain:
        target: scalar float32 tensor

    After batching, images have shape [B, 3, H, W] and targets have
    shape [B].
"""


    def __init__(self, metadata, image_path, transform, training=True):
        self.metadata = metadata.reset_index(drop=True).copy()
        self.image_path = Path(image_path)
        self.transform = transform
        self.training = training


    def __len__(self):
        return len(self.metadata)


    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        isic_id = row["isic_id"]

        # TODO: Open the HDF5 file using h5py.File.
        # TODO: Read the encoded image bytes using isic_id as the key.
        # Hint: Decode the bytes using io.BytesIO and PIL.Image.
        # TODO: Convert the image to RGB and apply self.transform.
        # TODO: Return a dictionary following the contract above.
        # Include target only when self.training is True.
        #
        # Use a context manager for the HDF5 file. Do not share an
        # open file handle between DataLoader workers.
        with h5py.File(self.image_path, "r") as file: #read the HDF5 file using h5py
            image_bytes = file[isic_id][()] #read the encoded image bytes using isic_id as the key
        with Image.open(io.BytesIO(image_bytes)) as img: #decode the bytes using io.BytesIO and PIL.Image
            image = img.convert("RGB") #convert the image to RGB
        image = self.transform(image) #apply the transform

        #create the output dictionary
        output = {"image": image, "isic_id": isic_id}
        if self.training:
            target = row["target"]
            output["target"] = torch.tensor(target, dtype=torch.float32) #add the target to the output dictionary if training is True
        return output


        raise NotImplementedError(f"TODO: load image {isic_id}")
