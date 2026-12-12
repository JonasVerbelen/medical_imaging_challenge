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
    if training:
        transform_list = [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=180),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        ]
    else:
        transform_list = [transforms.Resize((image_size, image_size))]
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

        self._file = None

        self.isic_ids = self.metadata["isic_id"].tolist()
        if self.training:
            self.targets = self.metadata["target"].tolist()


    def __len__(self):
        return len(self.isic_ids)


    def __getitem__(self, index):
        isic_id = self.isic_ids[index]

        if self._file is None:
            self._file = h5py.File(self.image_path, "r")

        image_bytes = self._file[isic_id][()]
        with Image.open(io.BytesIO(image_bytes)) as img:
            image = img.convert("RGB")
        image = self.transform(image)

        output = {"image": image, "isic_id": isic_id}
        if self.training:
            output["target"] = torch.tensor(self.targets[index], dtype=torch.float32)
        return output
