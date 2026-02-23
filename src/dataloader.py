from __future__ import absolute_import
import numpy as np
import pandas as pd
import cv2
import os
import random
import torch
from torch.utils.data import TensorDataset, DataLoader
import kagglehub
from tensorflow.keras.preprocessing import image
from sklearn.model_selection import train_test_split
# In ipython-input-6-6221f581e10f, remove the import
# from torchvision.transforms import *
import math
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from src.transforms import data_transforms, RandomErasing


SEED = 13
np.random.seed(SEED)
torch.manual_seed(SEED)

def load_dataset():
    root_dataset_dir = kagglehub.dataset_download("paultimothymooney/breast-histopathology-images")
    print("Path to dataset files:", root_dataset_dir)

    dataset_dir = []

    for folder in os.listdir(root_dataset_dir):
        normal_samples_dir = os.path.join(root_dataset_dir, folder, '0')
        cancerous_samples_dir = os.path.join(root_dataset_dir, folder, '1')

        if os.path.isdir(normal_samples_dir):
            dataset_dir += [(os.path.join(normal_samples_dir, img_dir), 0) for img_dir in os.listdir(normal_samples_dir)]
        if os.path.isdir(cancerous_samples_dir):
            dataset_dir += [(os.path.join(cancerous_samples_dir, img_dir), 1) for img_dir in os.listdir(cancerous_samples_dir)]

    df = pd.DataFrame(dataset_dir, columns=['filepath', 'label'])

    
    return df

def preprocess_images(df):
    N_IDC = df[df['label'] == 0]['filepath'].tolist()
    P_IDC = df[df['label'] == 1]['filepath'].tolist()

    NewN_IDC = N_IDC[:78786]

    non_img_arr = []
    can_img_arr = []

    for img in NewN_IDC:
        n_img = cv2.imread(img, cv2.IMREAD_COLOR)
        n_img_size = cv2.resize(n_img, (50, 50), interpolation=cv2.INTER_LINEAR)
        non_img_arr.append([n_img_size, 0])

    for img in P_IDC:
        c_img = cv2.imread(img, cv2.IMREAD_COLOR)
        c_img_size = cv2.resize(c_img, (50, 50), interpolation=cv2.INTER_LINEAR)
        can_img_arr.append([c_img_size, 1])

    all_img_paths = non_img_arr[:12389] + can_img_arr[:12389]
    random.shuffle(all_img_paths)

    X = []
    y = []

    for feature, label in all_img_paths:
        X.append(feature)
        y.append(label)

    X = np.array(X)
    y = np.array(y)

    return X, y


def create_dataloaders(X, y, batch_size=64, use_random_erasing=False):
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.utils import to_categorical

    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3)
    Y_train = to_categorical(Y_train, num_classes=2)
    Y_test = to_categorical(Y_test, num_classes=2)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32).permute(0, 3, 1, 2)
    y_train_tensor = torch.tensor(Y_train[:, 1], dtype=torch.float32).unsqueeze(1)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).permute(0, 3, 1, 2)
    y_test_tensor = torch.tensor(Y_test[:, 1], dtype=torch.float32).unsqueeze(1)

    if use_random_erasing:
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            RandomErasing(probability=0.5)
        ])
        X_train_tensor = torch.stack([transform(img) for img in X_train_tensor])
        # Nota: test no lleva RandomErasing

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, train_dataset


class HistopathologyDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

def dataloader(df_breast_cancer, batch_size=64):
    x_train_paths, x_test_paths, y_train_paths, y_test_paths = train_test_split(
        df_breast_cancer['filepath'], df_breast_cancer['label'],
        test_size=0.2, random_state=13, stratify=df_breast_cancer['label']
    )

    train_dataset = HistopathologyDataset(x_train_paths.values, y_train_paths.values, transform=data_transforms['train'])
    val_dataset = HistopathologyDataset(x_test_paths.values, y_test_paths.values, transform=data_transforms['val'])
        
    dataloaders_dict = {
        'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4),
        'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    }

    return dataloaders_dict



