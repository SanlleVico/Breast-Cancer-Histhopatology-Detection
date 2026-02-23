import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns
import cv2
import glob
import random
from os import listdir
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import kagglehub
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import torch
import os
import tensorflow as tf
import keras.utils as image
print("importing is finished")


SEED = 13

np.random.seed(SEED)
tf.random.set_seed(SEED)

# If this cell fails you need to change the runtime of your colab notebook to GPU
# Go to Runtime -> Change Runtime Type and select GPU
assert torch.cuda.is_available(), "GPU is not enabled"

# use gpu if available
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def get_n_params(model, learnable_only=True):
  """Utility function to count the number of parameters in a model"""
  n_params = [p.numel() for p in model.parameters() if (p.requires_grad or not(learnable_only))]
  return sum(n_params)


root_dataset_dir  = kagglehub.dataset_download("paultimothymooney/breast-histopathology-images")

print("Path to dataset files:", root_dataset_dir)

dataset_dir = []

for folder in os.listdir(root_dataset_dir):
    normal_samples_dir = os.path.join(root_dataset_dir, folder, '0')
    cancerous_samples_dir = os.path.join(root_dataset_dir, folder, '1')

    if(os.path.isdir(normal_samples_dir)):
        dataset_dir += [(os.path.join(normal_samples_dir, img_dir), 0) for img_dir in os.listdir(normal_samples_dir)]

    if(os.path.isdir(cancerous_samples_dir)):
        dataset_dir += [(os.path.join(cancerous_samples_dir, img_dir), 1) for img_dir in os.listdir(cancerous_samples_dir)]

df_breast_cancer = pd.DataFrame(dataset_dir, columns=['filepath', 'label'])
df_breast_cancer.head()

def plot_images(filepaths, title, image_size=(50, 50)):

    n = len(filepaths)

    plt.figure(figsize=(n * 3, 3), dpi=50)

    for i, filepath in enumerate(filepaths):
        img = tf.io.read_file(filepath)
        img = tf.image.decode_image(img, channels=3)
        img = tf.image.resize(img, image_size)
        img = img.numpy().astype('uint8')

        plt.subplot(1, n, i + 1)
        plt.imshow(img)
        plt.title(f'{title} {i+1}', fontsize=10)
        plt.axis('off')

    plt.show()

normal_samples_show = df_breast_cancer[df_breast_cancer['label'] == 0].sample(3)['filepath'].tolist()
cancerous_samples_show = df_breast_cancer[df_breast_cancer['label'] == 1].sample(3)['filepath'].tolist()
plot_images(normal_samples_show, title='normal sample')
plot_images(cancerous_samples_show, title='cancerous sample')


x_train_paths, x_test_paths, y_train_paths, y_test_paths = train_test_split(df_breast_cancer['filepath'], df_breast_cancer['label'], test_size=0.2, random_state=SEED, stratify=df_breast_cancer['label'])

print('Total Samples', len(df_breast_cancer))
print(f'Samples to Train: {len(x_train_paths)}')
print(y_train_paths.value_counts())
print(f'Samples to Test: {len(x_test_paths)}')
print(y_test_paths.value_counts())

print(x_train_paths)
print(y_train_paths)


# Custom Dataset
class HistopathologyDataset(Dataset):
    def __init__(self, filepaths, labels, transform=None):
        self.filepaths = filepaths.reset_index(drop=True)
        self.labels = labels.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        img_path = self.filepaths[idx]
        label = self.labels[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

# Image transforms
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  # <- Add this line
    transforms.Resize((28, 28)),  # Smaller image to match CNN output size
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# Create Dataset and DataLoader
train_dataset = HistopathologyDataset(x_train_paths, y_train_paths, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2)

val_dataset = HistopathologyDataset(x_test_paths, y_test_paths, transform=transform)

val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=2)


# Your Code Here
class CNN(nn.Module):
    def __init__(self, n_feature, output_size):
        super(CNN, self).__init__()
        self.n_feature = n_feature
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=n_feature, kernel_size = 5)
        self.conv2 = nn.Conv2d(n_feature, n_feature, kernel_size=5)
        self.fc1 = nn.Linear(n_feature*4*4, 50)
        self.fc2 = nn.Linear(50, 10)
        self.maxpool = nn.MaxPool2d(kernel_size=2)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.maxpool(x)
        x = x.view(-1, self.n_feature*4*4)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x
    
torch.backends.cudnn.benchmark = True
learning_rate = 1e-2
lambda_l2 = 1e-5
momentum = 0.5
torch.manual_seed(0) # seed for reproductibility

output_size = 10  # there are 10 classes

model = CNN(6, output_size)

print(f"Number of parameters {get_n_params(model)}:")

# move model to gpu if available
model.to(device)

# nn package also has different loss functions.
# we use cross entropy loss for our classification task
criterion = torch.nn.CrossEntropyLoss() # https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html#torch.nn.CrossEntropyLoss

# we use the optim package to apply
# stochastic gradient descent for our parameter updates
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=lambda_l2) # built-in L2

@torch.no_grad()  # prevent this function from computing gradients
def validate(criterion, model, loader):

    val_loss = 0
    correct = 0

    model.eval()

    for data, target in loader:

        data, target = data.to(device), target.to(device)

        output = model(data)
        loss = criterion(output, target)
        val_loss += loss.item()
        pred = output.data.max(1, keepdim=True)[1] # get the index of the max logit
        correct += pred.eq(target.view_as(pred)).sum().item()

    val_loss /= len(loader.dataset)
    accuracy = 100. * correct / len(loader.dataset)
    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        val_loss, correct, len(loader.dataset), accuracy))


    return val_loss


def train(epoch, criterion, model, optimizer, loader):

    total_loss = 0.0

    model.train()

    for batch_idx, (data, target) in enumerate(loader):

        optimizer.zero_grad()

        data, target = data.to(device), target.to(device)

        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 100 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(loader.dataset),
                100. * batch_idx / len(loader), loss.item()))


        total_loss += loss.item()  #.item() is very important here? Why?

    return total_loss / len(loader.dataset)

losses = {"train": [], "val": []}
for epoch in range(10):

    train_loss = train(epoch, criterion, model, optimizer, train_loader)
    val_loss = validate(criterion, model, val_loader)
    losses["train"].append(train_loss)
    losses["val"].append(val_loss)

    plt.plot(losses["train"], label="training loss")
    plt.plot(losses["val"], label="validation loss")

    plt.legend()
    plt.pause(0.000001)
    plt.show()