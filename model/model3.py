import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import glob
import random
from os import listdir
from sklearn.metrics import classification_report
import tensorflow as tf
import keras.utils as image
print("importing is finished")
import torch
import os
import kagglehub
from tensorflow.keras.preprocessing import image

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

print("Path to dataset files:", root_dataset_dir )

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

# Assuming your DataFrame is named `df`
# df should have columns: 'filepath' and 'label'
df = df_breast_cancer
# Separate images based on label
N_IDC = df[df['label'] == 0]['filepath'].tolist()
P_IDC = df[df['label'] == 1]['filepath'].tolist()

# Create a figure for plotting
plt.figure(figsize=(15, 15))

# Randomly sample 18 images from each class
some_non = np.random.randint(0, len(N_IDC), 18)
some_can = np.random.randint(0, len(P_IDC), 18)

# Display "no cancer" images
s = 0
for num in some_non:
    img = image.load_img(N_IDC[num], target_size=(100, 100))
    img = image.img_to_array(img)

    plt.subplot(6, 6, 2*s+1)
    plt.axis('off')
    plt.title('no cancer')
    plt.imshow(img.astype('uint8'))
    s += 1

# Display "IDC (+)" images
s = 1
for num in some_can:
    img = image.load_img(P_IDC[num], target_size=(100, 100))
    img = image.img_to_array(img)

    plt.subplot(6, 6, 2*s)
    plt.axis('off')
    plt.title('IDC (+)')
    plt.imshow(img.astype('uint8'))
    s += 1

plt.tight_layout()
plt.show()

NewN_IDC=N_IDC[:78786]
print(len(NewN_IDC))
print(len(P_IDC))

non_img_arr = []
can_img_arr = []

for img in NewN_IDC:
        
    n_img = cv2.imread(img, cv2.IMREAD_COLOR)
    n_img_size = cv2.resize(n_img, (50, 50), interpolation = cv2.INTER_LINEAR)
    non_img_arr.append([n_img_size, 0])
    
for img in P_IDC:
    c_img = cv2.imread(img, cv2.IMREAD_COLOR)
    c_img_size = cv2.resize(c_img, (50, 50), interpolation = cv2.INTER_LINEAR)
    can_img_arr.append([c_img_size, 1])

X = []
y = []

# Combine and shuffle the file paths first
all_img_paths = non_img_arr[:12389] + can_img_arr[:12389]
random.shuffle(all_img_paths)

# Process images and labels after shuffling
for feature, label in all_img_paths:
    X.append(feature)
    y.append(label)

# Convert lists to numpy arrays
X = np.array(X)
y = np.array(y)

print(f"Shape of X: {X.shape}")
print(f"Shape of y: {y.shape}")

from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3)

from tensorflow.keras.utils import to_categorical
Y_train = to_categorical(Y_train, num_classes = 2)
Y_test = to_categorical(Y_test, num_classes = 2)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
print("Training Labels Shape:", Y_train.shape)
print("Testing Labels Shape:", Y_test.shape)

# Convert to tensors and permute to (N, C, H, W)
X_train_tensor = torch.tensor(X_train, dtype=torch.float32).permute(0, 3, 1, 2)
y_train_tensor = torch.tensor(Y_train[:, 1], dtype=torch.float32).unsqueeze(1)  # Use only one class for binary
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).permute(0, 3, 1, 2)
y_test_tensor = torch.tensor(Y_test[:, 1], dtype=torch.float32).unsqueeze(1)

from torch.utils.data import TensorDataset, DataLoader

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

import torch.nn as nn
import torch.nn.functional as F

class OurCNN(nn.Module):
    def __init__(self, n_feature=3, output_size=1):  # RGB input, binary output
        super(OurCNN, self).__init__()

        self.conv1 = nn.Conv2d(n_feature, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

        # After two poolings: 50 → 25 → 12
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 12 * 12, 128)
        self.fc2 = nn.Linear(128, output_size)

    def forward(self, x):
      x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 50x50 → 25x25
      x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 25x25 → 12x12

      x = self.flatten(x)         # shape: (batch_size, 9216)
      x = F.relu(self.fc1(x))
      x = self.dropout(x)
      x = self.fc2(x)

      return x  # ✅ Don't call fc2 twice
    
import torch
from torch import nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, n_feature, output_size, in_channels=3):  # RGB input
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=n_feature, kernel_size=5)
        self.conv2 = nn.Conv2d(n_feature, n_feature, kernel_size=5)
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.fc1 = nn.Linear(n_feature * 9 * 9, 50)  # Adjusted based on 50x50 input
        self.fc2 = nn.Linear(50, output_size)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.maxpool(x)
        x = F.relu(self.conv2(x))
        x = self.maxpool(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)  # No sigmoid here
        return x
    
from tensorflow.keras import layers, models, regularizers

class CustomCNN(tf.keras.Model):
    def __init__(self):
        super(CustomCNN,self).__init__()

        self.conv1 = layers.Conv2D(32,(3,3),activation="relu", kernel_initializer = "he_uniform", padding = "same")
        self.bn1 = layers.BatchNormalization()
        self.conv2 = layers.Conv2D(32,(3,3),activation="relu", kernel_initializer = "he_uniform", padding = "same")
        self.pool1 = layers.MaxPooling2D((2,2))
        self.bn2 = layers.BatchNormalization()
        self.drop1 = layers.Dropout(0.3)

        self.conv3 = layers.Conv2D(64,(3,3),activation="relu", kernel_initializer = "he_uniform", padding = "same")
        self.bn3 = layers.BatchNormalization()
        self.conv4 = layers.Conv2D(64,(3,3),activation="relu", kernel_initializer = "he_uniform", padding = "same")
        self.bn4 = layers.BatchNormalization()
        self.pool2 = layers.MaxPooling2D((2,2))
        self.drop2 = layers.Dropout(0.3)

        self.conv5 = layers.Conv2D(128,(3,3),activation="relu", kernel_initializer = "he_uniform", padding = "same")
        self.flatten = layers.Flatten()

        self.fc1 = layers.Dense(128,activation="relu", kernel_initializer = "he_uniform")
        self.bn5 = layers.BatchNormalization()
        self.fc2 = layers.Dense(64,activation="relu", kernel_initializer = "he_uniform")
        self.bn6 = layers.BatchNormalization()
        self.fc3 = layers.Dense(64,activation="relu", kernel_initializer = "he_uniform")
        
        self.drop3 = layers.Dropout(0.3)
        self.fc4 = layers.Dense(24,activation="relu", kernel_initializer = "he_uniform")
        self.output_layer = layers.Dense(2, activation="softmax")

    def call(self, inputs, training=False):
        x = self.conv1(inputs)
        x = self.bn1(x, training = training)
        x = self.conv2(x)
        x = self.pool1(x)
        x = self.bn2(x, training = training)
        x = self.drop1(x, training = training)

        x = self.conv3(x)
        x = self.bn3(x, training = training)
        x = self.conv4(x)
        x = self.bn4(x, training = training)
        x = self.pool2(x)
        x = self.drop2(x, training = training)

        x = self.conv5(x)
        x = self.flatten(x)

        x = self.fc1(x)
        x = self.bn5(x, training = training)
        x = self.fc2(x)
        x = self.bn6(x, training = training)
        x = self.fc3(x)
        x = self.drop3(x, training = training)
        x = self.fc4(x)
        return self.output_layer(x)
    
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

model = CustomCNN()
model.build(input_shape=(None,50,50,3))
model.compile(Adam(learning_rate=0.0001), loss = "binary_crossentropy", metrics=['accuracy'])

early_stop = EarlyStopping(monitor ='val_loss', patience=5)

model.summary()

X_train = X_train.astype('float32')/255.0
X_test = X_test.astype('float32')/255.0

history = model.fit(X_train, Y_train, validation_data=(X_test,Y_test), epochs = 40, batch_size = 35)

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.xlabel('epoch')
plt.ylabel('accuracy')
plt.legend(['train','test'],loc='upper left')
plt.show()

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend(['train','test'],loc='upper left')
plt.show()

from sklearn.metrics import confusion_matrix


Y_pred = model.predict(X_test)
Y_pred_classes = np.argmax(Y_pred,axis=1)
Y_true = np.argmax(Y_test,axis=1)

conf = confusion_matrix(Y_true, Y_pred_classes)
f, ax = plt.subplots(figsize=(8,5))
sns.heatmap(conf,annot=True, linewidths=0.01, cmap="BuPu", linecolor="gray", fmt='.1f', ax=ax)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matric")
plt.show()