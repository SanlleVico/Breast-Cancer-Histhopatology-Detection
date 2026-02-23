import torch
from torch import nn
import torch.nn as nn
import torch.nn.functional as F
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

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

class CustomCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(CustomCNN, self).__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.bn2 = nn.BatchNorm2d(32)
        self.drop1 = nn.Dropout(0.3)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.drop2 = nn.Dropout(0.3)

        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)

        # Assuming input size is 50x50
        self.flattened_size = 128 * 12 * 12  # After two poolings: 50 -> 25 -> 12

        self.fc1 = nn.Linear(self.flattened_size, 128)
        self.bn5 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.bn6 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, 64)
        self.drop3 = nn.Dropout(0.3)
        self.fc4 = nn.Linear(64, 24)
        self.output_layer = nn.Linear(24, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.conv2(x)
        x = self.pool1(x)
        x = self.bn2(x)
        x = self.drop1(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.drop2(x)

        x = F.relu(self.conv5(x))
        x = torch.flatten(x, 1)

        x = F.relu(self.bn5(self.fc1(x)))
        x = F.relu(self.bn6(self.fc2(x)))
        x = F.relu(self.fc3(x))
        x = self.drop3(x)
        x = F.relu(self.fc4(x))
        x = self.output_layer(x)  # For BCEWithLogitsLoss, no softmax/sigmoid
        return x

"""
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
        """