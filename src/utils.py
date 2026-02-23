#Import all the necessary libraries
import torch
import torch.nn.functional as F
from model.models import OurCNN, CNN, CustomCNN
import matplotlib.pyplot as plt
import numpy as np
#Import other files
from src import dataloader

def plot_random_erasing_samples(dataset, n=10):
    plt.figure(figsize=(16, 6))
    for i in range(n):
        plt.subplot(2, 5, i + 1)
        idx = np.random.randint(0, len(dataset))
        image_tensor, label = dataset[idx]

        image = image_tensor.numpy().transpose(1, 2, 0)

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = std * image + mean
        image = np.clip(image, 0, 1)

        plt.imshow(image)
        plt.axis('off')
    plt.show()
