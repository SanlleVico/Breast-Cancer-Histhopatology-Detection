import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix

import torch
from torch.utils.data import DataLoader
from src.models import OurCNN, CNN, CustomCNNKeras, CustomCNNPytorch
from src.dataloader import load_dataset, preprocess_images, create_dataloaders, dataloader
#from src.train import train_model

import torch.optim as optim
from torch import nn
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt


def evaluate_pytorch_model():
    # Preparar los datos
    df = load_dataset()
    X, y = preprocess_images(df)

    # Obtener los dataloaders con datos separados (usando solo val_loader aquí)
    _, test_loader, _ = create_dataloaders(X, y)

    # Modelo
    model = OurCNN(n_feature=3, output_size=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Cargar pesos
    model.load_state_dict(torch.load("saved_models/ourcnn_model.pth", weights_only= True))
    
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).float()

            outputs = model(inputs).squeeze()
            preds = torch.sigmoid(outputs) > 0.5

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print(confusion_matrix(all_labels, all_preds))
    print(classification_report(all_labels, all_preds, digits=4))

def evaluate_pytorch_model_customcnn():
    df = load_dataset()
    X, y = preprocess_images(df)
    _, test_loader, _ = create_dataloaders(X, y)

    model = CustomCNNPytorch(num_classes=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    model.load_state_dict(torch.load("saved_models/customcnn_model.pth"))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).float()
            outputs = model(inputs)
            probs = torch.sigmoid(outputs)  # uses sigmoid for binary
            preds = (probs > 0.5).long()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print(confusion_matrix(all_labels, all_preds))
    print(classification_report(all_labels, all_preds, digits=4))


def evaluate_keras_model():
    df = load_dataset()
    X, y = preprocess_images(df)

    from sklearn.model_selection import train_test_split
    from tensorflow.keras.utils import to_categorical
    import numpy as np

    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3)
    Y_test_cat = to_categorical(Y_test, num_classes=2)
    X_test = X_test.astype('float32') / 255.0

    model = CustomCNNKeras()
    model.build(input_shape=(None, 50, 50, 3))
    model.compile(optimizer=Adam(learning_rate=0.0001), loss="binary_crossentropy", metrics=["accuracy"])

    # Cargar pesos entrenados
    model.load_weights("saved_models/modelo.keras")

    # Evaluación básica
    score = model.evaluate(X_test, Y_test_cat)
    print(f"Test loss: {score[0]}")
    print(f"Test accuracy: {score[1]}")

    # Predicciones detalladas
    y_pred_probs = model.predict(X_test)
    y_pred = (y_pred_probs[:,1] > 0.5).astype(int)  # usamos clase 1
    print(confusion_matrix(Y_test, y_pred))
    print(classification_report(Y_test, y_pred, digits=4))
