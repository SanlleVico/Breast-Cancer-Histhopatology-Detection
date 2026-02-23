import matplotlib.pyplot as plt
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from src.models import CustomCNNKeras, CustomCNNPytorch
from src.models import OurCNN
from src.dataloader import load_dataset, preprocess_images, create_dataloaders, dataloader
import time
from src.utils import plot_random_erasing_samples

def train_keras_model():
    df = load_dataset()
    X, y = preprocess_images(df)

    # Line not needed:
    # (X_train, Y_train), (X_test, Y_test) = None, None

    from sklearn.model_selection import train_test_split
    from tensorflow.keras.utils import to_categorical

    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.3)
    Y_train = to_categorical(Y_train, num_classes=2)
    Y_test = to_categorical(Y_test, num_classes=2)

    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0

    model = CustomCNNKeras()
    model.build(input_shape=(None, 50, 50, 3))
    model.compile(Adam(learning_rate=0.0001), loss="binary_crossentropy", metrics=['accuracy'])

    #use if you want to apply early stopping
    early_stop = EarlyStopping(monitor='val_loss', patience=40)

    history = model.fit(X_train, Y_train, validation_data=(X_test, Y_test), epochs=40, batch_size=35, callbacks=[early_stop])
    model.save_weights("saved_models/modelo.keras")
    print("Training finished, saved in saved_models/modelo.keras")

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



def train_pytorch_model(use_random_erasing=False):
    print("Pytorch model train")
    print(f"Random Erasing: {use_random_erasing}")
    df = load_dataset()
    X, y = preprocess_images(df)
    train_loader, val_loader, train_dataset = create_dataloaders(X, y, use_random_erasing=use_random_erasing)

    if use_random_erasing:
        plot_random_erasing_samples(train_dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OurCNN(n_feature=3, output_size=1).to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    num_epochs = 40

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.squeeze(), labels.squeeze())
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {train_loss/len(train_loader)}")

    # Guardar pesos
    torch.save(model.state_dict(), "saved_models/ourcnn_model.pth")
    print("Training finished, saved in saved_models/ourcnn_model.pth")

def train_pytorch_model2(use_random_erasing=False):
    print("Pytorch model train with CustomCNN")
    print(f"Random Erasing: {use_random_erasing}")
    df = load_dataset()
    X, y = preprocess_images(df)
    train_loader, val_loader, train_dataset = create_dataloaders(X, y, use_random_erasing=use_random_erasing)

    if use_random_erasing:
        plot_random_erasing_samples(train_dataset)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CustomCNNPytorch(num_classes=1).to(device) 
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    num_epochs = 40

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).float().squeeze(1)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)  
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {train_loss/len(train_loader)}")

    torch.save(model.state_dict(), "saved_models/customcnn_model.pth")
    print("Training finished, saved in saved_models/customcnn_model.pth")