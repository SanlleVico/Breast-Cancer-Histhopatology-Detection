[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/-yXBc0Lt)
# Breast Cancer Histopathology Detection

This project implements CNN models (PyTorch and Keras) to classify breast cancer images from histopathology slides.
We aim to create various models that accurately classify these breast cancer images, and gain a deep understanding of our models and of our dataset by testing these models in different conditions, trying different datasets and making a thorough evaluation of every tool used.
## Dataset
Dataset Name: Breast Histopathology Images 
Source: Kaggle
[Kaggle - Breast Histopathology Images](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images)

Description:
Contains microscopic images of breast tissue
Each image is labeled to indicate whether it contains invasive ductal carcinoma (IDC) or not.


In addition to the main dataset for breast cancer detection, we worked with another dataset to experiment with pre-trained models such as ResNet.

The dataset is the well-known Hymenoptera (bees and ants), downloaded directly from PyTorch with this command:
```
url = 'https://download.pytorch.org/tutorial/hymenoptera_data.zip'
datasets.utils.download_and_extract_archive(url, './data')

```
## Code structure

Our repository is organized in the following way: 
```
├── main.py              # Main script to run training or evaluation
├── environment.yml      # File to create local environment for our project
├── model/               # Jupyter notebooks we used to test things quickly, like resnet or a different dataset
├── src/                 
│   ├── train.py         # From here we will import all code used in training
│   ├── models.py        # From here we will import all the models we used
│   ├── evaluate.py      # From here we will import all code in evaluation
│   ├── dataloader.py    # This file contains all functions used to load the data and preprocess the images
│   ├── transforms.py    # We call Random Erasing from this file
│   ├── utils.py         # Only contains a function to plot RandomErasing samples
├── tests/               # Tests to pass Github CI, ignore 
└── saved_models/        # Here we save the weights from our models after training
```
Anything that's not specified here is to be ignored

## Environment setup
Before running the code you have to create a local environment with conda and activate it. The provided [environment.yml] file has all the required dependencies. Run the following command: ``conda env create --file environment.yml `` to create a conda environment called "breast-cancer-env" with all the required dependencies and then activate it:
```
conda activate breast-cancer-env
```
## To run the code:

This project supports training and evaluating breast cancer detection models using either Keras or PyTorch frameworks. 
The PyTorch framework also allows to choose between two different CNN architectures: OurCNN (simpler) and CustomCNN (more complex). If you look at the models, you will see that for pytorch we use CustomCNNPytorch, which is almost the same as the CustomCNNKeras, and that is because we only implemented Random Erasing for Pytorch, and this way we can perform it on different architectures.

The main script accepts the following command line arguments:

--mode: Operation mode, either train or evaluate.

--framework: Framework to use, either keras or pytorch.

--model: (Only for PyTorch training) Which model to use. Options: ourcnn (default), customcnn.

--random_erasing: Optional flag to enable Random Erasing data augmentation during training.

Example usages: 
```
python main.py --mode train --framework keras

python main.py --mode train --framework pytorch --model ourcnn

python main.py --mode train --framework pytorch --model customcnn

python main.py --mode evaluate --framework keras



```
Random Erasing data augmentation enables a type of train that first calls the dataloader to "erase" a patch of the images before training, and is implemented for the pytorch model. To train and evaluate with Random Erasing: 
```
python main.py --mode train --framework pytorch --model customcnn --random_erasing

python main.py --mode evaluate --framework pytorch --model customcnn


python main.py --mode train --framework pytorch --model ourcnn --random_erasing

python main.py --mode evaluate --framework pytorch --model ourcnn


```
Once the training is finished the weights are stored in the saved_models folder, so evaluate should run correctly even without training first (as there are weights stored in that folder already).
If the model is trained using pytorch, the weights will be stored either on the ourcnn_model.pth or on the customcnn_model.pth depending on the NN used, regardless of the usage or not of the Random Erasing. This is because there are only 2 evaluation function for pytorch, one for each possible NN. Thus, if you train the CustomCNN without Random Erasing, and then want to evaluate the CustomCNN with Random Erasing, you should first retrain the model specifying --random-erasing, or else 
```
python main.py --mode evaluate --framework pytorch --model customcnn
```
would be evaluating the CustomCNN WITHOUT Random Erasing.


Warning: The environment we used does not install TensorRT nor the latest version of KaggleHub, so it's likely that when executing, you'll only see warnings in the terminal at first. It may seem like something isn't working, but it only takes a while to get going.
## Models
The CNN model was just the starting point: it has two convolutional layers with larger kernels, without batch normalization or dropout. It works with 50x50 images, but its simple architecture makes it less robust to overfitting.

OurCNN is a simple model with two convolutional blocks, including batch normalization and dropout to aid generalization. It is designed for 50x50 RGB inputs and produces one output for binary classification. It is fast and easy to train, making it pretty decent.


On the other hand, CustomCNNKeras is a much deeper and more complex model. It has five convolutional layers, several with batch normalization and dropout to improve generalization and prevent overfitting. Its fully connected layers are also larger and include regularization. The main difference is that the last layer uses softmax to return class probabilities, adapted to the typical way of working in Keras. This model offers more power for detecting complex patterns.

Finally,  CustomCNNPytorch is the Pytorch counterpart to CustomCNNKeras, with the same architecture and layers. It is designed to classify into two classes using logits, so it requires a specific loss function.
## Metrics 
```
Pytorch, No erasing, OurCNN:
Confusion matrix:
[[3382  304]
 [  94 3654]]
              precision    recall  f1-score   support

         0.0     0.9730    0.9175    0.9444      3686
         1.0     0.9232    0.9749    0.9484      3748

    accuracy                         0.9465      7434
   macro avg     0.9481    0.9462    0.9464      7434
weighted avg     0.9479    0.9465    0.9464      7434


Pytorch, Erasing, OurCNN:
Confusion matrix:
[[3547   81]
 [3805    1]]
              precision    recall  f1-score   support

         0.0     0.4825    0.9777    0.6461      3628
         1.0     0.0122    0.0003    0.0005      3806

    accuracy                         0.4773      7434
   macro avg     0.2473    0.4890    0.3233      7434
weighted avg     0.2417    0.4773    0.3156      7434


Keras:
Test loss: 0.16686242818832397
Test accuracy: 0.9595103859901428
Confusion matrix:
[[3594  180]
 [ 121 3539]]


              precision    recall  f1-score   support

           0     0.9674    0.9523    0.9598      3774
           1     0.9516    0.9669    0.9592      3660

    accuracy                         0.9595      7434
   macro avg     0.9595    0.9596    0.9595      7434
weighted avg     0.9596    0.9595    0.9595      7434


Pytorch, No erasing, CustomCNN:
Confusion matrix:
[[3658    0]
 [3776    0]]
              precision    recall  f1-score   support

         0.0     0.4978    1.0000    0.6648      3701
         1.0     0.0000    0.0000    0.0000      3733

    accuracy                         0.4978      7434
   macro avg     0.2489    0.5000    0.3324      7434
weighted avg     0.2479    0.4978    0.3309      7434


Pytorch, Erasing, CustomCNN:
Confusion matrix:
[[3658    0]
 [3776    0]]
              precision    recall  f1-score   support

         0.0     0.4921    1.0000    0.6596      3658
         1.0     0.0000    0.0000    0.0000      3776

    accuracy                         0.4921      7434
   macro avg     0.2460    0.5000    0.3298      7434
weighted avg     0.2421    0.4921    0.3246      7434

```
## Results

In this project, we tested several CNN-based models using different setups and libraries to detect breast cancer in histopathology images. Some models performed well, while others failed entirely—and understanding why helped us draw important conclusions.

Starting with our own CNN implemented in PyTorch without Random Erasing, the model performed strongly, achieving around 94.65% accuracy with balanced precision and recall. This setup seemed to strike the right balance: the model was complex enough to capture meaningful patterns, and training on clean data helped it focus on relevant features without being distracted by noise. It was stable and showed a solid grasp of the task.

However, when we enabled Random Erasing, performance collapsed. The model completely failed to recognize the positive class, with results close to random. We believe this is because Random Erasing, although helpful in natural image classification (where occlusion is common), is counterproductive in medical imaging. These images rely on small, precise features, erasing parts of them likely removed the very signals the model needed to detect cancer. Instead of learning to generalize, it was misled.

The Keras version of the same model performed slightly better, with an accuracy of around 95.95%. We think this improvement is due to Keras offering a more refined training pipeline. Small differences in data preprocessing, weight initialization, or optimizer configuration may have helped the model converge more effectively. Since the architecture was nearly the same, these implementation-level differences likely made the difference.

When we tested the Keras model on a completely different dataset (insects), performance dropped significantly, which was expected. The features learned from cancer histology do not transfer to insects. This confirmed how specialized these models become, and how poorly they generalize across domains without adaptation.

Finally, we fine-tuned a ResNet model and achieved the best overall results. This wasn’t surprising, as ResNet is a deep architecture with skip connections that help with gradient flow, and its pretraining on ImageNet gave it a strong foundation. Fine-tuning it on our medical data allowed it to combine general image understanding with task-specific adaptation, making it the most powerful model we tested.

Overall, we learned that not all data augmentations are helpful, especially in medical contexts, where seemingly small changes can erase critical features. Simpler models can perform well when trained carefully, but pre-trained architectures like ResNet still offer the best results when fine-tuned.

## Contributors
Victor Brao Ruiz 
1661501@uab.cat

David Sanllehi Vico
1709952@uab.cat

Enes Ovali
1761420@uab.cat

Neural Networks and Deep Learning
BSc Artificial Intelligence
UAB, 2025

