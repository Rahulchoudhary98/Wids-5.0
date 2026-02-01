# Wids-5.0  submission
This repository contains my hands-on learning and implementation of PyTorch and neural networks as part of the WIDS 5.0 program.
It focuses on building a strong conceptual and practical foundation in deep learning, starting from tensor operations and progressing to training neural networks using backpropagation.
# PyTorch Tensors
Basics of tensors are here

```
import torch
```
# Creating tensors
```
scalar = torch.tensor(1)
vector = torch.tensor([2, 3, 4])
matrix = torch.tensor([[5, 6], [7, 8]])
```
Scalar → 0D tensor (single number)  
Vector → 1D tensor  
Matrix → 2D tensor  
```
print("Scalar:", scalar)
print("Vector:", vector)
print("Matrix:", matrix)
```
# Tensor properties
```
print("Shape of vector:", vector.shape)
print("Datatype:", vector.dtype)

```
shape → tells dimensions of vector  
dtype → tells data type (int64, float32, etc.)
# Tensor Attributes
```
import torch

x = torch.randn(3, 4)

print("Tensor:", x)
print("Shape:", x.shape)
print("Dimensions:", x.ndim)
print("Data type:", x.dtype)
```
random number  
shape → size in each dimension  
ndim → number of dimensions  
dtype → float32 / float64 

# Tensor Initialization
```
import torch

# Zeros
a = torch.zeros(3, 3)

# Ones
b = torch.ones(2, 4)

# Random values (normal distribution)
c = torch.randn(3, 3)

# Random values (uniform distribution)
d = torch.rand(3,3)
```
# Tensor Operations
```
import torch

x = torch.tensor([1, 2, 3], dtype=torch.float32)
y = torch.tensor([4, 5, 6], dtype=torch.float32)

print(x + y)  # Addition
print(x - y)  # Subtraction
print(x * y)  # Element-wise multiplication
print(x / y)  # Element-wise division
```
# Dot Product
```
import torch

x = torch.tensor([1, 2, 3], dtype=torch.float32)
y = torch.tensor([4, 5, 6], dtype=torch.float32)


dot = torch.dot(x, y)
print(dot)
```
# Reshaping and View
```
import torch

x = torch.arange(1, 7)

x_reshaped = x.view(2, 3)
print(x_reshaped)
```
# NumPy ↔ PyTorch Bridge
```
import torch
import numpy as np

# NumPy array
np_array = np.array([1, 2, 3])

# Convert NumPy → Tensor
torch_tensor = torch.from_numpy(np_array)

print(torch_tensor)
```
output 
```
tensor([1, 2, 3])
```
Tensor → NumPy
```
tensor = torch.tensor([4, 5, 6])

np_from_tensor = tensor.numpy()
print(np_from_tensor)
```
output
```
array([4, 5, 6])
```
They share memory  
Changing one changes the other
```
np_array[0] = 100
print(torch_tensor)
```
output
```
tensor([100,   2,   3])
```
# Kaggle contest practice(MNIST Digit Classification using KNN)
 I have implemented a k-Nearest Neighbors (KNN) classifier for handwritten digit recognition as part of a Kaggle MNIST competition. The approach is based on the idea that visually similar images should have similar labels, using distance-based similarity instead of trained model parameters.

 
 Given:

60,000 MNIST training images (each flattened to 784 features)and
10,000 MNIST test images

Task:

For each test image:
Compute distances to all training images.
Identify the nearest (or top-k) neighbors.
Predict the digit using nearest-neighbor or majority voting.

Constraints:

No training phase.
No learned parameters.
Implementation
Represented images as 784-dimensional vectors.
Computed distances between test and training samples.
Implemented KNN inference using nearest-neighbor logic.
Generated predictions for the Kaggle test set.
```
import numpy as np
import pandas as pd

train = pd.read_csv("/kaggle/input/wi-ds-dl-competition-1/train.csv")
test  = pd.read_csv("/kaggle/input/wi-ds-dl-competition-1/test.csv")

X_train = train.iloc[:, 1:].values
y_train = train.iloc[:, 0].values

X_test = test.values

X_train = X_train / 255.0
X_test = X_test / 255.0
batch_size = 500
predictions = []

for start in range(0, X_test\.shape[0], batch_size):
    end = start + batch_size
    X_batch = X_test[start:end]

    dists = (
        np.sum(X_batch**2, axis=1).reshape(-1, 1)
        + np.sum(X_train**2, axis=1)
        - 2 * np.dot(X_batch, X_train.T)
    )

    nearest = np.argmin(dists, axis=1)
    predictions.extend(y_train[nearest])
submission = pd.DataFrame({
    "ImageId": np.arange(1, len(predictions) + 1),
    "Label": predictions
})

submission.to_csv("submission.csv", index=False)
```
# Implementing a CNN with PyTorch
Our goal is to build a model to classify digits in images. To train and test our model, we will use the famous MNIST dataset, a collection of 70,000 grayscale, 28x28 images with handwritten digits.
```
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


import torch
from torch import optim
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# !pip install torchvision
import torchvision

import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms

# !pip install torchmetrics
import torchmetrics
```
# Loading and preprocessing the dataset
 First, we will download and convert the MNIST dataset into a tensor, the core data structure in PyTorch, similar to NumPy arrays but with GPU acceleration capabilities.

Then, we'll also use DataLoader to handle batching and shuffling both the train and test datasets. A PyTorch DataLoader can be created from a Dataset to load data, split it into batches, and perform transformations on the data if desired. Then, it yields a data sample ready for training. In the code below, we load the data and save it in DataLoaders with a batch size of 60 images:
```
batch_size = 60

train_dataset = datasets.MNIST(root="dataset/", download=True, train=True, transform=transforms.ToTensor())

train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

test_dataset = datasets.MNIST(root="dataset/", download=True, train=False, transform=transforms.ToTensor())

test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=True)
```
the train dataset could be further split into two partitions of train and validation. Validation is a technique used in deep learning to evaluate model performance during training. It helps detect potential overfitting and underfitting of our models, and it’s particularly helpful to optimize hyperparameters
```
def imshow(img):
   npimg = img.numpy()
   plt.imshow(np.transpose(npimg, (1, 2, 0)))
   plt.show()

# get some random training images
dataiter = iter(dataloader_train)
images, labels = next(dataiter)
labels
# show images
imshow(torchvision.utils.make_grid(images))
```
# Defining the CNN architecture
we create a class called CNN, which inherits the properties of nn.Module class. The CNN class will be the blueprint of a CNN with two convolutional layers, followed by a fully connected layer. 

In PyTorch, we use nn.Conv2d to define a convolutional layer. We pass it the number of input and output feature maps. We also set some of the parameters for the convolutional layer to work, including the kernel or filter size and padding. 

Next, we add a max pooling layer with nn.MaxPool2d. ​​In it, we slide a non-overlapping window over the output of the previous convolutional layer. At each position, we select the maximum value from the window to pass forward. This operation reduces the spatial dimensions of the feature maps, reducing the number of parameters and computational complexity in the network. Finally, we add a fully connected linear layer. 

The forward() function defines how the different layers are connected, adding several ReLU activation functions after each convolutional layer
```
class CNN(nn.Module):
   def __init__(self, in_channels, num_classes):

       """
       Building blocks of convolutional neural network.

       Parameters:
           * in_channels: Number of channels in the input image (for grayscale images, 1)
           * num_classes: Number of classes to predict. In our problem, 10 (i.e digits from  0 to 9).
       """
       super(CNN, self).__init__()

       # 1st convolutional layer
       self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=8, kernel_size=3, padding=1)
       # Max pooling layer
       self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
       # 2nd convolutional layer
       self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
       # Fully connected layer
       self.fc1 = nn.Linear(16 * 7 * 7, num_classes)

   def forward(self, x):
       """
       Define the forward pass of the neural network.

       Parameters:
           x: Input tensor.

       Returns:
           torch.Tensor
               The output tensor after passing through the network.
       """
       x = F.relu(self.conv1(x))  # Apply first convolution and ReLU activation
       x = self.pool(x)           # Apply max pooling
       x = F.relu(self.conv2(x))  # Apply second convolution and ReLU activation
       x = self.pool(x)           # Apply max pooling
       x = x.reshape(x.shape[0], -1)  # Flatten the tensor
       x = self.fc1(x)            # Apply fully connected layer
       return x
       x = x.reshape(x.shape[0], -1)  # Flatten the tensor
       x = self.fc1(x)            # Apply fully connected layer
       return x
```
once we have defined the CNN class, we can create our model and move it to the device where it will be trained and run. 

Neural networks, including CNNs, show better performance when running on GPUs, but that may be the case on your computer. Therefore, we will run the model on a GPU only when available; otherwise, we will use a regular CPU.
```
device = "cuda" if torch.cuda.is_available() else "cpu"

model = CNN(in_channels=1, num_classes=10).to(device)
print(model)
>>> CNN(
  (conv1): Conv2d(1, 8, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (pool): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (conv2): Conv2d(8, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (fc1): Linear(in_features=784, out_features=10, bias=True)
)
```
# Training the CNN model
Now that we have our model, it’s time to train it. To do so, we first will need to determine how we will measure the performance of the model. Since we are dealing with a multi-class classification problem, we will use the cross-entropy loss function, available in PyTorch as nn.CrossEntropyLoss. We will also use Adam optimizer, one of the most popular optimization algorithms. 
```
# Define the loss function
criterion = nn.CrossEntropyLoss()

# Define the optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)
num_epochs=10
for epoch in range(num_epochs):
 # Iterate over training batches
   print(f"Epoch [{epoch + 1}/{num_epochs}]")

   for batch_index, (data, targets) in enumerate(tqdm(dataloader_train)):
       data = data.to(device)
       targets = targets.to(device)
       scores = model(data)
       loss = criterion(scores, targets)
       optimizer.zero_grad()
       loss.backward()
       optimizer.step()
```
# Evaluating the model
Once the model is trained, we can evaluate its performance on the test dataset. We will use accuracy, a popular metric for classification problems. Accuracy measures the proportion of correctly classified cases from the total number of objects in the dataset. It’s calculated by dividing the number of correct predictions by the total number of predictions made by the model. 

```
# Set up of multiclass accuracy metric
acc = Accuracy(task="multiclass",num_classes=10)

# Iterate over the dataset batches
model.eval()
with torch.no_grad():
   for images, labels in dataloader_test:
       # Get predicted probabilities for test data batch
       outputs = model(images)
       _, preds = torch.max(outputs, 1)
       acc(preds, labels)
       precision(preds, labels)
       recall(preds, labels)

#Compute total test accuracy
test_accuracy = acc.compute()
print(f"Test accuracy: {test_accuracy}")

>>> Test accuracy: 0.9857000112533569
```
# Improving the Model Performance
Model accuracy can be improved through a combination of better data, smarter training, and optimized model design. Applying appropriate data augmentation increases dataset diversity and helps reduce overfitting, while normalization ensures stable learning. Choosing a stronger architecture or using transfer learning with pre-trained models can significantly boost performance, especially with limited data. Fine-tuning hyperparameters such as learning rate, batch size, and optimizer, along with techniques like learning rate scheduling, dropout, and weight decay, further enhances generalization. Finally, ensuring correct labels, sufficient training time, and proper evaluation settings is essential for achieving the best possible accuracy

















