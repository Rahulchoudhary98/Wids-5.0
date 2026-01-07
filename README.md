# Wids-5.0 midterm submission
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

















