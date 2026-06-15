import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# PyTorch version
print(torch.__version__)

# Scalar Tensor
scalar = torch.tensor(7)
print("Scalar:", scalar)

# Vector Tensor
vector = torch.tensor([1, 2, 3])

print("\nVector:")
print(vector)
print("Dimensions:", vector.ndim)
print("Shape:", vector.shape)

# Matrix Tensor
matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print("\nMatrix:")
print(matrix)
print("Dimensions:", matrix.ndim)
print("Shape:", matrix.shape)

# Random Tensor
random_tensor = torch.rand(3, 4)

print("\nRandom Tensor:")
print(random_tensor)
print("Shape:", random_tensor.shape)

# Random Image Tensor
random_image = torch.rand(size=(224, 224, 3))

print("\nRandom Image Tensor:")
print("Shape:", random_image.shape)
print("Dimensions:", random_image.ndim)