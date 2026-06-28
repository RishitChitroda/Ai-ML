import torch
import numpy as np

print(f"PyTorch Version: {torch.__version__}")

# -------------------- Scalar, Vector & Matrix --------------------

scalar = torch.tensor(7)
print("\nScalar:")
print(scalar)
print("Shape:", scalar.shape)
print("Dimensions:", scalar.ndim)

vector = torch.tensor([1, 2, 3])
print("\nVector:")
print(vector)
print("Shape:", vector.shape)
print("Dimensions:", vector.ndim)

matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
print("\nMatrix:")
print(matrix)
print("Shape:", matrix.shape)
print("Dimensions:", matrix.ndim)

# -------------------- Tensor Creation --------------------

random_tensor = torch.rand(3, 4)
print("\nRandom Tensor:")
print(random_tensor)

random_image = torch.rand(size=(224, 224, 3))
print("\nRandom Image Tensor Shape:")
print(random_image.shape)

zeros = torch.zeros(3, 4)
print("\nZeros Tensor:")
print(zeros)

ones = torch.ones(3, 4)
print("\nOnes Tensor:")
print(ones)

tensor_range = torch.arange(0, 10)
print("\nRange Tensor:")
print(tensor_range)

tensor_step = torch.arange(0, 100, 10)
print("\nRange with Step:")
print(tensor_step)

zeros_like = torch.zeros_like(tensor_range)
print("\nZeros Like:")
print(zeros_like)

identity = torch.eye(3)
print("\nIdentity Matrix:")
print(identity)

# -------------------- Tensor Datatypes --------------------

float_tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)

print("\nFloat Tensor:")
print(float_tensor)
print(float_tensor.dtype)

int_tensor = float_tensor.type(torch.int64)
print("\nConverted to Integer:")
print(int_tensor)
print(int_tensor.dtype)

# -------------------- Tensor Operations --------------------

tensor = torch.tensor([
    [2, 5, 3],
    [4, 1, 6],
    [6, 7, 8]
])

print("\nOriginal Tensor:")
print(tensor)

print("\nAddition:")
print(tensor + 10)

print("\nSubtraction:")
print(tensor - 10)

print("\nMultiplication:")
print(tensor * 10)

print("\nDivision:")
print(tensor / 10)

print("\nElement-wise Multiplication:")
print(tensor * tensor)

# -------------------- Matrix Multiplication --------------------

print("\nMatrix Multiplication:")
print(torch.matmul(tensor, tensor))

print("\nMatrix Multiplication with Transpose:")
print(torch.matmul(tensor, tensor.T))

# -------------------- Statistics --------------------

print("\nMinimum:", tensor.min())
print("Maximum:", tensor.max())
print("Mean:", tensor.float().mean())
print("Sum:", tensor.sum())

print("Argmin:", tensor.argmin())
print("Argmax:", tensor.argmax())

# -------------------- Indexing & Slicing --------------------

print("\nFirst Row:")
print(tensor[0])

print("\nSpecific Element:")
print(tensor[0, 1])

print("\nSecond Column:")
print(tensor[:, 1])

print("\nFirst Two Rows:")
print(tensor[:2])

# -------------------- Reshaping --------------------

reshape_tensor = torch.arange(1, 13)

print("\nOriginal Shape:")
print(reshape_tensor.shape)

reshaped = reshape_tensor.reshape(3, 4)

print("\nReshaped:")
print(reshaped)

view_tensor = reshaped.view(2, 6)

print("\nViewed:")
print(view_tensor)

# -------------------- Squeeze & Unsqueeze --------------------

image = torch.rand(1, 3, 224, 224)

print("\nOriginal Shape:")
print(image.shape)

squeezed = image.squeeze()

print("After Squeeze:")
print(squeezed.shape)

unsqueezed = squeezed.unsqueeze(0)

print("After Unsqueeze:")
print(unsqueezed.shape)

# -------------------- Permute --------------------

image = torch.rand(224, 224, 3)

print("\nBefore Permute:")
print(image.shape)

permuted = image.permute(2, 0, 1)

print("After Permute:")
print(permuted.shape)

# -------------------- Comparison --------------------

print("\nEqual to 5:")
print(tensor == 5)

print("\nGreater than 5:")
print(tensor > 5)

print("\nLess than 5:")
print(tensor < 5)

# -------------------- Boolean Indexing --------------------

print("\nValues Greater Than 5:")
print(tensor[tensor > 5])

# -------------------- torch.where --------------------

print("\nUsing torch.where():")
print(torch.where(tensor > 5, 1, 0))

# -------------------- NumPy Interoperability --------------------

numpy_array = np.arange(6)

torch_tensor = torch.from_numpy(numpy_array)

print("\nNumPy to Tensor:")
print(torch_tensor)

print("\nTensor to NumPy:")
print(torch_tensor.numpy())

# -------------------- Reproducibility --------------------

torch.manual_seed(42)
tensor1 = torch.rand(3, 3)

torch.manual_seed(42)
tensor2 = torch.rand(3, 3)

print("\nRandom Tensor 1:")
print(tensor1)

print("\nRandom Tensor 2:")
print(tensor2)

print("\nAre Both Equal?")
print(torch.equal(tensor1, tensor2))

# -------------------- Device --------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("\nCurrent Device:")
print(device)

print("\nTensor on Device:")
print(tensor.to(device))