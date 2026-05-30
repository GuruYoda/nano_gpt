import torch
print(torch.cuda.is_available())

# 1. Check if CUDA (GPU support) is available
gpu_available = torch.cuda.is_available()
print(f"GPU Available: {gpu_available}")

# 2. Get the number of available GPUs
gpu_count = torch.cuda.device_count()
print(f"Number of GPUs: {gpu_count}")

# 3. Print the name of each available GPU
if gpu_available:
    for i in range(gpu_count):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Print the current active GPU index
    print(f"Current GPU Index: {torch.cuda.current_device()}")


# 1. Check if GPU (CUDA) is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Create massive matrices (Tensors) for intensive computation
size = (5000, 5000)
matrix_a = torch.randn(size)
matrix_b = torch.randn(size)

# 3. Move Tensors explicitly to the GPU
matrix_a = matrix_a.to(device)
matrix_b = matrix_b.to(device)

# 4. Intensive GPU Task (Matrix Multiplication)
# Computation happens entirely on the GPU
result = torch.matmul(matrix_a, matrix_b)

# 5. Move results back to CPU (if needed for printing/saving)
result = result.to("cpu")
print("Calculation complete!")