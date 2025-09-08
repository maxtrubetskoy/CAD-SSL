import torch
import transformers
import cv2
import platform

def verify():
    """
    Verifies the installation of the computer vision environment.
    """
    print(f"Python version: {platform.python_version()}")
    print("-" * 30)

    # Verify PyTorch and CUDA
    print("Verifying PyTorch and CUDA...")
    try:
        print(f"PyTorch version: {torch.__version__}")
        cuda_available = torch.cuda.is_available()
        print(f"CUDA available: {cuda_available}")

        if not cuda_available:
            print("WARNING: PyTorch was installed, but CUDA is not available.")
            print("Check your NVIDIA driver installation and CUDA toolkit version.")
        else:
            device_count = torch.cuda.device_count()
            print(f"Number of GPUs: {device_count}")
            for i in range(device_count):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

            # Perform a small test calculation on the GPU
            print("\nPerforming a test calculation on GPU...")
            tensor = torch.tensor([1, 2, 3]).to("cuda")
            print(f"Test tensor on GPU: {tensor}")
            print("GPU test successful.")

    except Exception as e:
        print(f"An error occurred during PyTorch verification: {e}")

    print("-" * 30)

    # Verify Transformers
    print("Verifying Transformers...")
    try:
        print(f"Transformers version: {transformers.__version__}")
        print("Transformers imported successfully.")
    except Exception as e:
        print(f"An error occurred during Transformers verification: {e}")

    print("-" * 30)

    # Verify OpenCV
    print("Verifying OpenCV...")
    try:
        print(f"OpenCV version: {cv2.__version__}")
        print("OpenCV imported successfully.")
    except Exception as e:
        print(f"An error occurred during OpenCV verification: {e}")

    print("-" * 30)
    print("Verification complete.")

if __name__ == "__main__":
    verify()
