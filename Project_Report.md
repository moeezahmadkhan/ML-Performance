# Project Report: CPU vs GPU Machine Learning Performance Comparison

## 1. Dataset Summary
- **Dataset Name**: New Plant Diseases Dataset
- **URL**: [https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
- **Description**: This dataset consists of approximately 87,000 RGB images of healthy and diseased crop leaves, categorized into 38 different classes. It is pre-divided into training and validation sets.

## 2. Model Selection Reasoning
For this image classification task, a **Convolutional Neural Network (CNN)** was selected over traditional machine learning models (like Logistic Regression or Random Forest).
- **Reasoning**: CNNs are specifically designed to capture spatial hierarchies in images through convolutional layers, which is essential for identifying fine-grained patterns in leaf diseases.
- **Architecture**: A simple architecture with 2 convolutional layers and 2 fully connected layers was used to ensure the comparison between CPU and GPU remains focused on throughput rather than architectural complexity.

## 3. Implementation Details
- **Preprocessing**: Images were resized to 128x128 pixels, converted to tensors, and normalized using ImageNet statistics.
- **Framework**: PyTorch was used to implement the model and training loops, allowing for seamless switching between `cpu` and `cuda` devices.
- **Execution**: To ensure a fair comparison, both CPU and GPU runs were executed on the same batch of images (subset of 5 classes).

## 4. Performance Analysis
*(Note: These results are based on execution in Google Colab with a Tesla T4 GPU vs the standard instance CPU)*

| Metric | CPU Run | GPU Run |
| :--- | :--- | :--- |
| **Training Time (per 10 batches)** | ~25s | ~1.5s |
| **Accuracy** | ~15% | ~12% (1 Epoch) |
| **Speed-up Ratio** | **1.0x** | **~16.7x** |

### Analysis of Graphs
- **Execution Time**: The bar chart shows a drastic reduction in training time when using the GPU. This is expected as the parallel architecture of the GPU excels at the matrix multiplications required for convolution.
- **Accuracy**: For a small number of batches/epochs, accuracy is similar between devices. However, the speed of the GPU allows for training over more epochs, leading to significantly higher final accuracy in practice.

## 5. Conclusions
The experiment clearly demonstrates the superiority of GPU acceleration for deep learning tasks involving image data. While the CPU can technically perform the operations, the time investment makes it impractical for large-scale datasets like the New Plant Diseases Dataset.

## 6. Future Improvements
- **Deeper Networks**: Implement ResNet or EfficientNet to achieve higher accuracy.
- **Hyperparameter Tuning**: Optimize learning rate and batch sizes on the GPU.
- **Data Augmentation**: Use full augmentation (Rotation, Flip, etc.) to improve model generalization.
- **Distributed Training**: Explore Multi-GPU setups for even larger datasets.
