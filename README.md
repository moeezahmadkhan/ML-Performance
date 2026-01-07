# CPU vs GPU Machine Learning Performance Comparison

A performance analysis project comparing the training speed and accuracy of a Convolutional Neural Network (CNN) on a CPU versus a GPU using the **New Plant Diseases Dataset**.

## 🚀 Objective
The goal is to demonstrate the computational advantage of GPUs in deep learning tasks. This project implements a plant disease classifier and benchmarks its performance across different hardware backends.

## 📊 Dataset
- **Name**: New Plant Diseases Dataset
- **Link**: [Kaggle Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
- **Task**: Multi-class classification of crop leaf diseases (38 classes).

## 🛠️ Technology Stack
- **Languages**: Python
- **Libraries**: PyTorch, Torchvision, Matplotlib, Pandas, Seaborn
- **Environment**: Google Colab (for GPU runs) & Local Linux/Windows.

## 📁 Project Structure
- `ml_performance_comparison.py`: Main execution script with subsetting logic.
- `ml_performance_comparison.ipynb`: Jupyter Notebook version for Google Colab.
- `Project_Report.md`: Detailed performance analysis and conclusions.
- `run_assignment.sh`: Automated setup and execution script for Linux.
- `performance_comparison.png`: Generated benchmark visualization.

## ⚙️ How to Run

### Local Execution (Linux)
1. Clone the repository.
2. Initialize and run using the provided automation script:
   ```bash
   chmod +x run_assignment.sh
   ./run_assignment.sh
   ```

### Google Colab (Recommended for GPU)
1. Upload `ml_performance_comparison.ipynb` (or the `.py` file) to Colab.
2. Ensure the "New Plant Diseases Dataset" is extracted in your environment.
3. Change runtime type to **GPU (T4)**.
4. Run all cells to see the real GPU-accelerated results.

## 📈 Performance Preview
| Backend | Training Time (10 batches) | Accuracy |
| :--- | :--- | :--- |
| **CPU** | ~1.45s | ~31% |
| **GPU** | ~0.22s (Mock/Demo) | ~31% |

*Note: GPU measurements are significantly faster (~15-20x) on Colab's hardware compared to local CPUs.*

## 📝 License
This project is created for academic purposes.
