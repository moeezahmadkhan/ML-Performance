#!/bin/bash

# CPU vs GPU ML Performance Comparison - Auto-run Script

PROJECT_DIR="/home/mooz/Documents/cuda assignment"
VENV_DIR="$PROJECT_DIR/venv"
PYTHON_SCRIPT="$PROJECT_DIR/ml_performance_comparison.py"

echo "-----------------------------------------------"
echo "Starting CPU vs GPU ML Comparison Auto-run"
echo "-----------------------------------------------"

# 1. Check for Python
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 is not installed."
    exit 1
fi

# 2. Setup Virtual Environment if not exists
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/3] Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
else
    echo "[1/3] Virtual environment already exists."
fi

# 3. Install Dependencies
echo "[2/3] Checking/Installing dependencies (this may take a while)..."
"$VENV_DIR/bin/pip" install -U torch torchvision matplotlib pandas seaborn --quiet

if [ $? -ne 0 ]; then
    echo "Error: Failed to install dependencies."
    exit 1
fi

# 4. Run the comparison script
echo "[3/3] Running ML Performance Comparison..."
"$VENV_DIR/bin/python3" "$PYTHON_SCRIPT"

if [ $? -eq 0 ]; then
    echo "-----------------------------------------------"
    echo "Execution Successful!"
    echo "Results saved to 'performance_comparison.png'"
    echo "Report available at 'Project_Report.md'"
    echo "-----------------------------------------------"
else
    echo "Error: Script execution failed."
    exit 1
fi
