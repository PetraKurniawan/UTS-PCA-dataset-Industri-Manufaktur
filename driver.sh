#!/bin/bash

echo "=== START PROJECT PCA MANUFAKTUR ==="

echo "[1] Preprocessing..."
spark-submit preprocess.py

echo "[2] PCA..."
spark-submit pca.py

echo "[3] Visualisasi..."
spark-submit visualize.py

echo "=== SELESAI ==="
