# run_training.sh
#!/bin/bash

# Script chạy toàn bộ quá trình huấn luyện

echo "========================================"
echo "CV-JD MATCHING PROJECT - TRAINING SCRIPT"
echo "========================================"

# Kiểm tra dependencies
echo -e "\n1. Checking dependencies..."
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"

# Kiểm tra dữ liệu
echo -e "\n2. Checking data..."
if [ ! -f "data/processed/csv/cv_processed.csv" ]; then
    echo "Data not processed! Running preprocessing..."
    python src/scripts/preprocess_data.py
else
    echo "Data already processed."
fi

# Huấn luyện NER model
echo -e "\n3. Training NER model..."
python src/scripts/train_ner.py \
    --epochs 10 \
    --batch_size 16 \
    --save_dir models/ner

# Huấn luyện Matching model
echo -e "\n4. Training Matching model..."
python src/scripts/train_matching.py \
    --epochs 15 \
    --batch_size 8 \
    --save_dir models/matching

# Đánh giá kết quả
echo -e "\n5. Evaluating models..."
if [ -f "models/ner/best_model.pth" ]; then
    echo "NER model trained successfully!"
fi

if [ -f "models/matching/best_model.pth" ]; then
    echo "Matching model trained successfully!"
    
    # Chạy demo inference
    echo -e "\n6. Running demo inference..."
    python src/scripts/inference.py --demo
fi

echo -e "\n========================================"
echo "TRAINING COMPLETED SUCCESSFULLY!"
echo "========================================"
echo -e "\nNext steps:"
echo "1. Check logs in: logs/"
echo "2. Models saved in: models/"
echo "3. Run inference: python src/scripts/inference.py --cv <cv_file> --jd <jd_file>"
echo "4. Deploy API: python src/api/app.py"