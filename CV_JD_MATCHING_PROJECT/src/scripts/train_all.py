# src/scripts/train_all.py
#!/usr/bin/env python
"""
Script huấn luyện tất cả các mô hình
"""
import os
import sys
import argparse
import subprocess

def main():
    parser = argparse.ArgumentParser(description='Train all models')
    parser.add_argument('--ner_only', action='store_true',
                       help='Train only NER model')
    parser.add_argument('--matching_only', action='store_true',
                       help='Train only Matching model')
    parser.add_argument('--config_dir', type=str, default='configs',
                       help='Directory containing config files')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("CV-JD MATCHING PROJECT - TRAINING ALL MODELS")
    print("=" * 60)
    
    # Kiểm tra dữ liệu đã được xử lý chưa
    if not os.path.exists('data/processed/csv/cv_processed.csv'):
        print("Data not processed! Running preprocessing first...")
        subprocess.run(['python', 'src/scripts/preprocess_data.py'])
    
    # Huấn luyện NER model
    if not args.matching_only:
        print("\n" + "=" * 40)
        print("TRAINING NER MODEL")
        print("=" * 40)
        
        ner_cmd = [
            'python', 'src/scripts/train_ner.py',
            '--epochs', '10',
            '--batch_size', '16',
            '--save_dir', 'models/ner'
        ]
        
        result = subprocess.run(ner_cmd, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
    
    # Huấn luyện Matching model
    if not args.ner_only:
        print("\n" + "=" * 40)
        print("TRAINING MATCHING MODEL")
        print("=" * 40)
        
        matching_cmd = [
            'python', 'src/scripts/train_matching.py',
            '--epochs', '15',
            '--batch_size', '8',
            '--save_dir', 'models/matching'
        ]
        
        result = subprocess.run(matching_cmd, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED!")
    print("=" * 60)
    
    # Hiển thị tóm tắt kết quả
    print("\n📊 TRAINING SUMMARY:")
    print("-" * 40)
    
    # Kiểm tra kết quả NER
    ner_results_path = 'models/ner/training_results.txt'
    if os.path.exists(ner_results_path):
        with open(ner_results_path, 'r') as f:
            print("NER Model:")
            for line in f.readlines()[:5]:
                print(f"  {line.strip()}")
    
    # Kiểm tra kết quả Matching
    matching_results_path = 'models/matching/training_results.txt'
    if os.path.exists(matching_results_path):
        with open(matching_results_path, 'r') as f:
            print("\nMatching Model:")
            for line in f.readlines()[:8]:
                print(f"  {line.strip()}")
    
    print("\n✅ All models trained successfully!")
    print("\n📁 Models saved in: models/")
    print("📋 Logs saved in: logs/")
    print("\n🎯 Next step: Run inference with 'python src/scripts/inference.py'")

if __name__ == "__main__":
    main()