# src/scripts/train_ner.py
#!/usr/bin/env python
"""
Script huấn luyện mô hình NER
"""
import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader

# Thêm đường dẫn để import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.ner_model import SkillNERModel
from src.data.dataset import NERDataset
from src.training.trainer import NERTrainer
from src.utils.config_loader import ConfigLoader
from src.utils.logger import ProjectLogger

def prepare_ner_data(config):
    """
    Chuẩn bị dữ liệu NER từ dữ liệu đã xử lý
    Trong thực tế, cần có dữ liệu đã được gán nhãn NER
    Ở đây tạo dữ liệu mẫu cho demo
    """
    import pandas as pd
    import random
    
    # Tạo dữ liệu NER mẫu
    data = []
    tag_names = config['data']['ner_tags']
    
    # Các câu mẫu với kỹ năng
    sample_sentences = [
        "Tôi có kỹ năng Python và Django",
        "Kinh nghiệm làm việc với MySQL và MongoDB",
        "Học vấn: Cử nhân Công nghệ Thông tin",
        "Kỹ năng lập trình Java Spring Framework",
        "Kinh nghiệm 2 năm với Docker và AWS",
        "Tốt nghiệp Thạc sĩ Khoa học Máy tính",
        "Kỹ năng: React JavaScript TypeScript",
        "Có kinh nghiệm với hệ thống microservices",
        "Học vấn: Đại học Bách Khoa Hà Nội",
        "Kỹ năng machine learning và deep learning"
    ]
    
    for i, sentence in enumerate(sample_sentences):
        tokens = sentence.split()
        labels = ['O'] * len(tokens)
        
        # Thêm nhãn ngẫu nhiên cho demo
        for j in range(len(tokens)):
            if random.random() < 0.3:  # 30% tokens được gán nhãn
                tag_type = random.choice(['SKILL', 'EDUCATION', 'EXPERIENCE'])
                prefix = random.choice(['B', 'I'])
                labels[j] = f'{prefix}-{tag_type}'
        
        data.append({
            'text': sentence,
            'labels': ' '.join(labels),
            'split': 'train' if i < 7 else 'val' if i < 9 else 'test'
        })
    
    # Lưu thành file CSV
    data_dir = 'data/processed/csv'
    os.makedirs(data_dir, exist_ok=True)
    
    df = pd.DataFrame(data)
    df.to_csv(f'{data_dir}/ner_data.csv', index=False)
    
    return df

def main():
    """Hàm chính huấn luyện NER"""
    parser = argparse.ArgumentParser(description='Train NER model')
    parser.add_argument('--config', type=str, default='configs/model_config.yaml',
                       help='Path to config file')
    parser.add_argument('--data_path', type=str, default='data/processed/csv/ner_data.csv',
                       help='Path to NER data')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--save_dir', type=str, default='models/ner',
                       help='Directory to save model')
    
    args = parser.parse_args()
    
    # Tạo logger
    logger = ProjectLogger("ner_training", "logs/ner")
    logger.info("Starting NER model training...")
    
    # Tải cấu hình
    config_loader = ConfigLoader()
    config = config_loader.load_config(args.config.replace('.yaml', '').replace('configs/', ''))
    
    # Cập nhật config từ args
    config['model']['ner']['epochs'] = args.epochs
    config['model']['ner']['batch_size'] = args.batch_size
    
    # Kiểm tra GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config['device'] = device
    logger.info(f"Using device: {device}")
    
    # Chuẩn bị dữ liệu nếu chưa có
    if not os.path.exists(args.data_path):
        logger.info("Creating sample NER data...")
        prepare_ner_data(config)
    
    # Tạo datasets
    train_dataset = NERDataset(args.data_path, config, split='train')
    val_dataset = NERDataset(args.data_path, config, split='val')
    test_dataset = NERDataset(args.data_path, config, split='test')
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")
    
    # Tạo data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['model']['ner']['batch_size'],
        shuffle=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['model']['ner']['batch_size'],
        shuffle=False
    )
    
    # Khởi tạo mô hình
    logger.info("Initializing NER model...")
    model = SkillNERModel(config)
    
    # Khởi tạo trainer
    trainer = NERTrainer(model, config, logger)
    
    # Huấn luyện
    logger.info(f"Starting training for {args.epochs} epochs...")
    
    best_score = 0
    for epoch in range(args.epochs):
        logger.info(f"\n--- Epoch {epoch+1}/{args.epochs} ---")
        
        # Huấn luyện một epoch
        train_loss = trainer.train_epoch(train_loader)
        logger.info(f"Train Loss: {train_loss:.4f}")
        
        # Đánh giá
        val_metrics = trainer.evaluate(val_loader)
        logger.info(f"Validation Metrics: {val_metrics}")
        
        # Log metrics
        trainer.log_metrics({'train_loss': train_loss, **val_metrics}, epoch)
        
        # Kiểm tra early stopping
        score = val_metrics.get('f1_weighted', val_metrics.get('accuracy', 0))
        if trainer.check_early_stopping(score):
            logger.info("Early stopping triggered!")
            break
        
        # Lưu checkpoint nếu là model tốt nhất
        if score > best_score:
            best_score = score
            save_path = os.path.join(args.save_dir, 'best_model.pth')
            os.makedirs(args.save_dir, exist_ok=True)
            model.save(save_path)
            logger.info(f"Saved best model to {save_path} with score {score:.4f}")
    
    logger.info(f"Training completed! Best score: {best_score:.4f}")
    
    # Đánh giá trên test set
    logger.info("\nEvaluating on test set...")
    test_loader = DataLoader(test_dataset, batch_size=config['model']['ner']['batch_size'])
    from src.evaluation.evaluator import ModelEvaluator
    evaluator = ModelEvaluator(model, config)
    test_metrics = evaluator.evaluate_ner_model(test_loader)
    
    logger.info(f"Test Metrics: {test_metrics}")
    
    # Lưu kết quả
    results_path = os.path.join(args.save_dir, 'training_results.txt')
    with open(results_path, 'w') as f:
        f.write(f"NER Model Training Results\n")
        f.write(f"===========================\n")
        f.write(f"Best Validation Score: {best_score:.4f}\n")
        f.write(f"Test Accuracy: {test_metrics.get('accuracy', 0):.4f}\n")
        f.write(f"Test F1 Weighted: {test_metrics.get('f1_weighted', 0):.4f}\n")
    
    logger.info(f"Results saved to {results_path}")

if __name__ == "__main__":
    main()