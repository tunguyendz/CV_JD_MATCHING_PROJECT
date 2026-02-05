# src/scripts/train_matching.py
#!/usr/bin/env python
"""
Script huấn luyện mô hình so khớp CV-JD
"""
import os
import sys
import argparse
import torch
import pandas as pd
from torch.utils.data import DataLoader, random_split

# Thêm đường dẫn để import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.matching_model import CVJDMatchingModel
from src.data.dataset import MatchingDataset
from src.training.trainer import MatchingTrainer
from src.utils.config_loader import ConfigLoader
from src.utils.logger import ProjectLogger

def prepare_matching_data(config):
    """
    Chuẩn bị dữ liệu matching từ dữ liệu đã xử lý
    """
    import random
    
    # Đọc dữ liệu CV và JD đã xử lý
    cv_df = pd.read_csv('data/processed/csv/cv_processed.csv')
    jd_df = pd.read_csv('data/processed/csv/jd_processed.csv')
    
    # Tạo cặp CV-JD
    pairs_data = []
    
    for cv_idx, cv_row in cv_df.iterrows():
        cv_id = cv_row['cv_id']
        cv_text = cv_row['cleaned_text']
        
        for jd_idx, jd_row in jd_df.iterrows():
            jd_id = jd_row['jd_id']
            jd_text = jd_row['cleaned_text']
            
            # Tạo nhãn ngẫu nhiên cho demo
            # Trong thực tế, cần nhãn thật từ đánh giá chuyên gia
            label = random.choice([0, 1])
            
            # Tính match score dựa trên một số heuristic đơn giản
            # (trong thực tế cần tính toán phức tạp hơn)
            cv_skills = ['python', 'java', 'django', 'react']
            jd_skills = ['python', 'django', 'mysql', 'docker']
            
            # Tính similarity đơn giản
            cv_words = set(cv_text.lower().split())
            jd_words = set(jd_text.lower().split())
            common_words = cv_words.intersection(jd_words)
            
            match_score = len(common_words) / max(len(cv_words), len(jd_words))
            match_score = min(max(match_score, 0.1), 0.9)  # Giới hạn trong [0.1, 0.9]
            
            pairs_data.append({
                'pair_id': f"{cv_id}_{jd_id}",
                'cv_text': cv_text,
                'jd_text': jd_text,
                'label': label,
                'match_score': match_score,
                'split': random.choice(['train', 'train', 'train', 'val', 'test'])  # 60% train, 20% val, 20% test
            })
    
    # Lưu thành file CSV
    df = pd.DataFrame(pairs_data)
    
    # Lưu các split riêng
    splits = {}
    for split_name in ['train', 'val', 'test']:
        split_df = df[df['split'] == split_name].copy()
        splits[split_name] = split_df
        
        # Lưu file
        split_path = f'data/intermediate/train_val_test_split/{split_name}_pairs.csv'
        os.makedirs(os.path.dirname(split_path), exist_ok=True)
        split_df.to_csv(split_path, index=False)
    
    # Lưu tất cả
    all_path = 'data/processed/csv/cv_jd_pairs.csv'
    df.to_csv(all_path, index=False)
    
    logger = ProjectLogger("data_prep", "logs")
    logger.info(f"Created {len(df)} CV-JD pairs")
    logger.info(f"  Train: {len(splits['train'])}")
    logger.info(f"  Val: {len(splits['val'])}")
    logger.info(f"  Test: {len(splits['test'])}")
    
    return df

def main():
    """Hàm chính huấn luyện matching"""
    parser = argparse.ArgumentParser(description='Train CV-JD Matching model')
    parser.add_argument('--config', type=str, default='configs/model_config.yaml',
                       help='Path to config file')
    parser.add_argument('--data_path', type=str, default='data/processed/csv/cv_jd_pairs.csv',
                       help='Path to matching data')
    parser.add_argument('--epochs', type=int, default=15,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--save_dir', type=str, default='models/matching',
                       help='Directory to save model')
    
    args = parser.parse_args()
    
    # Tạo logger
    logger = ProjectLogger("matching_training", "logs/matching")
    logger.info("Starting CV-JD Matching model training...")
    
    # Tải cấu hình
    config_loader = ConfigLoader()
    config = config_loader.load_config(args.config.replace('.yaml', '').replace('configs/', ''))
    
    # Cập nhật config từ args
    config['model']['matching']['epochs'] = args.epochs
    config['model']['matching']['batch_size'] = args.batch_size
    
    # Kiểm tra GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config['device'] = device
    logger.info(f"Using device: {device}")
    
    # Chuẩn bị dữ liệu nếu chưa có
    if not os.path.exists(args.data_path):
        logger.info("Creating sample matching data...")
        prepare_matching_data(config)
    
    # Tạo datasets
    train_dataset = MatchingDataset(args.data_path, config, split='train')
    val_dataset = MatchingDataset(args.data_path, config, split='val')
    test_dataset = MatchingDataset(args.data_path, config, split='test')
    
    logger.info(f"Training pairs: {len(train_dataset)}")
    logger.info(f"Validation pairs: {len(val_dataset)}")
    logger.info(f"Test pairs: {len(test_dataset)}")
    
    # Tạo data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['model']['matching']['batch_size'],
        shuffle=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['model']['matching']['batch_size'],
        shuffle=False
    )
    
    # Khởi tạo mô hình
    logger.info("Initializing Matching model...")
    model = CVJDMatchingModel(config)
    
    # Khởi tạo trainer
    trainer = MatchingTrainer(model, config, logger)
    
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
        score = val_metrics.get('f1', val_metrics.get('accuracy', 0))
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
    
    logger.info(f"Training completed! Best F1 score: {best_score:.4f}")
    
    # Đánh giá trên test set
    logger.info("\nEvaluating on test set...")
    test_loader = DataLoader(test_dataset, batch_size=config['model']['matching']['batch_size'])
    
    from src.evaluation.evaluator import ModelEvaluator
    evaluator = ModelEvaluator(model, config)
    test_metrics = evaluator.evaluate_matching_model(test_loader)
    
    logger.info(f"Test Metrics:")
    logger.info(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {test_metrics['precision']:.4f}")
    logger.info(f"  Recall: {test_metrics['recall']:.4f}")
    logger.info(f"  F1 Score: {test_metrics['f1']:.4f}")
    logger.info(f"  ROC-AUC: {test_metrics.get('roc_auc', 0):.4f}")
    
    # Lưu kết quả
    results_path = os.path.join(args.save_dir, 'training_results.txt')
    with open(results_path, 'w') as f:
        f.write(f"CV-JD Matching Model Training Results\n")
        f.write(f"=====================================\n")
        f.write(f"Best Validation F1 Score: {best_score:.4f}\n")
        f.write(f"Test Accuracy: {test_metrics['accuracy']:.4f}\n")
        f.write(f"Test Precision: {test_metrics['precision']:.4f}\n")
        f.write(f"Test Recall: {test_metrics['recall']:.4f}\n")
        f.write(f"Test F1 Score: {test_metrics['f1']:.4f}\n")
        f.write(f"Test ROC-AUC: {test_metrics.get('roc_auc', 0):.4f}\n")
        f.write(f"Optimal Threshold: {test_metrics.get('optimal_threshold', 0.5):.3f}\n")
    
    logger.info(f"Results saved to {results_path}")
    
    # Dự đoán mẫu
    logger.info("\nSample predictions:")
    sample_cv = ["Tôi có kỹ năng Python Django và MySQL"]
    sample_jd = ["Yêu cầu kỹ năng Python và cơ sở dữ liệu"]
    
    predictions = model.predict(sample_cv, sample_jd)
    logger.info(f"CV: {sample_cv[0]}")
    logger.info(f"JD: {sample_jd[0]}")
    logger.info(f"Match Score: {predictions['scores'][0]:.4f}")
    logger.info(f"Prediction: {'MATCH' if predictions['predictions'][0] == 1 else 'NO MATCH'}")

if __name__ == "__main__":
    main()