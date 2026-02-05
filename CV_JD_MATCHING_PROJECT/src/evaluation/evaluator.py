# src/evaluation/evaluator.py
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any

class ModelEvaluator:
    """Đánh giá mô hình"""
    
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = model.device
    
    def evaluate_matching_model(self, test_loader):
        """Đánh giá mô hình matching"""
        self.model.eval()
        
        all_predictions = []
        all_scores = []
        all_labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                cv_texts = batch['cv_text']
                jd_texts = batch['jd_text']
                labels = batch['label'].cpu().numpy()
                
                # Dự đoán
                results = self.model.predict(cv_texts, jd_texts)
                
                all_scores.extend(results['scores'])
                all_predictions.extend(results['predictions'])
                all_labels.extend(labels)
        
        # Tính metrics
        metrics = self._compute_matching_metrics(all_labels, all_predictions, all_scores)
        
        # Tạo visualization
        self._plot_matching_results(all_labels, all_predictions, all_scores, metrics)
        
        return metrics
    
    def evaluate_ner_model(self, test_loader):
        """Đánh giá mô hình NER"""
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels']
                
                # Dự đoán
                loss, logits = self.model(input_ids, attention_mask, labels)
                predictions = torch.argmax(logits, dim=-1)
                
                # Lưu predictions và labels (chỉ lấy các vị trí valid)
                mask = labels != -100
                
                for i in range(len(predictions)):
                    valid_preds = predictions[i][mask[i]].cpu().numpy()
                    valid_labels = labels[i][mask[i]].cpu().numpy()
                    
                    all_predictions.append(valid_preds)
                    all_labels.append(valid_labels)
        
        # Tính metrics
        metrics = self._compute_ner_metrics(all_labels, all_predictions)
        
        return metrics
    
    def _compute_matching_metrics(self, true_labels, pred_labels, scores):
        """Tính metrics cho matching"""
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, confusion_matrix, classification_report
        )
        
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(true_labels, pred_labels)
        metrics['precision'] = precision_score(true_labels, pred_labels, zero_division=0)
        metrics['recall'] = recall_score(true_labels, pred_labels, zero_division=0)
        metrics['f1'] = f1_score(true_labels, pred_labels, zero_division=0)
        
        # ROC-AUC
        try:
            metrics['roc_auc'] = roc_auc_score(true_labels, scores)
        except:
            metrics['roc_auc'] = 0
        
        # Confusion matrix
        cm = confusion_matrix(true_labels, pred_labels)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Additional metrics
        tn, fp, fn, tp = cm.ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # Classification report
        report = classification_report(true_labels, pred_labels, output_dict=True)
        metrics['classification_report'] = report
        
        # Find optimal threshold
        thresholds = np.arange(0.1, 1.0, 0.05)
        best_threshold = 0
        best_f1 = 0
        
        for threshold in thresholds:
            adjusted_preds = (np.array(scores) >= threshold).astype(int)
            f1 = f1_score(true_labels, adjusted_preds, zero_division=0)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        metrics['optimal_threshold'] = best_threshold
        metrics['optimal_f1'] = best_f1
        
        return metrics
    
    def _compute_ner_metrics(self, true_labels, pred_labels):
        """Tính metrics cho NER"""
        # Flatten tất cả labels và predictions
        true_flat = np.concatenate(true_labels)
        pred_flat = np.concatenate(pred_labels)
        
        # Loại bỏ ignore_index nếu có
        mask = true_flat != -100
        true_filtered = true_flat[mask]
        pred_filtered = pred_flat[mask]
        
        # Tính metrics cơ bản
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        
        metrics = {
            'accuracy': accuracy_score(true_filtered, pred_filtered),
            'precision_macro': precision_score(true_filtered, pred_filtered, average='macro', zero_division=0),
            'recall_macro': recall_score(true_filtered, pred_filtered, average='macro', zero_division=0),
            'f1_macro': f1_score(true_filtered, pred_filtered, average='macro', zero_division=0),
            'precision_weighted': precision_score(true_filtered, pred_filtered, average='weighted', zero_division=0),
            'recall_weighted': recall_score(true_filtered, pred_filtered, average='weighted', zero_division=0),
            'f1_weighted': f1_score(true_filtered, pred_filtered, average='weighted', zero_division=0)
        }
        
        # Tính metrics cho từng class
        tag_names = self.config['data']['ner_tags']
        for i, tag in enumerate(tag_names):
            if i < len(tag_names):
                tag_true = (true_filtered == i)
                tag_pred = (pred_filtered == i)
                
                if tag_true.any():
                    metrics[f'precision_{tag}'] = precision_score(tag_true, tag_pred, zero_division=0)
                    metrics[f'recall_{tag}'] = recall_score(tag_true, tag_pred, zero_division=0)
                    metrics[f'f1_{tag}'] = f1_score(tag_true, tag_pred, zero_division=0)
        
        return metrics
    
    def _plot_matching_results(self, true_labels, pred_labels, scores, metrics):
        """Vẽ biểu đồ kết quả matching"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. Confusion Matrix
        cm = np.array(metrics['confusion_matrix'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
        axes[0, 0].set_title('Confusion Matrix')
        axes[0, 0].set_xlabel('Predicted')
        axes[0, 0].set_ylabel('True')
        
        # 2. Score Distribution
        axes[0, 1].hist(scores, bins=20, alpha=0.7, color='skyblue')
        axes[0, 1].axvline(x=self.config['model']['matching']['similarity_threshold'], 
                          color='red', linestyle='--', label='Threshold')
        axes[0, 1].set_title('Score Distribution')
        axes[0, 1].set_xlabel('Match Score')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].legend()
        
        # 3. Metrics Bar Chart
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1']
        metric_values = [
            metrics['accuracy'],
            metrics['precision'],
            metrics['recall'],
            metrics['f1']
        ]
        
        bars = axes[1, 0].bar(metric_names, metric_values, color=['blue', 'green', 'orange', 'red'])
        axes[1, 0].set_title('Performance Metrics')
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].axhline(y=0.8, color='gray', linestyle='--', alpha=0.5)
        
        # Thêm giá trị trên các bars
        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width()/2., height,
                           f'{value:.3f}', ha='center', va='bottom')
        
        # 4. ROC Curve (simplified)
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(true_labels, scores)
        
        axes[1, 1].plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {metrics.get("roc_auc", 0):.3f}')
        axes[1, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        axes[1, 1].set_xlim([0.0, 1.0])
        axes[1, 1].set_ylim([0.0, 1.05])
        axes[1, 1].set_xlabel('False Positive Rate')
        axes[1, 1].set_ylabel('True Positive Rate')
        axes[1, 1].set_title('ROC Curve')
        axes[1, 1].legend(loc="lower right")
        
        plt.tight_layout()
        
        # Lưu hình
        save_path = 'logs/matching/evaluation_plot.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path