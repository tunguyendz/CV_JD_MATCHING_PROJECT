# src/evaluation/metrics.py
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

class ClassificationMetrics:
    """Lớp tính toán metrics cho classification"""
    
    @staticmethod
    def compute_all_metrics(y_true, y_pred, y_prob=None):
        """Tính tất cả metrics"""
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Additional metrics from confusion matrix
        tn, fp, fn, tp = cm.ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # ROC-AUC if probabilities are available
        if y_prob is not None:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
            except:
                metrics['roc_auc'] = 0
        
        # Classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        metrics['classification_report'] = report
        
        return metrics
    
    @staticmethod
    def compute_ner_metrics(y_true, y_pred, tag_names):
        """Tính metrics cho NER"""
        from seqeval.metrics import classification_report
        
        # Chuyển đổi sang format phù hợp cho seqeval
        true_seq = []
        pred_seq = []
        
        for true_tags, pred_tags in zip(y_true, y_pred):
            # Filter out padding
            true_filtered = []
            pred_filtered = []
            
            for t, p in zip(true_tags, pred_tags):
                if t != -100:  # ignore index
                    true_filtered.append(tag_names[t])
                    pred_filtered.append(tag_names[p])
            
            true_seq.append(true_filtered)
            pred_seq.append(pred_filtered)
        
        # Tính metrics
        report = classification_report(true_seq, pred_seq, output_dict=True)
        
        return report

class MatchingMetrics:
    """Lớp tính toán metrics cho matching"""
    
    @staticmethod
    def compute_similarity_metrics(cv_embeddings, jd_embeddings, labels):
        """Tính metrics dựa trên similarity"""
        from sklearn.metrics.pairwise import cosine_similarity
        
        # Tính similarity matrix
        similarities = cosine_similarity(cv_embeddings, jd_embeddings)
        
        # Flatten
        sim_flat = similarities.flatten()
        
        # Tạo labels phù hợp (giả sử 1:1 matching)
        # Trong thực tế cần xử lý phù hợp với dữ liệu
        y_true = labels
        
        # Tìm threshold tốt nhất
        best_threshold = 0
        best_f1 = 0
        
        for threshold in np.arange(0.1, 0.9, 0.05):
            y_pred = (sim_flat >= threshold).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        return {
            'best_threshold': best_threshold,
            'best_f1': best_f1,
            'similarity_matrix': similarities
        }