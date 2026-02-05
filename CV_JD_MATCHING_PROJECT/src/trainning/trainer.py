# src/training/trainer.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import wandb

class BaseTrainer:
    """Lớp trainer cơ sở"""
    
    def __init__(self, model, config, logger=None):
        self.model = model
        self.config = config
        self.logger = logger
        self.device = model.device
        
        # Thiết lập optimizer
        self._setup_optimizer()
        
        # Thiết lập scheduler
        self._setup_scheduler()
        
        # Early stopping
        self.early_stopping_patience = config['training']['early_stopping_patience']
        self.best_score = -np.inf
        self.patience_counter = 0
        
        # WandB
        self.use_wandb = config['training'].get('use_wandb', False)
        if self.use_wandb:
            wandb.init(project="cv-jd-matching", config=config)
    
    def _setup_optimizer(self):
        """Thiết lập optimizer"""
        optimizer_config = self.config['training']['optimizer']
        
        if optimizer_config['type'] == 'AdamW':
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=optimizer_config['lr'],
                weight_decay=optimizer_config.get('weight_decay', 0.01)
            )
        elif optimizer_config['type'] == 'Adam':
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=optimizer_config['lr']
            )
        else:
            raise ValueError(f"Optimizer {optimizer_config['type']} not supported")
    
    def _setup_scheduler(self):
        """Thiết lập learning rate scheduler"""
        scheduler_config = self.config['training']['scheduler']
        
        if scheduler_config['type'] == 'linear':
            total_steps = scheduler_config.get('total_steps', 1000)
            warmup_steps = scheduler_config.get('warmup_steps', 100)
            
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lambda step: min(step / warmup_steps, 1.0) if step < warmup_steps 
                           else max(0.0, (total_steps - step) / (total_steps - warmup_steps))
            )
        else:
            self.scheduler = None
    
    def train_epoch(self, train_loader):
        """Huấn luyện một epoch"""
        self.model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch in progress_bar:
            # Di chuyển batch đến device
            batch = self._move_batch_to_device(batch)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            loss = self._compute_loss(batch)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            if self.scheduler:
                self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def evaluate(self, val_loader):
        """Đánh giá trên validation set"""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Evaluating"):
                batch = self._move_batch_to_device(batch)
                
                # Forward pass
                loss, predictions = self._compute_loss(batch, return_predictions=True)
                
                total_loss += loss.item() if loss is not None else 0
                
                # Lưu predictions và labels
                batch_predictions, batch_labels = self._get_predictions_and_labels(batch, predictions)
                all_predictions.extend(batch_predictions)
                all_labels.extend(batch_labels)
        
        # Tính metrics
        metrics = self._compute_metrics(all_predictions, all_labels)
        metrics['loss'] = total_loss / len(val_loader) if loss is not None else 0
        
        return metrics
    
    def _move_batch_to_device(self, batch):
        """Di chuyển batch đến device"""
        device_batch = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                device_batch[key] = value.to(self.device)
            else:
                device_batch[key] = value
        return device_batch
    
    def _compute_loss(self, batch, return_predictions=False):
        """Tính loss (cần được override bởi subclass)"""
        raise NotImplementedError
    
    def _get_predictions_and_labels(self, batch, predictions):
        """Lấy predictions và labels (cần được override)"""
        raise NotImplementedError
    
    def _compute_metrics(self, predictions, labels):
        """Tính metrics (cần được override)"""
        raise NotImplementedError
    
    def log_metrics(self, metrics, epoch, prefix=''):
        """Ghi metrics"""
        if self.logger:
            self.logger.info(f"{prefix}Epoch {epoch}: {metrics}")
        
        if self.use_wandb:
            wandb_metrics = {f"{prefix}{k}": v for k, v in metrics.items()}
            wandb_metrics['epoch'] = epoch
            wandb.log(wandb_metrics)
    
    def check_early_stopping(self, score):
        """Kiểm tra early stopping"""
        if score > self.best_score:
            self.best_score = score
            self.patience_counter = 0
            return False  # Tiếp tục huấn luyện
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.early_stopping_patience:
                return True  # Dừng huấn luyện
            return False
    
    def save_checkpoint(self, path, epoch, score):
        """Lưu checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'score': score,
            'config': self.config
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        torch.save(checkpoint, path)
        
        if self.logger:
            self.logger.info(f"Checkpoint saved to {path} with score {score:.4f}")

class NERTrainer(BaseTrainer):
    """Trainer cho mô hình NER"""
    
    def _compute_loss(self, batch, return_predictions=False):
        """Tính loss cho NER"""
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        labels = batch['labels']
        
        loss, logits = self.model(input_ids, attention_mask, labels)
        
        if return_predictions:
            return loss, logits
        return loss
    
    def _get_predictions_and_labels(self, batch, logits):
        """Lấy predictions và labels cho NER"""
        predictions = torch.argmax(logits, dim=-1)
        labels = batch['labels']
        
        # Chỉ lấy các vị trí không phải ignore_index
        mask = labels != -100
        
        # Flatten
        predictions_flat = predictions[mask].cpu().numpy()
        labels_flat = labels[mask].cpu().numpy()
        
        return predictions_flat, labels_flat
    
    def _compute_metrics(self, predictions, labels):
        """Tính metrics cho NER"""
        # Tính accuracy
        accuracy = accuracy_score(labels, predictions)
        
        # Tính F1 cho từng class
        unique_labels = np.unique(labels)
        f1_scores = {}
        
        for label in unique_labels:
            if label >= 0:  # Bỏ qua ignore_index
                f1 = f1_score(labels == label, predictions == label, zero_division=0)
                tag_name = self.model.config['data']['ner_tags'][label]
                f1_scores[f'f1_{tag_name}'] = f1
        
        # F1 weighted
        f1_weighted = f1_score(labels, predictions, average='weighted', zero_division=0)
        
        return {
            'accuracy': accuracy,
            'f1_weighted': f1_weighted,
            **f1_scores
        }

class MatchingTrainer(BaseTrainer):
    """Trainer cho mô hình Matching"""
    
    def _compute_loss(self, batch, return_predictions=False):
        """Tính loss cho Matching"""
        cv_texts = batch['cv_text']
        jd_texts = batch['jd_text']
        labels = batch['label']
        
        predictions = self.model(cv_texts, jd_texts).squeeze()
        
        # Tính loss
        loss_fn = nn.BCELoss()
        loss = loss_fn(predictions, labels)
        
        if return_predictions:
            return loss, predictions
        return loss
    
    def _get_predictions_and_labels(self, batch, predictions):
        """Lấy predictions và labels cho Matching"""
        labels = batch['label'].cpu().numpy()
        
        # Chuyển predictions sang numpy
        preds_numpy = predictions.cpu().numpy()
        
        # Áp dụng threshold
        threshold = self.config['model']['matching']['similarity_threshold']
        binary_preds = (preds_numpy >= threshold).astype(int)
        
        return binary_preds, labels
    
    def _compute_metrics(self, predictions, labels):
        """Tính metrics cho Matching"""
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)
        f1 = f1_score(labels, predictions, zero_division=0)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }