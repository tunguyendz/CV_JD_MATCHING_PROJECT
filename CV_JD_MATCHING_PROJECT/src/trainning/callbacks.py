# src/training/callbacks.py
import torch
import numpy as np
from datetime import datetime
import os

class EarlyStopping:
    """Early stopping callback"""
    
    def __init__(self, patience=5, min_delta=0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        
        self.best_score = None
        self.counter = 0
        self.stop_training = False
        
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'min':
            improvement = self.best_score - score
        else:  # mode == 'max'
            improvement = score - self.best_score
        
        if improvement > self.min_delta:
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop_training = True
                return True
            return False

class ModelCheckpoint:
    """Model checkpoint callback"""
    
    def __init__(self, save_dir, monitor='val_loss', mode='min', save_best_only=True):
        self.save_dir = save_dir
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        
        self.best_score = None
        os.makedirs(save_dir, exist_ok=True)
    
    def __call__(self, model, score, epoch, optimizer=None, scheduler=None):
        # Determine if we should save
        should_save = False
        
        if self.save_best_only:
            if self.best_score is None:
                self.best_score = score
                should_save = True
            elif self.mode == 'min' and score < self.best_score:
                self.best_score = score
                should_save = True
            elif self.mode == 'max' and score > self.best_score:
                self.best_score = score
                should_save = True
        else:
            should_save = True
        
        # Save if needed
        if should_save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            checkpoint_path = os.path.join(self.save_dir, f"checkpoint_epoch_{epoch}_{timestamp}.pth")
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'score': score,
                'config': model.config
            }
            
            if optimizer:
                checkpoint['optimizer_state_dict'] = optimizer.state_dict()
            
            if scheduler:
                checkpoint['scheduler_state_dict'] = scheduler.state_dict()
            
            torch.save(checkpoint, checkpoint_path)
            
            # Also save as best model if it's the best so far
            if self.save_best_only and should_save:
                best_model_path = os.path.join(self.save_dir, "best_model.pth")
                torch.save(checkpoint, best_model_path)
            
            return checkpoint_path
        
        return None

class LearningRateScheduler:
    """Learning rate scheduler callback"""
    
    def __init__(self, optimizer, scheduler_config):
        self.optimizer = optimizer
        self.scheduler_config = scheduler_config
        
        if scheduler_config['type'] == 'reduce_on_plateau':
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=scheduler_config.get('mode', 'min'),
                factor=scheduler_config.get('factor', 0.1),
                patience=scheduler_config.get('patience', 3)
            )
        elif scheduler_config['type'] == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=scheduler_config.get('T_max', 10)
            )
        else:
            self.scheduler = None
    
    def step(self, metric=None):
        if self.scheduler:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if metric is not None:
                    self.scheduler.step(metric)
            else:
                self.scheduler.step()
    
    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']