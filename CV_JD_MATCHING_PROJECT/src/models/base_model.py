# src/models/base_model.py
import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class BaseModel(nn.Module, ABC):
    """Lớp cơ sở cho tất cả các mô hình"""
    
    def __init__(self, config):
        super(BaseModel, self).__init__()
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        
    @abstractmethod
    def forward(self, *args, **kwargs):
        pass
    
    def save(self, path):
        """Lưu mô hình"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config
        }, path)
    
    def load(self, path):
        """Tải mô hình"""
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.config = checkpoint['config']
        return self