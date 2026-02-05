# src/models/matching_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from .base_model import BaseModel

class CVJDMatchingModel(BaseModel):
    """
    Mô hình so khớp CV-JD sử dụng kiến trúc Siamese
    """
    
    def __init__(self, config):
        super(CVJDMatchingModel, self).__init__(config)
        
        # Lấy tham số từ config
        model_name = config['model']['model_name']
        dropout_rate = config['model']['dropout_rate']
        embedding_size = config['model']['matching']['embedding_size']
        
        # Khởi tạo encoder chung
        self.encoder = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        
        # Các lớp projection cho CV và JD
        self.cv_projection = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, embedding_size)
        )
        
        self.jd_projection = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, embedding_size)
        )
        
        # Lớp tính similarity
        self.similarity_layer = nn.CosineSimilarity(dim=1)
        
        # Lớp classifier dự đoán match score
        self.classifier = nn.Sequential(
            nn.Linear(embedding_size * 2 + 1, 128),  # CV_emb + JD_emb + similarity
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Di chuyển mô hình đến device
        self.to(self.device)
    
    def encode_text(self, texts, text_type='cv'):
        """
        Mã hóa văn bản thành embedding
        Args:
            texts: List các văn bản
            text_type: 'cv' hoặc 'jd'
        Returns:
            Tensor embedding
        """
        # Tokenize
        encoding = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config['data']['max_length'],
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Lấy embeddings
        with torch.no_grad():
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            # Lấy embedding của token [CLS]
            embeddings = outputs.last_hidden_state[:, 0, :]
        
        # Projection tùy theo loại văn bản
        if text_type == 'cv':
            embeddings = self.cv_projection(embeddings)
        else:
            embeddings = self.jd_projection(embeddings)
        
        return embeddings
    
    def forward(self, cv_texts, jd_texts):
        """
        Forward pass
        Args:
            cv_texts: List các CV text
            jd_texts: List các JD text
        Returns:
            Tensor match scores
        """
        batch_size = len(cv_texts)
        
        # Mã hóa CV và JD
        cv_embeddings = self.encode_text(cv_texts, 'cv')
        jd_embeddings = self.encode_text(jd_texts, 'jd')
        
        # Tính cosine similarity
        similarity = self.similarity_layer(cv_embeddings, jd_embeddings)
        
        # Kết hợp features
        combined = torch.cat([
            cv_embeddings,
            jd_embeddings,
            similarity.unsqueeze(1)
        ], dim=1)
        
        # Dự đoán match score
        match_scores = self.classifier(combined)
        
        return match_scores
    
    def predict(self, cv_texts, jd_texts, threshold=None):
        """
        Dự đoán khớp giữa CV và JD
        Args:
            cv_texts: List các CV text
            jd_texts: List các JD text
            threshold: Ngưỡng phân loại (mặc định lấy từ config)
        Returns:
            Dict chứa scores và predictions
        """
        if threshold is None:
            threshold = self.config['model']['matching']['similarity_threshold']
        
        self.eval()
        
        with torch.no_grad():
            match_scores = self.forward(cv_texts, jd_texts)
        
        # Chuyển sang numpy
        scores = match_scores.cpu().numpy().flatten()
        
        # Phân loại dựa trên threshold
        predictions = (scores >= threshold).astype(int)
        
        return {
            'scores': scores,
            'predictions': predictions,
            'threshold': threshold
        }