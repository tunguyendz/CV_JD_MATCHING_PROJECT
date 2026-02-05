# src/data/dataset.py
import torch
from torch.utils.data import Dataset
import pandas as pd
from transformers import AutoTokenizer

class NERDataset(Dataset):
    """Dataset cho bài toán NER"""
    
    def __init__(self, data_path, config, split='train'):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config['model']['model_name'])
        self.max_length = config['data']['max_length']
        
        # Tải dữ liệu
        self.data = pd.read_csv(data_path)
        
        # Filter theo split nếu có cột split
        if 'split' in self.data.columns:
            self.data = self.data[self.data['split'] == split]
        
        # Chuẩn bị tag2id
        self.tag2id = {tag: i for i, tag in enumerate(config['data']['ner_tags'])}
        self.id2tag = {i: tag for i, tag in enumerate(config['data']['ner_tags'])}
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Lấy text và labels
        text = row['text']
        labels_str = row['labels']
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Convert labels string to list
        labels_list = labels_str.split()
        
        # Align labels với tokens
        aligned_labels = self._align_labels_with_tokens(labels_list, encoding['input_ids'][0])
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(aligned_labels, dtype=torch.long)
        }
    
    def _align_labels_with_tokens(self, labels, input_ids):
        """
        Căn chỉnh labels với tokens sau khi tokenize
        """
        aligned_labels = []
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        
        label_idx = 0
        for i, token in enumerate(tokens):
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                aligned_labels.append(-100)  # ignore index
            elif token.startswith('##'):
                # Subword, giữ nguyên label của token trước
                aligned_labels.append(aligned_labels[-1] if aligned_labels else -100)
            else:
                if label_idx < len(labels):
                    aligned_labels.append(self.tag2id.get(labels[label_idx], 0))
                    label_idx += 1
                else:
                    aligned_labels.append(0)
        
        # Đảm bảo độ dài bằng max_length
        while len(aligned_labels) < self.max_length:
            aligned_labels.append(-100)
        
        return aligned_labels[:self.max_length]

class MatchingDataset(Dataset):
    """Dataset cho bài toán so khớp CV-JD"""
    
    def __init__(self, data_path, config, split='train'):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config['model']['model_name'])
        
        # Tải dữ liệu
        self.data = pd.read_csv(data_path)
        
        # Filter theo split nếu có
        if 'split' in self.data.columns:
            self.data = self.data[self.data['split'] == split]
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        return {
            'cv_text': row['cv_text'],
            'jd_text': row['jd_text'],
            'label': torch.tensor(float(row['label']), dtype=torch.float32),
            'match_score': torch.tensor(float(row.get('match_score', 0)), dtype=torch.float32)
        }