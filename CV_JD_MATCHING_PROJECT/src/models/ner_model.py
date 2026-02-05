# src/models/ner_model.py
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from .base_model import BaseModel

class SkillNERModel(BaseModel):
    """
    Mô hình nhận dạng thực thể kỹ năng (NER)
    Sử dụng PhoBERT cho tiếng Việt
    """
    
    def __init__(self, config):
        super(SkillNERModel, self).__init__(config)
        
        # Lấy các tham số từ config
        model_name = config['model']['model_name']
        num_labels = config['model']['ner']['num_labels']
        dropout_rate = config['model']['dropout_rate']
        
        # Khởi tạo pre-trained model
        self.transformer = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Kích thước ẩn
        hidden_size = self.transformer.config.hidden_size
        
        # Lớp dropout và classifier
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(hidden_size, num_labels)
        
        # Khởi tạo weights cho classifier
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        
        # Di chuyển mô hình đến device
        self.to(self.device)
        
    def forward(self, input_ids, attention_mask, labels=None):
        """
        Forward pass
        Args:
            input_ids: Tensor ID của tokens
            attention_mask: Tensor attention mask
            labels: Tensor nhãn (nếu có)
        Returns:
            Nếu labels không None: (loss, logits)
            Ngược lại: logits
        """
        # Lấy outputs từ transformer
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Lấy hidden states
        sequence_output = outputs.last_hidden_state
        
        # Áp dụng dropout
        sequence_output = self.dropout(sequence_output)
        
        # Lấy logits
        logits = self.classifier(sequence_output)
        
        if labels is not None:
            # Tính loss
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            # Reshape để tính loss
            loss = loss_fn(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )
            return loss, logits
        
        return logits
    
    def predict(self, texts):
        """
        Dự đoán NER cho danh sách văn bản
        Args:
            texts: List các văn bản
        Returns:
            List các dict chứa thông tin entities
        """
        self.eval()
        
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
        
        with torch.no_grad():
            logits = self.forward(input_ids, attention_mask)
            predictions = torch.argmax(logits, dim=-1)
        
        # Chuyển đổi sang entities
        entities_list = []
        for i, text in enumerate(texts):
            entities = self._extract_entities(
                text, 
                input_ids[i].cpu().numpy(),
                predictions[i].cpu().numpy(),
                attention_mask[i].cpu().numpy()
            )
            entities_list.append(entities)
        
        return entities_list
    
    def _extract_entities(self, text, input_ids, predictions, attention_mask):
        """
        Trích xuất entities từ predictions
        """
        # Lấy tokens
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        
        # Map id sang tag
        id2tag = self.config['model']['ner'].get('id2tag', {})
        if not id2tag:
            # Mặc định nếu không có trong config
            id2tag = {i: tag for i, tag in enumerate(self.config['data']['ner_tags'])}
        
        entities = []
        current_entity = None
        
        for i in range(len(tokens)):
            # Chỉ xem xét tokens thực (không phải padding)
            if attention_mask[i] == 0:
                continue
            
            token = tokens[i]
            pred_tag = id2tag.get(predictions[i], 'O')
            
            # Bỏ qua các token đặc biệt
            if token in ['[CLS]', '[SEP]', '[PAD]']:
                continue
            
            # Nếu token bắt đầu bằng ##, ghép vào token trước
            if token.startswith('##'):
                if current_entity:
                    current_entity['text'] += token[2:]
                continue
            
            # Kiểm tra entity
            if pred_tag.startswith('B-'):
                # Bắt đầu entity mới
                if current_entity:
                    entities.append(current_entity)
                
                entity_type = pred_tag[2:]  # Loại bỏ 'B-'
                current_entity = {
                    'text': token,
                    'type': entity_type,
                    'start': i,
                    'end': i
                }
            elif pred_tag.startswith('I-'):
                # Tiếp tục entity hiện tại
                if current_entity:
                    current_entity['text'] += ' ' + token
                    current_entity['end'] = i
            else:
                # Kết thúc entity
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
        
        # Thêm entity cuối cùng nếu có
        if current_entity:
            entities.append(current_entity)
        
        return entities