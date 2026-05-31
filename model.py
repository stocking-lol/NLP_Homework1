import torch
import torch.nn as nn
from transformers import AutoModel
from config import config

class DebateCommentClassifier(nn.Module):
    def __init__(self):
        super(DebateCommentClassifier, self).__init__()
        # 加载预训练模型
        self.bert = AutoModel.from_pretrained(config.model_name)
        
        # 分类头
        self.dropout = nn.Dropout(0.1)
        
        # 评价对象分类头
        self.target_classifier = nn.Linear(self.bert.config.hidden_size, len(config.target_labels))
        
        # 评价态度分类头
        self.attitude_classifier = nn.Linear(self.bert.config.hidden_size, len(config.attitude_labels))
        
        # 评价维度分类头
        self.dimension_classifier = nn.Linear(self.bert.config.hidden_size, len(config.dimension_labels))
    
    def forward(self, input_ids, attention_mask):
        # 获取BERT输出
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # 使用[CLS] token的输出
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        
        # 预测各个标签
        target_logits = self.target_classifier(cls_output)
        attitude_logits = self.attitude_classifier(cls_output)
        dimension_logits = self.dimension_classifier(cls_output)
        
        return target_logits, attitude_logits, dimension_logits
