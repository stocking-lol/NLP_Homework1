import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from config import config

class DebateCommentDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length):
        self.data = pd.read_csv(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        text = str(row['comment'])
        
        # 编码文本
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 准备标签 - 单标签分类
        target_label = config.target_labels.index(row['target'])
        attitude_label = config.attitude_labels.index(row['attitude'])
        
        # 准备维度标签 - 多标签分类
        dimension_labels = [0] * len(config.dimension_labels)
        dims = str(row['dimension']).split(',')
        for dim in dims:
            dim = dim.strip()
            if dim in config.dimension_labels:
                dimension_labels[config.dimension_labels.index(dim)] = 1
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'target_label': torch.tensor(target_label, dtype=torch.long),
            'attitude_label': torch.tensor(attitude_label, dtype=torch.long),
            'dimension_labels': torch.tensor(dimension_labels, dtype=torch.float)
        }

def get_data_loaders(data_path, test_path, batch_size):
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    
    # 创建数据集
    train_dataset = DebateCommentDataset(data_path, tokenizer, config.max_length)
    test_dataset = DebateCommentDataset(test_path, tokenizer, config.max_length)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, test_loader, tokenizer
