import torch
import torch.nn as nn
import torch.optim as optim
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import os
import json

class Config:
    model_name = './models/chinese-roberta-wwm-ext'
    max_length = 512
    batch_size = 8
    learning_rates = [1e-5, 2e-5, 3e-5, 5e-5]
    num_epochs = 8
    warmup_ratio = 0.1
    weight_decay = 0.01
    data_path = 'data/train_data.csv'
    test_path = 'data/test_data.csv'
    save_dir = 'output'
    dimension_labels = ['辩题阐释', '逻辑推论', '引用事实', '攻防交锋', '论证策略', '改进建议', '补充说明']

config = Config()

class DimensionBinaryDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length, target_dimension):
        self.data = pd.read_csv(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.target_dimension = target_dimension
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        text = str(row['comment'])
        
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        dims = str(row['dimension']).split(',')
        label = 1 if self.target_dimension in dims else 0
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(label, dtype=torch.float)
        }

class DimensionBinaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(config.model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, 1)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooler_output = outputs.pooler_output
        pooled_output = self.dropout(pooler_output)
        logits = self.classifier(pooled_output)
        return logits.squeeze(-1)

def get_data_loaders(data_path, test_path, batch_size, target_dimension):
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    
    train_dataset = DimensionBinaryDataset(data_path, tokenizer, config.max_length, target_dimension)
    test_dataset = DimensionBinaryDataset(test_path, tokenizer, config.max_length, target_dimension)
    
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

def train_epoch(model, data_loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    
    for batch in data_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        logits = model(input_ids, attention_mask)
        loss = nn.BCEWithLogitsLoss()(logits, labels)
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
    
    return total_loss / len(data_loader)

def evaluate(model, data_loader, device):
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids, attention_mask)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).cpu().numpy().astype(int)
            
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    return accuracy, precision, recall, f1

def train_single_dimension_with_lr(dimension, lr):
    print(f"\n{'='*60}")
    print(f"训练维度: {dimension}, 学习率: {lr}")
    print(f"{'='*60}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_loader, test_loader, tokenizer = get_data_loaders(
        config.data_path,
        config.test_path,
        config.batch_size,
        dimension
    )
    
    model = DimensionBinaryClassifier().to(device)
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=config.weight_decay
    )
    
    total_steps = len(train_loader) * config.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * config.warmup_ratio),
        num_training_steps=total_steps
    )
    
    best_f1 = 0
    
    for epoch in range(config.num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        accuracy, precision, recall, f1 = evaluate(model, test_loader, device)
        
        if f1 > best_f1:
            best_f1 = f1
    
    print(f"最佳F1: {best_f1:.4f} (lr={lr})")
    return best_f1

def optimize_learning_rates():
    print("开始优化学习率...")
    print(f"测试学习率: {config.learning_rates}")
    print(f"维度列表: {config.dimension_labels}")
    
    results = {}
    
    for dimension in config.dimension_labels:
        results[dimension] = {}
        best_f1 = 0
        best_lr = None
        
        for lr in config.learning_rates:
            f1 = train_single_dimension_with_lr(dimension, lr)
            results[dimension][f"{lr}"] = f1
            
            if f1 > best_f1:
                best_f1 = f1
                best_lr = lr
        
        results[dimension]['best_lr'] = best_lr
        results[dimension]['best_f1'] = best_f1
        print(f"\n维度 '{dimension}' 最优学习率: {best_lr}, F1: {best_f1:.4f}")
    
    # 保存结果
    os.makedirs(config.save_dir, exist_ok=True)
    with open(os.path.join(config.save_dir, 'learning_rate_optimization.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # 打印总结
    print(f"\n{'='*60}")
    print("学习率优化完成！结果汇总:")
    print(f"{'='*60}")
    for dimension in config.dimension_labels:
        print(f"{dimension}: 最优学习率={results[dimension]['best_lr']}, F1={results[dimension]['best_f1']:.4f}")
    
    return results

if __name__ == "__main__":
    optimize_learning_rates()
