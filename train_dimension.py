import torch
import torch.nn as nn
import torch.optim as optim
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import os

# 配置
class Config:
    model_name = './models/chinese-roberta-wwm-ext'
    max_length = 512
    batch_size = 8
    learning_rate = 2e-5
    num_epochs = 20
    warmup_ratio = 0.1
    weight_decay = 0.01
    data_path = 'data/train_data.csv'
    test_path = 'data/test_data.csv'
    save_dir = 'output'
    model_save_path = 'output/dimension_model.pt'
    dimension_labels = ['辩题阐释', '逻辑推论', '引用事实', '攻防交锋', '论证策略', '改进建议', '补充说明']

config = Config()

# 下载模型到本地
def download_model():
    from huggingface_hub import hf_hub_download
    import shutil
    
    # 设置环境变量
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
    
    # 手动下载文件
    cache_dir = './models/chinese-roberta-wwm-ext'
    os.makedirs(cache_dir, exist_ok=True)
    
    files = [
        'config.json',
        'pytorch_model.bin',
        'vocab.txt',
        'tokenizer_config.json',
        'special_tokens_map.json'
    ]
    
    for file in files:
        try:
            print(f"Downloading {file}...")
            path = hf_hub_download(
                repo_id='hfl/chinese-roberta-wwm-ext',
                filename=file,
                cache_dir=cache_dir,
                local_dir=cache_dir,
                local_dir_use_symlinks=False
            )
            print(f"  Downloaded to: {path}")
        except Exception as ex:
            print(f"  Error downloading {file}: {ex}")

class DimensionDataset(Dataset):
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
            'dimension_labels': torch.tensor(dimension_labels, dtype=torch.float)
        }

class DimensionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(config.model_name)
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.bert.config.hidden_size, len(config.dimension_labels))
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooler_output = outputs.pooler_output
        pooled_output = self.dropout(pooler_output)
        logits = self.classifier(pooled_output)
        return logits

def get_data_loaders(data_path, test_path, batch_size):
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    
    train_dataset = DimensionDataset(data_path, tokenizer, config.max_length)
    test_dataset = DimensionDataset(test_path, tokenizer, config.max_length)
    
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
        dimension_labels = batch['dimension_labels'].to(device)
        
        optimizer.zero_grad()
        
        logits = model(input_ids, attention_mask)
        loss = nn.BCEWithLogitsLoss()(logits, dimension_labels)
        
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
            dimension_labels = batch['dimension_labels'].to(device)
            
            logits = model(input_ids, attention_mask)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).cpu().numpy().astype(int)
            
            all_preds.extend(preds)
            all_labels.extend(dimension_labels.cpu().numpy())
    
    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision_micro = precision_score(all_labels, all_preds, average='micro', zero_division=0)
    recall_micro = recall_score(all_labels, all_preds, average='micro', zero_division=0)
    f1_micro = f1_score(all_labels, all_preds, average='micro', zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    print("评价维度分类报告 (多标签):")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision (micro): {precision_micro:.4f}")
    print(f"  Recall (micro): {recall_micro:.4f}")
    print(f"  F1-Score (micro): {f1_micro:.4f}")
    print(f"  F1-Score (macro): {f1_macro:.4f}")
    
    # 打印每个维度的详细指标
    print("\n各维度详细指标:")
    for i, dim in enumerate(config.dimension_labels):
        dim_labels = [labels[i] for labels in all_labels]
        dim_preds = [preds[i] for preds in all_preds]
        dim_f1 = f1_score(dim_labels, dim_preds, zero_division=0)
        dim_precision = precision_score(dim_labels, dim_preds, zero_division=0)
        dim_recall = recall_score(dim_labels, dim_preds, zero_division=0)
        print(f"  {dim}: P={dim_precision:.3f}, R={dim_recall:.3f}, F1={dim_f1:.3f}")
    
    return f1_micro

def main():
    # 下载模型
    if not os.path.exists(config.model_name):
        print("正在下载模型...")
        download_model()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    train_loader, test_loader, tokenizer = get_data_loaders(
        config.data_path,
        config.test_path,
        config.batch_size
    )
    
    model = DimensionClassifier().to(device)
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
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
        print(f"\nEpoch {epoch+1}/{config.num_epochs}")
        
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        print(f"训练损失: {train_loss:.4f}")
        
        f1_micro = evaluate(model, test_loader, device)
        print(f"F1-Score (micro): {f1_micro:.4f}")
        
        if f1_micro > best_f1:
            best_f1 = f1_micro
            os.makedirs(config.save_dir, exist_ok=True)
            torch.save(model.state_dict(), config.model_save_path)
            print(f"保存最佳模型，F1-Score: {best_f1:.4f}")

if __name__ == "__main__":
    main()
