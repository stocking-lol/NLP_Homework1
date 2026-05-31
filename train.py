import torch
import torch.nn as nn
import torch.optim as optim
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from config import config
from data_loader import get_data_loaders
from model import DebateCommentClassifier
import os
import numpy as np

def train_epoch(model, data_loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    
    for batch in data_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        target_labels = batch['target_label'].to(device)
        attitude_labels = batch['attitude_label'].to(device)
        dimension_labels = batch['dimension_labels'].to(device)
        
        optimizer.zero_grad()
        
        target_logits, attitude_logits, dimension_logits = model(input_ids, attention_mask)
        
        # 单标签分类损失
        target_loss = nn.CrossEntropyLoss()(target_logits, target_labels)
        attitude_loss = nn.CrossEntropyLoss()(attitude_logits, attitude_labels)
        
        # 多标签分类损失 - 使用二元交叉熵
        dimension_loss = nn.BCEWithLogitsLoss()(dimension_logits, dimension_labels)
        
        loss = target_loss + attitude_loss + dimension_loss
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
    
    return total_loss / len(data_loader)

def evaluate(model, data_loader, device):
    model.eval()
    
    all_target_preds = []
    all_attitude_preds = []
    all_dimension_preds = []
    all_target_labels = []
    all_attitude_labels = []
    all_dimension_labels = []
    
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            target_labels = batch['target_label'].to(device)
            attitude_labels = batch['attitude_label'].to(device)
            dimension_labels = batch['dimension_labels'].to(device)
            
            target_logits, attitude_logits, dimension_logits = model(input_ids, attention_mask)
            
            target_preds = torch.argmax(target_logits, dim=1).cpu().numpy()
            attitude_preds = torch.argmax(attitude_logits, dim=1).cpu().numpy()
            
            # 多标签预测 - 使用sigmoid和阈值0.5
            dimension_probs = torch.sigmoid(dimension_logits)
            dimension_preds = (dimension_probs > 0.5).cpu().numpy().astype(int)
            
            all_target_preds.extend(target_preds)
            all_attitude_preds.extend(attitude_preds)
            all_dimension_preds.extend(dimension_preds)
            all_target_labels.extend(target_labels.cpu().numpy())
            all_attitude_labels.extend(attitude_labels.cpu().numpy())
            all_dimension_labels.extend(dimension_labels.cpu().numpy())
    
    # 计算准确率
    target_accuracy = accuracy_score(all_target_labels, all_target_preds)
    attitude_accuracy = accuracy_score(all_attitude_labels, all_attitude_preds)
    
    # 多标签评估指标
    dimension_accuracy = accuracy_score(all_dimension_labels, all_dimension_preds)
    dimension_f1_micro = f1_score(all_dimension_labels, all_dimension_preds, average='micro', zero_division=0)
    dimension_f1_macro = f1_score(all_dimension_labels, all_dimension_preds, average='macro', zero_division=0)
    dimension_precision = precision_score(all_dimension_labels, all_dimension_preds, average='micro', zero_division=0)
    dimension_recall = recall_score(all_dimension_labels, all_dimension_preds, average='micro', zero_division=0)
    
    print("评价对象分类报告:")
    print(classification_report(all_target_labels, all_target_preds, target_names=config.target_labels))
    
    print("评价态度分类报告:")
    print(classification_report(all_attitude_labels, all_attitude_preds, target_names=config.attitude_labels))
    
    print("评价维度分类报告 (多标签):")
    print(f"  Accuracy: {dimension_accuracy:.4f}")
    print(f"  Precision (micro): {dimension_precision:.4f}")
    print(f"  Recall (micro): {dimension_recall:.4f}")
    print(f"  F1-Score (micro): {dimension_f1_micro:.4f}")
    print(f"  F1-Score (macro): {dimension_f1_macro:.4f}")
    
    # 打印每个维度的详细报告
    print("\n各维度详细指标:")
    for i, dim in enumerate(config.dimension_labels):
        dim_labels = [labels[i] for labels in all_dimension_labels]
        dim_preds = [preds[i] for preds in all_dimension_preds]
        dim_f1 = f1_score(dim_labels, dim_preds, zero_division=0)
        dim_precision = precision_score(dim_labels, dim_preds, zero_division=0)
        dim_recall = recall_score(dim_labels, dim_preds, zero_division=0)
        print(f"  {dim}: P={dim_precision:.3f}, R={dim_recall:.3f}, F1={dim_f1:.3f}")
    
    return target_accuracy, attitude_accuracy, dimension_f1_micro

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    train_loader, test_loader, tokenizer = get_data_loaders(
        config.data_path,
        config.test_path,
        config.batch_size
    )
    
    model = DebateCommentClassifier().to(device)
    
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
    
    best_score = 0
    
    for epoch in range(config.num_epochs):
        print(f"\nEpoch {epoch+1}/{config.num_epochs}")
        
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        print(f"训练损失: {train_loss:.4f}")
        
        target_acc, attitude_acc, dimension_f1 = evaluate(model, test_loader, device)
        avg_score = (target_acc + attitude_acc + dimension_f1) / 3
        print(f"平均得分: {avg_score:.4f}")
        
        if avg_score > best_score:
            best_score = avg_score
            os.makedirs(config.save_dir, exist_ok=True)
            torch.save(model.state_dict(), config.model_save_path)
            print(f"保存最佳模型，得分: {best_score:.4f}")

if __name__ == "__main__":
    main()
