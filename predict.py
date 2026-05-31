import torch
from transformers import AutoTokenizer
from config import config
from model import DebateCommentClassifier

# 加载模型和tokenizer
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    
    # 加载模型
    model = DebateCommentClassifier()
    model.load_state_dict(torch.load(config.model_save_path, map_location=device))
    model.to(device)
    model.eval()
    
    return model, tokenizer, device

# 预测函数
def predict(comment, model, tokenizer, device):
    # 编码文本
    encoding = tokenizer(
        comment,
        max_length=config.max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    # 移动数据到设备
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    # 预测
    with torch.no_grad():
        target_logits, attitude_logits, dimension_logits = model(input_ids, attention_mask)
    
    # 获取预测结果
    target_idx = torch.argmax(target_logits, dim=1).item()
    attitude_idx = torch.argmax(attitude_logits, dim=1).item()
    dimension_idx = torch.argmax(dimension_logits, dim=1).item()
    
    # 转换为标签
    target = config.target_labels[target_idx]
    attitude = config.attitude_labels[attitude_idx]
    dimension = config.dimension_labels[dimension_idx]
    
    return {
        '评价对象': target,
        '评价态度': attitude,
        '评价维度': dimension
    }

# 示例使用
if __name__ == "__main__":
    # 加载模型
    model, tokenizer, device = load_model()
    
    # 示例评论
    example_comment = "正方的论证逻辑清晰，引用了大量数据支持自己的观点，值得赞扬。"
    
    # 预测
    result = predict(example_comment, model, tokenizer, device)
    
    # 打印结果
    print("预测结果:")
    for key, value in result.items():
        print(f"{key}: {value}")
