# 配置文件
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

class Config:
    # 数据配置
    data_path = 'data/train_data.csv'
    test_path = 'data/test_data.csv'
    
    # 模型配置
    model_name = './models/bert-base-chinese'
    max_length = 512
    batch_size = 16
    
    # 训练配置
    learning_rate = 2e-5
    num_epochs = 10
    warmup_ratio = 0.1
    weight_decay = 0.01
    
    # 分类标签
    # 评价对象
    target_labels = ['正方', '反方', '双方']
    # 评价态度
    attitude_labels = ['赞扬', '批评', '客观描述', '疑惑']
    # 评价维度
    dimension_labels = ['辩题阐释', '逻辑推论', '引用事实', '攻防交锋', '论证策略', '改进建议', '补充说明']
    
    # 保存配置
    save_dir = 'output'
    model_save_path = 'output/model.pt'
    
config = Config()
