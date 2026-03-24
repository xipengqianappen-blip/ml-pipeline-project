"""
工具函数模块
Utility Functions Module
"""

import os
from pathlib import Path


def get_default_model_dir() -> Path:
    """
    获取默认模型目录路径
    
    修复说明:
    - 原问题根因: 模型路径硬编码为相对路径 "models"，导致从不同目录启动时找不到模型
    - 修复方案: 
      1. 优先使用环境变量 MODEL_DIR（便于生产环境配置）
      2. 默认使用项目根目录下的 models 文件夹（基于此文件位置计算）
      3. 支持通过环境变量灵活配置，符合 12-Factor App 原则
    - 验证要求满足: 无论从哪个目录启动服务，都能正确找到模型路径
    """
    env_model_dir = os.environ.get("MODEL_DIR")
    if env_model_dir:
        return Path(env_model_dir)
    
    current_file = Path(__file__).resolve()
    project_root = current_file.parent.parent
    return project_root / "models"


DEFAULT_MODEL_DIR = get_default_model_dir()
