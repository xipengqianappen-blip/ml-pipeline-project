"""
Bug 5 修复测试: app.py 的模型路径硬编码为相对路径

修复文件: src/utils.py + src/api/app.py
修复说明:
- 原问题根因: 模型路径硬编码为相对路径 "models"，导致从不同目录启动时找不到模型
- 修复方案: 
  1. 优先使用环境变量 MODEL_DIR（便于生产环境配置）
  2. 默认使用项目根目录下的 models 文件夹（基于 __file__ 位置计算）
  3. 支持通过环境变量灵活配置，符合 12-Factor App 原则
- 验证要求满足: 无论从哪个目录启动服务，都能正确找到模型路径

运行: pytest tests/test_bug5_model_path.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest


class TestBug5ModelPath:
    """
    Bug 5 测试: app.py 的模型路径硬编码为相对路径
    
    验证要求:
    - 默认模型路径应为项目根目录下的 models
    - 环境变量 MODEL_DIR 应能覆盖默认路径
    """
    
    def test_default_model_dir_is_absolute(self):
        """测试: 默认模型路径应为绝对路径"""
        import sys
        
        old_model_dir = os.environ.pop("MODEL_DIR", None)
        try:
            if "src.utils" in sys.modules:
                del sys.modules["src.utils"]
            
            from src.utils import DEFAULT_MODEL_DIR
            
            assert DEFAULT_MODEL_DIR.is_absolute()
            assert DEFAULT_MODEL_DIR.name == "models"
        finally:
            if old_model_dir:
                os.environ["MODEL_DIR"] = old_model_dir
    
    def test_default_model_dir_points_to_project_root(self):
        """测试: 默认模型路径指向项目根目录"""
        import sys
        
        old_model_dir = os.environ.pop("MODEL_DIR", None)
        try:
            if "src.utils" in sys.modules:
                del sys.modules["src.utils"]
            
            from src.utils import DEFAULT_MODEL_DIR
            
            assert "ml-pipeline-project" in str(DEFAULT_MODEL_DIR)
            assert "src" not in DEFAULT_MODEL_DIR.parts[-3:]
        finally:
            if old_model_dir:
                os.environ["MODEL_DIR"] = old_model_dir
    
    def test_model_dir_from_environment_variable(self, monkeypatch):
        """测试: 环境变量 MODEL_DIR 应能覆盖默认路径"""
        import sys
        
        custom_path = "/custom/model/path"
        monkeypatch.setenv("MODEL_DIR", custom_path)
        
        if "src.utils" in sys.modules:
            del sys.modules["src.utils"]
        
        import importlib
        import src.utils as utils_module
        importlib.reload(utils_module)
        
        assert str(utils_module.DEFAULT_MODEL_DIR) == custom_path
    
    def test_get_default_model_dir_function(self):
        """测试: get_default_model_dir 函数返回正确路径"""
        import sys
        
        old_model_dir = os.environ.pop("MODEL_DIR", None)
        try:
            if "src.utils" in sys.modules:
                del sys.modules["src.utils"]
            
            from src.utils import get_default_model_dir
            
            result = get_default_model_dir()
            
            assert result.is_absolute()
            assert result.name == "models"
        finally:
            if old_model_dir:
                os.environ["MODEL_DIR"] = old_model_dir
    
    def test_get_default_model_dir_with_env(self, monkeypatch):
        """测试: 环境变量设置时 get_default_model_dir 返回正确路径"""
        custom_path = "/custom/model/path"
        monkeypatch.setenv("MODEL_DIR", custom_path)
        
        from src.utils import get_default_model_dir
        
        result = get_default_model_dir()
        
        assert str(result) == custom_path
    
    def test_model_dir_not_relative(self):
        """测试: 模型路径不是相对路径"""
        import sys
        
        old_model_dir = os.environ.pop("MODEL_DIR", None)
        try:
            if "src.utils" in sys.modules:
                del sys.modules["src.utils"]
            
            from src.utils import DEFAULT_MODEL_DIR
            
            assert not str(DEFAULT_MODEL_DIR).startswith("./")
            assert not str(DEFAULT_MODEL_DIR).startswith("../")
        finally:
            if old_model_dir:
                os.environ["MODEL_DIR"] = old_model_dir
    
    def test_model_dir_is_path_object(self):
        """测试: 模型路径是 Path 对象"""
        from pathlib import Path
        import sys
        
        old_model_dir = os.environ.pop("MODEL_DIR", None)
        try:
            if "src.utils" in sys.modules:
                del sys.modules["src.utils"]
            
            from src.utils import DEFAULT_MODEL_DIR
            
            assert isinstance(DEFAULT_MODEL_DIR, Path)
        finally:
            if old_model_dir:
                os.environ["MODEL_DIR"] = old_model_dir
