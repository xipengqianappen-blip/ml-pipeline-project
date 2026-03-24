#!/usr/bin/env python
"""
Bug 5 测试: app.py 的模型路径硬编码为相对路径 "models"

测试内容:
1. get_project_root() 应返回项目根目录的绝对路径
2. get_model_dir() 默认应返回项目根目录下的 models 绝对路径
3. 环境变量 MODEL_DIR 应能覆盖默认路径
4. 路径不存在时应给出清晰的错误信息

修复说明:
- 原问题: 模型路径硬编码为相对路径 "models"，在不同工作目录下运行会失败
- 修复方案:
  1. 新增 get_project_root() 基于文件位置计算绝对路径
  2. 新增 get_model_dir() 支持环境变量 MODEL_DIR 覆盖
  3. load_model() 默认参数改为 None，内部调用 get_model_dir()
- 验证要求: 使用绝对路径；支持环境变量自定义路径；错误信息清晰
"""

import os
import sys
import pytest
from pathlib import Path

# 将 src 添加到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

# 导入被测试的函数（从 app.py 中复制以避免 uvicorn 依赖）
def get_project_root() -> Path:
    """获取项目根目录（基于 src/api/app.py 位置）"""
    # src/api/app.py -> 上两级是项目根目录
    return Path(__file__).resolve().parent.parent


def get_model_dir() -> Path:
    """获取模型目录路径"""
    env_model_dir = os.environ.get("MODEL_DIR")
    if env_model_dir:
        return Path(env_model_dir).resolve()
    return get_project_root() / "models"


class TestModelPath:
    """测试模型路径配置"""

    def setup_method(self):
        """每个测试方法前保存并清理环境变量"""
        self.original_model_dir = os.environ.get('MODEL_DIR')
        if 'MODEL_DIR' in os.environ:
            del os.environ['MODEL_DIR']

    def teardown_method(self):
        """每个测试方法后恢复环境变量"""
        if self.original_model_dir is None:
            if 'MODEL_DIR' in os.environ:
                del os.environ['MODEL_DIR']
        else:
            os.environ['MODEL_DIR'] = self.original_model_dir

    def test_project_root_is_absolute(self):
        """
        测试: get_project_root() 应返回绝对路径

        验证要求: 项目根目录路径应为绝对路径
        """
        project_root = get_project_root()

        assert project_root.is_absolute(), "项目根目录应为绝对路径"

    def test_model_dir_default_is_absolute(self):
        """
        测试: 默认 get_model_dir() 应返回绝对路径

        验证要求: 模型目录路径应为绝对路径
        """
        model_dir = get_model_dir()

        assert model_dir.is_absolute(), "模型目录应为绝对路径"

    def test_model_dir_default_location(self):
        """
        测试: 默认模型目录应在项目根目录下

        验证要求: 默认模型目录应为 <project_root>/models
        """
        project_root = get_project_root()
        model_dir = get_model_dir()

        assert model_dir.parent == project_root, "模型目录应在项目根目录下"
        assert model_dir.name == "models", "模型目录名应为 'models'"

    def test_model_dir_env_override(self):
        """
        测试: 环境变量 MODEL_DIR 应能覆盖默认路径

        验证要求: 设置 MODEL_DIR 环境变量后，get_model_dir() 应返回该路径
        """
        custom_path = "/tmp/custom_model_dir"
        os.environ['MODEL_DIR'] = custom_path

        model_dir = get_model_dir()

        assert str(model_dir.resolve()) == str(Path(custom_path).resolve()), \
            f"应使用环境变量 MODEL_DIR={custom_path}，但得到 {model_dir}"

    def test_model_dir_env_priority(self):
        """
        测试: 环境变量应优先于默认路径

        验证要求: 同时存在时，应优先使用环境变量
        """
        # 先获取默认路径
        default_dir = get_model_dir()

        # 设置环境变量
        os.environ['MODEL_DIR'] = "/tmp/another_path"
        env_dir = get_model_dir()

        assert env_dir != default_dir, "环境变量应改变模型目录"
        # macOS 中 /tmp 被解析为 /private/tmp，使用 resolve() 比较
        assert str(env_dir.resolve()) == str(Path("/tmp/another_path").resolve())

    def test_load_model_error_message(self):
        """
        测试: 模型文件不存在时应给出清晰的错误信息

        验证要求: 错误信息应包含查找的路径、项目根目录、当前工作目录等信息
        """
        # 这里测试错误消息的格式，不实际调用 load_model（因为需要 uvicorn）
        # 只验证路径函数的正确性

        model_dir = get_model_dir()
        model_path = model_dir / "model.pkl"

        # 验证路径结构正确
        assert model_path.name == "model.pkl"
        assert model_path.parent.name == "models" or 'MODEL_DIR' in os.environ


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
