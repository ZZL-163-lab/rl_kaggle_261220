"""gaming_agent：GGA 通用游戏智能体推理框架（多文件版）。

结构：
    config.py    常量/超参
    protocol.py  键名 + 说明书解析 + 动作校验
    vision.py    画面签名 + 裁剪 + 按钮检测
    command.py   命令语言解析 + 编译
    controls.py  菜单逃脱 + 卡死自救
    coach.py     后台教练
    backend.py   模型后端 + JSON 桥接
    agent.py     主 Agent
    run.py       推理入口

用法：
    from gaming_agent import Agent
    agent = Agent()
    act = agent.step(obs, tools)
"""
from .agent import Agent

__all__ = ["Agent"]
