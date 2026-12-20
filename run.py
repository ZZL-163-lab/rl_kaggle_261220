"""推理入口：跑 4 款练习游戏，自动写日志文件 + 存截图 + 生成下载链接。

训练代码应该另写 train.py，import Agent 复用决策逻辑，
用 game.get_score() 作为奖励，按 GRPO/PPO 的方式更新策略。

用法：
    python -m rl_kaggle_261220.run            # 默认 verbose=True，日志写到 ./agent.log
    python -m rl_kaggle_261220.run --quiet    # 只打印关键动作，不写诊断日志
"""
import argparse
import time
from pathlib import Path

from gga.game import Game

from .agent import Agent
from .config import EPISODE_MINUTES

GAMES = ['off_line', 'asteroid_capitalist', 'blarglike', 'cavebots']


def run_one_game(agent, gid, minutes=EPISODE_MINUTES, shot_dir=None):
    """跑一局游戏，返回 (归一化分数, 原始分数)。"""
    print(f'\n========== 游戏 {gid} ==========')
    game = Game(gid)
    game.initialize({'minutes': minutes})
    n = 0
    while not game.is_terminal():
        obs = game.get_observation()
        act = agent.step(obs, game.tools())
        game.handle_tool(act.tool, act.params)
        n += 1
        if shot_dir and n % 40 == 0 and obs.image:
            (shot_dir / f'{gid}_{n:04d}.jpg').write_bytes(obs.image)
        if n % 200 == 0:
            print(f'  [进度] step={n} elapsed={obs.elapsed_s:.0f}s score={game.get_score()}')
    score = game.get_score()
    raw = game.best_value
    game.stop()
    print(f'==> {gid}: 归一化分数 = {score}  原始 = {raw}')
    return score, raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quiet", action="store_true", help="关闭诊断日志（只打印关键动作）")
    p.add_argument("--log", default="agent.log", help="日志文件路径")
    args = p.parse_args()

    # 工作目录：Kaggle 用 /kaggle/working，本地用当前目录
    work_dir = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
    shot_dir = work_dir / 'shots'
    shot_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / args.log

    start = time.time()
    agent = Agent(verbose=not args.quiet, log_file=str(log_path))
    results = {}
    for gid in GAMES:
        results[gid] = run_one_game(agent, gid, EPISODE_MINUTES, shot_dir)

    agent.close()

    # 汇总
    summary = '\n===== 汇总 ====='
    for gid, (s, raw) in results.items():
        summary += f'\n  {gid:22s} 归一化={s}  raw={raw}'
    summary += f'\n耗时 {time.time()-start:.0f}s'
    print(summary)

    # 日志文件也写一份汇总 + 生成下载链接
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n" + summary + "\n")
    print(f'\n日志文件: {log_path}')
    print(f'截图目录: {shot_dir}/')

    # Kaggle 里生成可点击的下载链接
    try:
        from IPython.display import FileLink, display
        display(FileLink(log_path))
        print('（上面是日志文件下载链接）')
    except Exception:
        pass


if __name__ == "__main__":
    main()
