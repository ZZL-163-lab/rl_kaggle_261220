"""推理入口：跑 4 款练习游戏并打印分数、存截图。

训练代码应该另写 train.py，import Agent 复用决策逻辑，
用 game.get_score() 作为奖励，按 GRPO/PPO 的方式更新策略。
"""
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
    shot_dir = Path('/kaggle/working/shots')
    shot_dir.mkdir(parents=True, exist_ok=True)
    agent = Agent()
    results = {}
    for gid in GAMES:
        results[gid] = run_one_game(agent, gid, EPISODE_MINUTES, shot_dir)
    print('\n===== 汇总 =====')
    for gid, (s, raw) in results.items():
        print(f'  {gid:22s} 归一化={s}  raw={raw}')
    print(f'\n截图在 {shot_dir}/')


if __name__ == "__main__":
    main()
