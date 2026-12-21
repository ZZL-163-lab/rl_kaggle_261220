"""推理入口：跑 4 款练习游戏，日志带时间戳写文件，跑完打包成 tar.gz 方便下载。

训练代码应该另写 train.py，import Agent 复用决策逻辑，
用 game.get_score() 作为奖励，按 GRPO/PPO 的方式更新策略。

用法（notebook 里，不用命令行参数）：
    from rl_kaggle_261220.run import main
    main()                          # verbose=True，日志写文件 + 打包下载

    main(verbose=False)             # 只打印关键动作
    main(log_dir="/kaggle/working") # 指定输出目录
"""
import shutil
import tarfile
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


def _pick_work_dir():
    """Kaggle 用 /kaggle/working，本地用当前目录。"""
    return Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')


def export_logs(log_path, shot_dir, tag):
    """把日志 + 截图打包成一个 tar.gz，返回 tar 路径。"""
    tar_path = log_path.parent / f'{tag}_logs.tar.gz'
    with tarfile.open(tar_path, 'w:gz') as tar:
        if log_path.exists():
            tar.add(log_path, arcname=log_path.name)
        if shot_dir and shot_dir.exists():
            tar.add(shot_dir, arcname='shots')
    return tar_path


def main(verbose=True, log_dir=None):
    """跑 4 款游戏，写带时间戳的日志，跑完打包日志+截图供下载。"""
    work_dir = Path(log_dir) if log_dir else _pick_work_dir()
    work_dir.mkdir(parents=True, exist_ok=True)
    shot_dir = work_dir / 'shots'
    shot_dir.mkdir(parents=True, exist_ok=True)

    # 日志文件名带时间戳，多次运行不互相覆盖
    tag = time.strftime('%Y%m%d_%H%M%S')
    log_path = work_dir / f'agent_{tag}.log'

    start = time.time()
    agent = Agent(verbose=verbose, log_file=str(log_path))
    results = {}
    for gid in GAMES:
        results[gid] = run_one_game(agent, gid, EPISODE_MINUTES, shot_dir)

    agent.close()

    # 汇总（同时写进日志文件和屏幕）
    summary = '\n===== 汇总 ====='
    for gid, (s, raw) in results.items():
        summary += f'\n  {gid:22s} 归一化={s}  raw={raw}'
    summary += f'\n耗时 {time.time()-start:.0f}s'
    print(summary)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n" + summary + "\n")

    # 打包日志 + 截图
    tar_path = export_logs(log_path, shot_dir, tag)
    print(f'\n日志文件: {log_path}')
    print(f'打包文件: {tar_path}')
    print(f'截图目录: {shot_dir}/')

    # 多种下载方式：优先 FileLink，失败给手动指引
    try:
        from IPython.display import FileLink, display
        display(FileLink(tar_path))
        print('（点上面链接下载打包的日志+截图 tar.gz）')
    except Exception:
        print('（FileLink 不可用，请用右侧 Files 面板下载上面的 tar.gz 文件）')

    # 额外把日志最后 40 行打印到屏幕，保证 notebook cell 输出里也保留一份
    try:
        print('\n===== 日志尾部预览 =====')
        lines = log_path.read_text(encoding='utf-8').splitlines()
        print('\n'.join(lines[-40:]))
    except Exception:
        pass


if __name__ == "__main__":
    main()
