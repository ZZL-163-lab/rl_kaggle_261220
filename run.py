"""推理入口：跑 4 款练习游戏。

跑完后产出（都带时间戳）：
  - agent_<tag>.log        完整日志
  - report_<tag>.html      可视化报告（每步截图 + prompt + 模型输出 + 命令）
  - <tag>_logs.tar.gz      日志 + 截图打包
  - debug_<tag>/           模型每步看到的截图

训练代码应该另写 train.py，import Agent 复用决策逻辑，
用 game.get_score() 作为奖励，按 GRPO/PPO 的方式更新策略。

用法（notebook 里，不用命令行参数）：
    from rl_kaggle_261220.run import main
    main()                          # verbose=True
    main(verbose=False)             # 只打印关键动作
    main(log_dir="/kaggle/working") # 指定输出目录
"""
import base64
import html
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


def export_logs(log_path, shot_dir, tag, extra_paths=None):
    """把日志 + 截图 + 报告打包成一个 tar.gz，返回 tar 路径。"""
    tar_path = log_path.parent / f'{tag}_logs.tar.gz'
    with tarfile.open(tar_path, 'w:gz') as tar:
        if log_path.exists():
            tar.add(log_path, arcname=log_path.name)
        if shot_dir and shot_dir.exists():
            tar.add(shot_dir, arcname='shots')
        for p in (extra_paths or []):
            if p and p.exists():
                tar.add(p, arcname=p.name)
    return tar_path


def build_report(agent, report_path):
    """把 agent.debug_records 生成自包含 HTML 报告（截图 base64 嵌入，单文件可打开）。"""
    records = agent.debug_records
    if not records:
        print('[报告] 没有 VLM 决策记录，跳过 HTML 报告')
        return None

    blocks = []
    for r in records:
        img_html = ""
        if r.get("shot") and agent.debug_dir:
            shot_path = agent.debug_dir / r["shot"]
            if shot_path.exists():
                b64 = base64.b64encode(shot_path.read_bytes()).decode()
                img_html = f'<img src="data:image/png;base64,{b64}" alt="{r["shot"]}"/>'
        prompt = html.escape(str(r.get("prompt", "")))
        raw = html.escape(str(r.get("raw", "")))
        cmd = html.escape(str(r.get("cmd", "")))
        blocks.append(
            f'<div class="rec"><h2>Step {r["step"]} @ {r["el"]:.1f}s '
            f'<span class="lat">(VLM {r.get("lat", 0):.1f}s)</span></h2>{img_html}'
            f'<div class="cols">'
            f'<div class="col"><h3>Prompt（模型看到的文字）</h3><pre>{prompt}</pre></div>'
            f'<div class="col"><h3>模型原始输出</h3><pre>{raw}</pre></div>'
            f'<div class="col"><h3>解析后的命令</h3><pre>{cmd}</pre></div>'
            f'</div></div>'
        )

    page = (
        '<!DOCTYPE html><html><head><meta charset="utf-8"><title>Agent 调试报告</title>'
        '<style>'
        'body{font-family:-apple-system,Segoe UI,sans-serif;margin:20px;background:#f5f5f5;}'
        'h1{color:#333;}'
        '.rec{background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px;margin:16px 0;}'
        '.rec h2{margin-top:0;}'
        '.rec img{max-width:400px;border:1px solid #ccc;border-radius:4px;display:block;margin:8px 0;}'
        '.lat{color:#888;font-size:0.8em;}'
        '.cols{display:flex;gap:16px;flex-wrap:wrap;}'
        '.col{flex:1;min-width:250px;background:#fafafa;border-radius:4px;padding:8px;}'
        '.col h3{margin-top:0;font-size:0.9em;color:#555;}'
        'pre{white-space:pre-wrap;word-break:break-word;font-size:12px;margin:4px 0;}'
        '</style></head><body>'
        f'<h1>Agent 调试报告（{len(records)} 次 VLM 决策）</h1>'
        + ''.join(blocks) + '</body></html>'
    )
    report_path.write_text(page, encoding='utf-8')
    print(f'[报告] 已生成 {report_path}（{len(records)} 次决策）')
    return report_path


def main(verbose=True, log_dir=None):
    """跑 4 款游戏，产出日志、截图、可视化报告、tar.gz。"""
    work_dir = Path(log_dir) if log_dir else _pick_work_dir()
    work_dir.mkdir(parents=True, exist_ok=True)
    shot_dir = work_dir / 'shots'
    shot_dir.mkdir(parents=True, exist_ok=True)

    tag = time.strftime('%Y%m%d_%H%M%S')
    log_path = work_dir / f'agent_{tag}.log'
    debug_dir = work_dir / f'debug_{tag}'

    start = time.time()
    agent = Agent(verbose=verbose, log_file=str(log_path), debug_dir=str(debug_dir))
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
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n" + summary + "\n")

    # 可视化报告
    report_path = work_dir / f'report_{tag}.html'
    build_report(agent, report_path)

    # 打包
    tar_path = export_logs(log_path, shot_dir, tag, extra_paths=[report_path, debug_dir])
    print(f'\n日志文件: {log_path}')
    print(f'可视化报告: {report_path}')
    print(f'打包文件: {tar_path}')
    print(f'截图目录: {shot_dir}/')

    # 下载链接
    try:
        from IPython.display import FileLink, display
        display(FileLink(report_path))
        print('（点上面链接下载可视化报告 HTML）')
        display(FileLink(tar_path))
        print('（点上面链接下载全部打包 tar.gz）')
    except Exception:
        print('（FileLink 不可用，请用右侧 Files 面板下载 HTML / tar.gz）')

    # 日志尾部预览
    try:
        print('\n===== 日志尾部预览 =====')
        lines = log_path.read_text(encoding='utf-8').splitlines()
        print('\n'.join(lines[-40:]))
    except Exception:
        pass


if __name__ == "__main__":
    main()
