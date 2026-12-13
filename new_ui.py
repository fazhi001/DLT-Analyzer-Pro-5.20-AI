"""DLT Analyzer Pro 简洁界面。放在仓库根目录（与 main.py 同级），运行：python new_ui.py"""
import json
import multiprocessing
import queue
import random
import re
import subprocess
import sys
import threading
import tkinter as tk
from collections import Counter
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dlt_analyzer_pro.ticket_review import review_line
from dlt_analyzer_pro import competition
from dlt_analyzer_pro.ai_engine import AIPredictionSystem
from dlt_analyzer_pro.ai_settings import load_ai_settings
from dlt_analyzer_pro.ai_types import AIConfig
from dlt_analyzer_pro.ai_backtest import walk_forward_ai_backtest
from dlt_analyzer_pro.bootstrap import initialize_application
from dlt_analyzer_pro.predictor import Prediction, PredictionEngine, next_issue
from dlt_analyzer_pro.updater import OfficialDrawUpdater

BG, INK, MUTED, LINE, RED = "#F2F6FA", "#142C44", "#51697E", "#D7E2EC", "#116D68"
FONT = "Microsoft YaHei UI"
W = 1080
SAVE = Path.home() / ".dlt_my_numbers.json"


def parse(text, top):
    """把“3, 11 25”这类输入变成号码集合，忽略超出范围的内容。"""
    cleaned = "".join(c if c.isdigit() else " " for c in text)
    return {int(x) for x in cleaned.split() if 1 <= int(x) <= top}


def understand(text):
    """读懂一句话：胆 3 和 11，不要 5、7，来八注。号码只针对前区。"""
    words = {c: i for i, c in enumerate("一二三四五六七八九十", 1)} | {"两": 2}
    count, keep, drop = 5, set(), set()
    m = re.search(r"(\d+|[一二两三四五六七八九十])\s*注", text)
    if m:
        count = words.get(m[1]) or int(m[1])
        text = text[:m.start()] + text[m.end():]
    parts = re.split(r"(不要|不选|排除|去掉|杀|胆码|胆|固定|必选|要)", text)
    for word, tail in zip(parts[1::2], parts[2::2]):
        target = drop if word in ("不要", "不选", "排除", "去掉", "杀") else keep
        target |= parse(tail, 35)
    avoid = not re.search("不避|不用避|允许热门", text)
    return min(max(count, 1), 10), keep, drop, avoid


def is_win(f, b):
    return f >= 3 or (f == 2 and b >= 1) or (f == 1 and b == 2) or b == 2


def popular(front):
    """很多人爱选的形态：全是日期号、三连号、等差。避开它们不改变中奖概率。"""
    f = sorted(front)
    steps = [b - a for a, b in zip(f, f[1:])]
    triple = any(steps[i] == steps[i + 1] == 1 for i in range(len(steps) - 1))
    return f[-1] <= 31 or triple or len(set(steps)) == 1


def smart_pick(pool, keep, drop, avoid, count=5):
    keep = sorted(keep)[:4]
    picked, seen = [], set()
    pool = list(pool)
    # 先要求各注差异大；凑不够 5 注再放宽
    for limit, p in [(limit, p) for limit in (2, 4, 5) for p in pool]:
        rest = [n for n in p.front if n not in keep]
        front = tuple(sorted(keep + random.sample(rest, 5 - len(keep))))
        if (front, p.back) in seen or drop & set(front) or (avoid and popular(front)):
            continue
        # 加了胆码的组合已不是引擎原来的那一注，分数记为 0（界面显示为“—”）
        score = p.score if front == tuple(sorted(p.front)) else 0
        # 各注之间尽量分散
        if any(len(set(front) - set(keep) & set(q.front)) > limit for q in picked):
            continue
        seen.add((front, p.back))
        picked.append(Prediction(front, p.back, score, p.strategy))
        if len(picked) == count:
            break
    return picked


def load_saved():
    try:
        return json.loads(SAVE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class App:
    def __init__(self, root):
        self.root, self.jobs, self.busy = root, queue.Queue(), False
        self.db = initialize_application()
        self.tickets, self.result, self.page = [], None, "选号"
        self.status = "正在准备…"
        self.league = None
        root.title("大乐透分析 6.0 · 智能分析中心")
        root.configure(bg=BG)
        root.resizable(False, False)
        self.cv = tk.Canvas(root, width=W, height=720, bg=BG, highlightthickness=0)
        self.cv.pack()
        self.say = tk.StringVar()
        self.saved = load_saved()
        self.poll()
        self.startup()

    def startup(self):
        def work():
            try:
                OfficialDrawUpdater(self.db).update()
                return ""
            except Exception:
                return "没能自动更新，先用本地数据。"

        def done(note):
            note = self.reminder() or note
            self.root.after(200, lambda: self.generate(note))

        self.run("正在检查最新开奖…", work, done)

    # ---------- 后台任务（界面不卡住） ----------
    def run(self, label, work, done):
        if self.busy:
            return
        self.busy, self.status = True, label
        self.render()

        def target():
            try:
                self.jobs.put((done, work(), None))
            except Exception as exc:
                self.jobs.put((done, None, exc))

        threading.Thread(target=target, daemon=True).start()

    def poll(self):
        try:
            done, value, error = self.jobs.get_nowait()
            self.busy, self.status = False, f"出错了：{error}" if error else ""
            if not error:
                done(value)
            self.render()
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def reminder(self):
        draws = {str(d.issue): d for d in self.db.all_draws()}
        done = [i for i in self.saved if i in draws]
        if not done:
            return ""
        issue = max(done, key=int)
        d = draws[issue]
        hits = [(len(set(f) & set(d.front)), len(set(b) & set(d.back))) for f, b in self.saved[issue]]
        wins = sum(is_win(*h) for h in hits)
        best = max(hits, key=lambda h: (is_win(*h), sum(h)))
        return f"第 {issue} 期已开奖：{len(hits)} 注里 {wins} 注达到中奖条件，最好的中前 {best[0]} 后 {best[1]}。"

    def generate(self, note="", deep=False):
        count, keep, drop, avoid = understand(self.say.get())
        if len(keep) > 4 or keep & drop:
            self.status = "胆码最多 4 个，且不能同时出现在排除号码里。"
            self.render()
            return

        def work():
            draws = self.db.all_draws()
            if not draws:
                return [], "", None
            if not deep:
                pool = PredictionEngine().generate(draws, count=200)
                return smart_pick(pool, keep, drop, avoid, count), "", None
            config = self.ai_config()
            league = competition.evaluate(draws, config)
            pool, report = AIPredictionSystem(competition.deploy(config, league)).predict(draws)
            front, back = report.front_model_share, report.back_model_share
            if front or back:
                info = f"AI 选号完成：模型占比 前区 {front:.0%}、后区 {back:.0%}。"
            else:
                info = "AI 选号完成：模型没通过验证，本次占比为 0，按基线生成。"
            return smart_pick(pool, keep, drop, avoid, count), info, league

        def done(value):
            tickets, info, league = value
            if league is not None:
                self.league = league
            self.tickets = tickets
            self.status = info or note
            if not tickets:
                self.status = "没有符合条件的号码：请减少限制，或先更新开奖数据。"

        self.run("AI 正在计算，可能要几分钟…" if deep else "正在生成号码…", work, done)

    def save_tickets(self, issue):
        if not self.tickets:
            return
        self.saved[str(issue)] = [[list(t.front), list(t.back)] for t in self.tickets]
        try:
            SAVE.write_text(json.dumps(self.saved), encoding="utf-8")
            self.status = f"已记下第 {issue} 期的 {len(self.tickets)} 注，开奖后到“我的号码”对奖。"
        except OSError as exc:
            self.status = f"保存失败：{exc}"
        self.render()

    def update_data(self):
        def done(r):
            self.status = f"数据已更新：新增 {r.added} 期。"
            self.result = self.league = None
            self.root.after(200, self.generate)

        self.run("正在获取开奖数据…", lambda: OfficialDrawUpdater(self.db).update(), done)

    def evaluate(self):
        def work():
            return walk_forward_ai_backtest(self.db.all_draws(), periods=100)

        def done(result):
            self.result = result

        self.run("正在回测最近 100 期，可能需要几分钟…", work, done)

    # ---------- 绘制 ----------
    def text(self, x, y, s, size=11, color=INK, bold=False, anchor="center"):
        return self.cv.create_text(x, y, text=s, fill=color, anchor=anchor,
                                   font=(FONT, -round(size * 1.33), "bold" if bold else "normal"))

    def link(self, item, command):
        self.cv.tag_bind(item, "<Button-1>", lambda e: command())
        self.cv.tag_bind(item, "<Enter>", lambda e: self.cv.config(cursor="hand2"))
        self.cv.tag_bind(item, "<Leave>", lambda e: self.cv.config(cursor=""))

    def button(self, x, y, label, command):
        tag = f"btn{x}_{y}"
        for dx in (-70, 70):
            self.cv.create_oval(x + dx - 21, y - 21, x + dx + 21, y + 21, fill=RED, outline=RED, tags=tag)
        self.cv.create_rectangle(x - 70, y - 21, x + 70, y + 21, fill=RED, outline=RED, tags=tag)
        self.cv.create_text(x, y, text=label, fill="white", font=(FONT, -15, "bold"), tags=tag)
        self.link(tag, command)

    def balls(self, cx, y, front, back, size, gap):
        nums = [(n, "#F5B83D", "#231A05") for n in front] + [None] + [(n, "#1F5AB8", "white") for n in back]
        x = cx - (7 * size + 6 * gap + 2 * gap) / 2
        for item in nums:
            if item is None:
                x += 2 * gap
                continue
            n, fill, ink = item
            self.cv.create_oval(x, y - size / 2, x + size, y + size / 2, fill=fill, outline=fill)
            self.text(x + size / 2, y, f"{n:02d}", int(size * .28), ink, True)
            x += size + gap

    def nav(self):
        self.text(60, 40, "大乐透分析   /   6.0", 15, bold=True, anchor="w")
        for x, name in ((410, "分析中心"), (570, "选号"), (710, "我的号码"), (840, "模型可信度"), (975, "完整版功能")):
            on = name == self.page
            item = self.text(x, 40, name, 11, INK if on else MUTED, on)
            if on:
                self.cv.create_line(x - 30, 58, x + 30, 58, fill=RED, width=3)
            self.link(item, self.open_full if name == "完整版功能" else lambda n=name: self.show(n))

    def show(self, page):
        self.page = page
        self.render()

    def open_full(self):
        args = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, str(Path(__file__).resolve())]
        subprocess.Popen(args + ["--full"])

    def promote(self, i):
        self.tickets[0], self.tickets[i] = self.tickets[i], self.tickets[0]
        self.render()

    def render(self):
        self.cv.delete("all")
        self.cv.config(cursor="")
        self.nav()
        {"分析中心": self.dashboard, "选号": self.home, "我的号码": self.mine, "模型可信度": self.trust}[self.page]()
        self.text(60, 695, self.status, 10, RED, anchor="w")
        self.link(self.text(1020, 695, "更新开奖数据", 10, MUTED, anchor="e"), self.update_data)

    def home(self):
        draws = self.db.all_draws()
        latest = max(draws, key=lambda d: int(d.issue)) if draws else None
        issue = next_issue(latest.issue) if latest else "—"
        self.text(W / 2, 100, f"第 {issue} 期 · 首选一注", 13, MUTED)
        if self.tickets:
            top = self.tickets[0]
            self.balls(W / 2, 175, top.front, top.back, 80, 20)
            odd = sum(n % 2 for n in top.front)
            again = len(set(top.front) & set(latest.front)) if latest else 0
            self.text(W / 2, 236, f"前区和值 {sum(top.front)}　奇偶 {odd}:{5 - odd}　和上期重号 {again} 个", 11, MUTED)
        self.button(W / 2 - 200, 285, "换一组号码", self.generate)
        self.button(W / 2, 285, "AI 深度选号", lambda: self.generate(deep=True))
        self.button(W / 2 + 200, 285, "记下这几注", lambda: self.save_tickets(issue))
        self.text(270, 338, "想怎么选", 11, MUTED, anchor="e")
        entry = tk.Entry(self.cv, textvariable=self.say, width=52, relief="solid", bd=1)
        entry.bind("<Return>", lambda e: self.generate())
        self.cv.create_window(285, 338, window=entry, anchor="w")
        self.text(810, 338, "例：胆3和11，不要5，来8注", 9, MUTED, anchor="w")
        others = self.tickets[1:]
        step = min(50, 225 // max(len(others), 1))
        for i, t in enumerate(others, 1):
            y = 385 + (i - 1) * step
            self.link(self.text(200, y, f"第{i + 1}注  ↑", 10, MUTED), lambda i=i: self.promote(i))
            self.balls(W / 2, y, t.front, t.back, min(32, step - 3), 10)
            self.text(880, y, f"{t.score:.1f}" if t.score else "—", 10, MUTED, anchor="e")
        if latest:
            f = " ".join(f"{n:02d}" for n in latest.front)
            b = " ".join(f"{n:02d}" for n in latest.back)
            self.text(W / 2, 620, f"上期开奖 {latest.issue}：{f} + {b}", 10, MUTED)
        self.text(W / 2, 650, "开奖是随机的，任何选法都不提高中奖概率。", 10, MUTED)

    def mine(self):
        draws = {str(d.issue): d for d in self.db.all_draws()}
        rows = [(issue, t) for issue in sorted(self.saved, key=int, reverse=True) for t in self.saved[issue]]
        if not rows:
            self.text(W / 2, 300, "还没有记下号码。到“选号”页点“记下这几注”。", 13, MUTED)
        if rows:
            wins = sum(is_win(len(set(f) & set(draws[i].front)), len(set(b) & set(draws[i].back)))
                       for i, (f, b) in rows if i in draws)
            top = Counter(n for _, (f, _b) in rows for n in f).most_common(5)
            self.text(W / 2, 90, f"记录 {len(self.saved)} 期 {len(rows)} 注　按每注 2 元计 {len(rows) * 2} 元　"
                      f"达到中奖条件 {wins} 注", 13, bold=True)
            self.text(W / 2, 118, "前区常选：" + "  ".join(f"{n:02d}（{c}次）" for n, c in top), 11, MUTED)
            self.text(W / 2, 620, review_line(self.saved, draws), 11, bold=True)
        for i, (issue, (front, back)) in enumerate(rows[:10]):
            y = 165 + i * 47
            d = draws.get(issue)
            self.text(100, y, f"第 {issue} 期", 11, MUTED, anchor="w")
            self.balls(W / 2 - 40, y, front, back, 32, 10)
            result = f"中 前{len(set(front) & set(d.front))} 后{len(set(back) & set(d.back))}" if d else "未开奖"
            self.text(980, y, result, 12, INK if d else MUTED, bool(d), anchor="e")
        self.text(W / 2, 650, "统计包含手动筛选的号码，仅供复盘。奖级和奖金以体彩官方公布为准。", 10, MUTED)

    @staticmethod
    def ai_config():
        names = {f.name for f in fields(AIConfig)}
        options = {k: v for k, v in load_ai_settings().items() if k in names}
        options.update(simulations=200_000, prediction_count=60)
        return AIConfig(**options)

    def compete(self):
        def work():
            return competition.evaluate(self.db.all_draws(), self.ai_config(), refresh=True)

        def done(result):
            self.league = result
            self.status = "评估已保存。AI 深度选号会自动复用相同数据和配置的结果。"

        self.run("正在逐期训练六种模型，首次评估可能需要几分钟…", work, done)

    def dashboard(self):
        r = self.league
        self.text(60, 105, "模型竞争与误差分析", 19, bold=True, anchor="w")
        self.button(915, 105, "重新评估" if r else "开始评估", self.compete)
        if not r or not r.rankings:
            self.text(W / 2, 275, "前区与后区分别评估，未通过验证时使用均匀基线", 16, bold=True)
            self.text(W / 2, 325, r.guard_notes[0] if r else
                      "点击开始评估，或在选号页运行 AI 深度选号。首次训练耗时较长。", 11, MUTED)
            return
        for i, (title, zone) in enumerate((("前区", "front"), ("后区", "back"))):
            x = 60 + i * 490
            self.cv.create_rectangle(x, 153, x + 470, 278, fill="white", outline=LINE)
            share = getattr(r, zone + "_model_share")
            skill = getattr(r, zone + "_bss")
            uncertainty = getattr(r, zone + "_uncertainty")
            self.text(x + 20, 180, title + " · 实际模型占比", 11, MUTED, anchor="w")
            self.text(x + 20, 230, f"{share:.1%}", 24, RED, True, "w")
            self.text(x + 200, 209, f"留出集 BSS   {skill:+.2%}", 11, anchor="w")
            self.text(x + 200, 239, f"模型分歧       {uncertainty:.2%}", 11, MUTED, anchor="w")
        xs = (170, 390, 565, 750, 920)
        for x, label in zip(xs, ("模型", "前区误差", "后区误差", "前区实际权重", "后区实际权重")):
            self.text(x, 310, label, 11, MUTED, True)
        for i, row in enumerate(r.rankings):
            y = 350 + i * 38
            self.cv.create_line(60, y - 18, 1020, y - 18, fill=LINE)
            fw = r.front_weights[row.model_name] * r.front_model_share
            bw = r.back_weights[row.model_name] * r.back_model_share
            for x, value in zip(xs, (row.label, f"{row.front_brier:.5f}", f"{row.back_brier:.5f}",
                                     f"{fw:.2%}", f"{bw:.2%}")):
                self.text(x, y, value, 11, RED if x >= 750 else INK)
        self.text(60, 597, "选权期 Brier 误差越低越好。留出集 BSS 为正表示候选组合优于均匀基线。", 11, anchor="w")
        self.text(60, 632, f"滚动评估 {r.periods} 期   /   {r.generated_at}   /   剩余权重归均匀基线，历史表现不保证未来结果。", 10, MUTED, anchor="w")

    def trust(self):
        r = self.result
        zones = [r.front_evaluation, r.back_evaluation] if r else []
        if not r:
            title = "模型比随便选强吗？"
        elif any(z.bss_ci_lower > 0 for z in zones):
            title = "部分区域略强于随机，仍需继续观察"
        else:
            title = "没有看出模型比随便选强"
        self.text(W / 2, 135, title, 24, bold=True)
        self.text(W / 2, 185, "每买 100 注，一共能猜中几个号码", 12, MUTED)
        for i, name in enumerate(("前区", "后区")):
            y = 300 + i * 160
            self.cv.create_line(100, y - 75, 980, y - 75, fill=LINE)
            self.text(170, y, name, 17, bold=True)
            model = f"{zones[i].model_hit_average * 100:.0f}" if r else "—"
            rand = f"{zones[i].random_hit_average * 100:.0f}" if r else "—"
            for x, label, value, color in ((420, "用模型选", model, RED), (680, "随便选", rand, MUTED)):
                self.text(x, y - 42, label, 11, MUTED)
                self.text(x, y + 15, value, 48, color, True)
        self.button(W / 2, 615, "开始评估", self.evaluate)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--full" in sys.argv:
        sys.argv.remove("--full")
        from dlt_analyzer_pro.cli import main
        raise SystemExit(main())
    window = tk.Tk()
    App(window)
    window.mainloop()
