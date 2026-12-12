"""DLT Analyzer Pro 简洁界面。放在仓库根目录（与 main.py 同级），运行：python new_ui.py"""
import multiprocessing
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dlt_analyzer_pro.ai_backtest import walk_forward_ai_backtest
from dlt_analyzer_pro.database import Database
from dlt_analyzer_pro.predictor import PredictionEngine, next_issue
from dlt_analyzer_pro.updater import OfficialDrawUpdater

BG, INK, MUTED, LINE, RED = "#FAFAF8", "#1D1B19", "#77726C", "#E6E3DE", "#C4182B"
FONT = "Microsoft YaHei UI"
W = 1080


class App:
    def __init__(self, root):
        self.root, self.jobs, self.busy = root, queue.Queue(), False
        self.db = Database()
        self.db.initialize()
        self.tickets, self.result, self.page = [], None, "选号"
        self.status = "正在准备…"
        root.title("大乐透分析")
        root.configure(bg=BG)
        root.resizable(False, False)
        self.cv = tk.Canvas(root, width=W, height=720, bg=BG, highlightthickness=0)
        self.cv.pack()
        self.poll()
        self.generate()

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

    def generate(self):
        def work():
            draws = self.db.all_draws()
            return PredictionEngine().generate(draws, count=5) if draws else []

        def done(tickets):
            self.tickets = tickets
            if not tickets:
                self.status = "还没有开奖数据，请点右下角“更新开奖数据”。"

        self.run("正在生成号码…", work, done)

    def update_data(self):
        def done(r):
            self.status = f"数据已更新：新增 {r.added} 期。"
            self.result = None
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
        self.text(60, 40, "大乐透分析", 15, bold=True, anchor="w")
        for x, name in ((720, "选号"), (830, "模型可信度"), (970, "完整版功能")):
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
        self.home() if self.page == "选号" else self.trust()
        self.text(60, 695, self.status, 10, RED, anchor="w")
        self.link(self.text(1020, 695, "更新开奖数据", 10, MUTED, anchor="e"), self.update_data)

    def home(self):
        draws = self.db.all_draws()
        latest = max(draws, key=lambda d: int(d.issue)) if draws else None
        issue = next_issue(latest.issue) if latest else "—"
        self.text(W / 2, 115, f"第 {issue} 期 · 首选一注", 13, MUTED)
        if self.tickets:
            top = self.tickets[0]
            self.balls(W / 2, 200, top.front, top.back, 84, 20)
        self.button(W / 2, 295, "换一组号码", self.generate)
        for i, t in enumerate(self.tickets[1:], 1):
            y = 370 + (i - 1) * 56
            self.cv.create_line(180, y - 28, 900, y - 28, fill=LINE)
            self.link(self.text(200, y, f"第{i + 1}注  ↑", 11, MUTED), lambda i=i: self.promote(i))
            self.balls(W / 2, y, t.front, t.back, 34, 10)
            self.text(880, y, f"{t.score:.1f}", 11, MUTED, anchor="e")
        if latest:
            f = " ".join(f"{n:02d}" for n in latest.front)
            b = " ".join(f"{n:02d}" for n in latest.back)
            self.text(W / 2, 620, f"上期开奖 {latest.issue}：{f} + {b}", 10, MUTED)
        self.text(W / 2, 648, "按历史统计（均衡模式）排序，分数不是中奖概率。", 10, MUTED)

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
