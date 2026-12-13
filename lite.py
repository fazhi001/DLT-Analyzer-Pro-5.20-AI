"""DLT 7 Lite desktop entry point."""
import logging
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from dlt_analyzer_pro.lite import prepare, snapshot, sync
from dlt_analyzer_pro.paths import ensure_app_dirs

BG, INK, MUTED, GREEN = "#F2F5F3", "#142E30", "#51696C", "#006E62"


class App:
    def __init__(self, root, offline=False):
        self.root = root
        root.title("大乐透  ·  轻量版 7.1")
        root.resizable(False, False)
        self.view = tk.Canvas(root, width=720, height=545, bg=BG, highlightthickness=0)
        self.view.pack()
        self.data = None
        self.detail = self.busy = False
        self.state = "正在读取本地记录"
        self.events = queue.Queue()
        self.timer = None
        self.button = tk.Button(root, text="同步并分析", font=("Microsoft YaHei UI", -15, "bold"),
                                fg="white", bg=GREEN, activebackground="#07544D",
                                activeforeground="white", relief="flat", bd=0,
                                cursor="hand2", command=self.start)
        self.more = tk.Button(root, text="查看依据  ↓", command=self.toggle,
                              fg=GREEN, bg="white", activebackground="white",
                              relief="flat", bd=0, cursor="hand2", font=("Microsoft YaHei UI", -14))
        root.bind("<F5>", lambda _: self.start())
        self.paint()
        if not offline:
            self.start()
            self.poll()

    def start(self):
        if self.busy:
            return
        if self.timer:
            self.root.after_cancel(self.timer)
            self.timer = None
        self.busy = True
        self.state = "正在同步中国体彩网"
        self.paint()

        def work():
            try:
                db = prepare()
                self.events.put((snapshot(db), "正在同步中国体彩网", True))
                self.events.put((sync(db), "已同步中国体彩网", False))
            except Exception:
                self.events.put((None, "同步失败 · 仅显示本地数据" if self.data or not self.events.empty()
                                 else "加载失败 · 请检查本地数据", False))
                try:
                    logging.basicConfig(filename=ensure_app_dirs() / "logs" / "lite.log",
                                        encoding="utf-8", format="%(asctime)s %(message)s")
                    logging.exception("更新失败")
                except OSError:
                    pass
        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        while not self.events.empty():
            data, self.state, self.busy = self.events.get_nowait()
            if data:
                self.data = data
            if not self.busy:
                self.timer = self.root.after(3600000, self.start)
            self.paint()
        self.root.after(120, self.poll)

    def toggle(self):
        self.detail = not self.detail
        self.paint()

    def text(self, x, y, value, size=15, color=INK, bold=False, anchor="w"):
        self.view.create_text(x, y, text=value, fill=color, anchor=anchor,
                              font=("Microsoft YaHei UI", -size, "bold" if bold else "normal"))

    def paint(self):
        c = self.view
        c.delete("all")
        self.text(36, 39, "大乐透", 23, bold=True)
        self.text(127, 41, "LITE   /   7.1", 13, GREEN, True)
        self.text(684, 40, self.state, 14, MUTED, anchor="e")
        c.create_rectangle(32, 80, 688, 345, fill=INK, outline="")
        self.text(60, 114, "下一期参考组合" if self.state.startswith("已同步") else "本地参考组合",
                  18, "white", True)
        self.button.configure(state="disabled" if self.busy else "normal",
                              text="同步中…" if self.busy else "同步并分析")
        c.create_window(586, 295, window=self.button, width=145, height=44)
        self.more.place_forget()
        if not self.data:
            self.text(60, 190, "正在准备历史数据…" if self.busy else "未能加载数据，请重试。", 17, "white")
            return
        issue, count, result, reviews = self.data
        self.text(658, 114, f"截至 {issue} 期   /   共 {count} 期", 14, "#C1D8D4", anchor="e")
        for i, n in enumerate(result["front"]["numbers"] + result["back"]["numbers"]):
            x = 100 + 82 * i + (28 if i >= 5 else 0)
            color = "#F9D484" if i < 5 else "#90E2D4"
            c.create_oval(x-32, 166, x+32, 230, fill=color, outline="")
            self.text(x, 198, f"{n:02d}", 26, INK, True, "center")
        active = [label for k, label in (("front", "前区"), ("back", "后区")) if result[k]["enabled"]]
        self.text(60, 284, "、".join(active) + "启用加权模型" if active else "均匀随机", 17, "white", True)
        self.text(60, 311, "本期结果固定，重复同步不会换号。" if active else
                  "尚无可靠优势，同一期同步不会换号。", 14, "#C1D8D4")
        c.create_rectangle(32, 363, 688, 485, fill="white", outline="")
        self.text(58, 395, "自动复盘", 17, bold=True)
        self.more.configure(text="收起依据  ↑" if self.detail else "查看依据  ↓")
        self.more.place(x=551, y=377, width=115, height=36)
        if reviews:
            last, front, back = reviews[0]
            self.text(58, 445, f"第 {last} 期命中前区 {front} 个、后区 {back} 个     ·     已复盘 {len(reviews)} 期")
        else:
            self.text(58, 445, "同步成功后自动记录，下一期开奖并同步后显示命中情况。", 15, MUTED)
        if self.detail:
            for i, (key, name) in enumerate((("front", "前区"), ("back", "后区"))):
                d = result[key]
                line = "历史不足" if d["skill"] is None else (
                    ("贝叶斯衰减" if not d["window"] else f"频率 {d['window']} 期")
                    + f"   权重 {d['share']:.0%}   改善 {d['skill']:+.2%}   "
                    + f"95% 区间 [{d['interval'][0]:+.2%}, {d['interval'][1]:+.2%}]")
                self.text(45, 512 + i * 31, f"{name}   {line}", 14)
            self.text(45, 575, "改善指最近 40 期候选模型相对均匀基线的误差降幅。区间跨零时停用。", 14, MUTED)
        height = 635 if self.detail else 545
        c.config(height=height)
        self.text(360, height-29, "历史表现不保证未来结果   ·   开奖信息以官方公布为准", 13, MUTED, anchor="center")


def main():
    testing = "--self-test" in sys.argv
    root = tk.Tk()
    if testing:
        root.withdraw()
        with TemporaryDirectory() as folder:
            app = App(root, offline=True)
            db = prepare(Path(folder) / "test.db")
            app.data = snapshot(db, True)
            assert app.data[1] >= 800 and app.data == snapshot(db)
            app.toggle()
            root.update()
            app.toggle()
            root.update()
        root.destroy()
    else:
        App(root)
        root.mainloop()


if __name__ == "__main__":
    main()
