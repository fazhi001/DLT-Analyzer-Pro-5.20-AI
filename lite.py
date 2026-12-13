"""DLT 7 Lite desktop entry point."""
import ctypes
import logging
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from dlt_analyzer_pro.lite import prepare, snapshot, sync
from dlt_analyzer_pro.paths import ensure_app_dirs, resource_path
from dlt_analyzer_pro import __version__

BG, INK, MUTED, GREEN = "#F2F5F3", "#142E30", "#51696C", "#006E62"


class App:
    def __init__(self, root, offline=False):
        self.root = root
        root.title("大乐透 Lite  ·  " + __version__)
        if sys.platform == "win32":
            root.iconbitmap(default=str(resource_path("app.ico")))
        self.art = {k: tk.PhotoImage(file=str(resource_path("ui", k + ".png")))
                    for k in ("panel", "logo", "review", "sync", "hover")}
        if sys.platform != "win32":
            root.iconphoto(True, self.art["logo"])
        root.resizable(False, False)
        self.view = tk.Canvas(root, width=760, height=550, bg=BG, highlightthickness=0)
        self.view.pack()
        self.data = None
        self.detail = self.busy = False
        self.state = "正在读取本地记录"
        self.events = queue.Queue()
        self.timer = None
        self.button = tk.Button(root, image=self.art["sync"], compound="center",
                                font=("Microsoft YaHei UI", -15, "bold"),
                                fg="#075949", bg="#075E59", activeforeground="#075949",
                                activebackground="#075E59", relief="flat", bd=0,
                                highlightthickness=0, cursor="hand2", command=self.start)
        self.button.bind("<Enter>", lambda _: self.button.config(image=self.art["hover"]))
        self.button.bind("<Leave>", lambda _: self.button.config(image=self.art["sync"]))
        self.more = tk.Button(root, command=self.toggle, fg=GREEN, bg="white",
                              activeforeground=INK, activebackground="white",
                              relief="flat", bd=0, cursor="hand2",
                              font=("Microsoft YaHei UI", -14, "bold"))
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
        c.create_image(52, 45, image=self.art["logo"])
        self.text(84, 44, "大乐透", 23, bold=True)
        self.text(170, 46, "LITE   " + __version__, 13, GREEN, True)
        status = "#BC7226" if "失败" in self.state else MUTED if self.busy else GREEN
        title = c.create_text(728, 45, text=self.state, anchor="e", fill=status,
                              font=("Microsoft YaHei UI", -14))
        x = c.bbox(title)[0] - 13
        c.create_oval(x-4, 41, x+4, 49, fill=status, outline="")
        c.create_image(32, 88, image=self.art["panel"], anchor="nw")
        self.button.configure(state="disabled" if self.busy else "normal",
                              text="      " + ("同步中…" if self.busy else "同步并分析"))
        c.create_window(623, 326, window=self.button, width=146, height=42)
        self.more.place_forget()
        self.text(64, 125, "下一期参考组合" if self.state.startswith("已同步") else "本地参考组合",
                  20, "white", True)
        if self.data:
            issue, count, result, reviews = self.data
            self.text(696, 125, f"截至第 {issue} 期    /    共 {count} 期", 14, "#D7F6EF", anchor="e")
            numbers = result["front"]["numbers"] + result["back"]["numbers"]
        else:
            numbers = [None] * 7
        for i, number in enumerate(numbers):
            c.create_text(101 + 85*i + (48 if i >= 5 else 0), 209,
                          text=f"{number:02d}" if number else "–",
                          font=("Segoe UI", -29, "bold"), fill="#302818" if i < 5 else INK)
        for x, label, color in ((271, "前 区", "#FFE09C"), (616, "后 区", "#9AF3DD")):
            self.text(x, 263, label, 13, color, True, "center")
        if not self.data:
            self.text(64, 326, "正在读取记录…" if self.busy else "读取失败，请重试", 16, "white")
            return
        active = [label for k, label in (("front", "前区"), ("back", "后区")) if result[k]["enabled"]]
        self.text(64, 313, "、".join(active) + "启用加权模型" if active else "均匀随机", 16, "white", True)
        self.text(64, 339, "同一期重复同步不会换号。" if active else
                  "模型暂未显示可靠优势，同一期重复同步不会换号。", 14, "#C1D8D4")
        c.create_image(32, 384, image=self.art["review"], anchor="nw")
        self.text(123, 419, "自动复盘", 17, bold=True)
        self.more.configure(text="收起依据  ↑" if self.detail else "查看依据  ↓")
        self.more.place(x=584, y=419, width=121, height=38)
        if reviews:
            last, front, back = reviews[0]
            line = f"第 {last} 期命中前区 {front} 个、后区 {back} 个   ·   已复盘 {len(reviews)} 期"
        else:
            line = "同步后自动记录，下期开奖后在这里查看命中情况。"
        self.text(123, 455, line, 14, MUTED)
        if self.detail:
            for i, (key, name) in enumerate((("front", "前区"), ("back", "后区"))):
                d = result[key]
                y = 521 + i * 32
                self.text(53, y, name, 14, GREEN, True)
                if d["skill"] is None:
                    self.text(110, y, "历史不足", 14)
                    continue
                self.text(110, y, "贝叶斯衰减" if not d["window"] else f"频率 {d['window']} 期", 14)
                self.text(232, y, f"权重 {d['share']:.0%}", 14)
                self.text(336, y, f"改善 {d['skill']:+.2%}", 14)
                self.text(477, y, f"95% 区间 [{d['interval'][0]:+.2%}, {d['interval'][1]:+.2%}]", 14)
            self.text(53, 586, "改善指最近 40 期候选模型相对均匀基线的误差降幅。区间跨零时停用。", 14, MUTED)
        height = 646 if self.detail else 550
        c.config(height=height)
        self.text(380, height-29, "历史表现不保证未来结果   ·   开奖信息以官方公布为准", 13, MUTED, anchor="center")


def main():
    testing = "--self-test" in sys.argv
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DLT.Lite.Desktop")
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
