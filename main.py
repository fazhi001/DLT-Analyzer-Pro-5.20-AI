import multiprocessing
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if len(sys.argv) == 1:
        import new_ui
        window = new_ui.tk.Tk()
        new_ui.App(window)
        window.mainloop()
    else:
        if "--full" in sys.argv:
            sys.argv.remove("--full")
        from dlt_analyzer_pro.cli import main
        raise SystemExit(main())
