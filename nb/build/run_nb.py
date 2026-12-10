"""Execute a notebook's code cells in order in one namespace and store their outputs (printed text,
displayed tables, figures) back into the notebook. For environments without nbconvert/nbclient.
Usage: python run_nb.py <notebook.ipynb> [<out.ipynb>]   (run from the notebook's folder)
Process pools need semaphores, which Claude Code's sandbox blocks: run it outside the sandbox."""
import base64
import contextlib
import io
import json
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



def main():
    global outputs
    path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else path
    nb = json.load(open(path))
    outputs = []


    def display(obj):
        data = {"text/plain": str(obj)}
        if hasattr(obj, "to_html"):
            data["text/html"] = obj.to_html()
        outputs.append({"output_type": "display_data", "data": data, "metadata": {}})


    def flush_figures():
        for num in plt.get_fignums():
            fig = plt.figure(num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(buf.getvalue()).decode(), "text/plain": f"<Figure {num}>"}})
        plt.close("all")


    plt.show = lambda *a, **k: flush_figures()
    namespace = {"display": display, "__name__": "__main__"}
    count = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        count += 1
        outputs = []
        stdout = io.StringIO()
        start = time.time()
        failed = False
        with contextlib.redirect_stdout(stdout):
            try:
                exec(compile("".join(cell["source"]), f"<cell {i}>", "exec"), namespace)
            except Exception:
                failed = True
                err = traceback.format_exc()
        flush_figures()
        text = stdout.getvalue()
        cell_outputs = ([{"output_type": "stream", "name": "stdout", "text": text}] if text else []) + outputs
        if failed:
            cell_outputs.append({"output_type": "error", "ename": "Error", "evalue": err.splitlines()[-1], "traceback": err.splitlines()})
        cell["outputs"], cell["execution_count"] = cell_outputs, count
        print(f"cell {i}: {time.time() - start:.0f} s{' FAILED' if failed else ''}", flush=True)
        if failed:
            print(err, flush=True)
            break
    json.dump(nb, open(out_path, "w"), indent=1, ensure_ascii=False)
    print("saved", out_path)


if __name__ == "__main__":   # worker processes (spawned by the notebook's process pools) import this file: run nothing there
    main()
