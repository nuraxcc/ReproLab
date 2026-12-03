# how-it-works.gif

`explainer.html` is a deterministic scene: `render(t)` draws second `t`. Every number in it comes
from recorded data — `demo/runs/run-a14bdf13.jsonl` (tkipf/gcn, repair mode) and
`results/mini-v2/summary.md`. Open the file with `#<seconds>` (e.g. `explainer.html#12`) to see one frame.

Rebuild (Node 22+, Chrome or Edge, Pillow):

```sh
node docs/media/explainer/capture.mjs frames 12        # CHROME=<path> to use another browser
python docs/media/explainer/make_gif.py frames docs/media/how-it-works.gif 12
```
