# how-it-works animation

`explainer.html` is a deterministic 1280×720 scene: `render(t)` draws second `t` (≈35 s in total).
Every log line and number in it comes from recorded data — `demo/runs/run-a14bdf13.jsonl`
(tkipf/gcn, repair mode: build errors, fixes, training stdout, the captured metric) and
`results/mini-v2/summary.md` (pilot bars). `run-log.js` holds an excerpt of the real training stdout (the trace keeps a subset of epochs).
Open the file with `#<seconds>` (e.g. `explainer.html#20`) to see one frame.

Rebuild (Node 22+, Chrome or Edge, Pillow; ffmpeg for the MP4):

```sh
# GIF for the README: 960x540, 12 fps
node docs/media/explainer/capture.mjs frames-gif 12 0.75      # CHROME=<path> to use another browser
python docs/media/explainer/make_gif.py frames-gif docs/media/how-it-works.gif 12

# MP4 1080p for social posts: 1920x1080, 30 fps
node docs/media/explainer/capture.mjs frames-mp4 30 1.5
ffmpeg -framerate 30 -i frames-mp4/f%04d.png -c:v libx264 -pix_fmt yuv420p -crf 20 -movflags +faststart how-it-works.mp4
```
