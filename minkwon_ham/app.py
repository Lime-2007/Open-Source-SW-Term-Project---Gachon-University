"""계란 카운터: 사진을 올리면 계란을 찾아 개수를 알려준다."""
from pathlib import Path

import gradio as gr
from ultralytics import YOLO

MODEL_PATHS = ["best.pt", "/content/runs/detect/train-2/weights/best.pt"]
path = next((p for p in MODEL_PATHS if Path(p).exists()), None)
if path is None:
    raise SystemExit("best.pt 파일이 없습니다.")
model = YOLO(path)


def count_eggs(image, conf):
    if image is None:
        return None, "사진을 올려주세요."
    result = model(image, conf=conf, verbose=False)[0]
    view = result.plot()[..., ::-1].copy()  # BGR -> RGB
    return view, f"계란 {len(result.boxes)}개"


demo = gr.Interface(
    fn=count_eggs,
    inputs=[
        gr.Image(type="pil", label="계란 사진"),
        gr.Slider(0.1, 0.9, value=0.25, step=0.05, label="신뢰도 기준"),
    ],
    outputs=[gr.Image(label="결과"), gr.Textbox(label="개수")],
    title="계란 카운터",
)

if __name__ == "__main__":
    demo.launch()
