# 계란 카운터 (Egg Counter)

## 프로젝트 개요
사진을 올리면 YOLOv8 모델이 계란을 찾아 박스로 표시하고 개수를 알려주는 프로그램입니다.

## 데모
![데모](images/demo.png)

## 파일 구성
| 파일 | 설명 |
|---|---|
| `app.py` | 사진 업로드 웹 화면 |
| `count_eggs.py` | 명령줄 실행 (이미지, 영상, 웹캠) |
| `train.py` | 데이터 분할 및 모델 학습 |
| `best.pt` | 학습된 모델 |

## 사용한 패키지
| 패키지 | 버전 |
|---|---|
| ultralytics | 8.4.234 |
| gradio | 6.33.0 |
| roboflow (학습할 때만) | 1.7.5 |

OpenCV와 PyTorch는 ultralytics를 설치하면 함께 설치됩니다.
학습 환경: Google Colab (Tesla T4, Python 3.13, torch 2.14.1)

## 설치 및 실행
```
git clone <저장소 주소>
cd <저장소 폴더>
pip install -r requirements.txt
python app.py
```
터미널에 나오는 주소(예: http://127.0.0.1:7860)를 브라우저로 열고 사진을 올립니다.

```
python count_eggs.py --source 사진.jpg
```

모델을 다시 학습하려면 `python train.py`를 실행합니다. Roboflow API 키가 필요합니다.

## 학습 결과
YOLOv8n, 50 epochs, 입력 크기 640. 검증 사진 115장 기준입니다.

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.993 | 0.986 | 0.999 | 0.880 |

## 한계점
- 촬영 환경이 학습 데이터와 다르면 일부 계란을 놓칠 수 있습니다. 직접 시험한 계란판 사진에서 2개를 놓친 사례가 있습니다.
- 신뢰도 기준(기본 0.5)에 따라 결과가 달라집니다.

## 참고 자료
- 데이터셋: [Egg detection by Rommel](https://universe.roboflow.com/rommel/egg-detection-grhtb-2qyic) (Public Domain, CC0)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- [Gradio](https://www.gradio.app)
- 코드 작성에 AI 도구(Claude)의 도움을 받았습니다.
