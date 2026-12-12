# Document Scanner with OpenCV

기울어진 문서 이미지를 입력받아 윤곽선을 검출하고 원근 변환 및 이진화 처리를 통해 스캔본 형태로 보정하는 오픈소스 SW입니다.

## Demo
![Demo Result](./result.png)

## Packages & Versions
- Python 3.x
- opencv-python==5.1.0.95
- numpy==2.5.5

설치 명령어:
pip install -r requirements.txt

## How to Run
python main.py
python main.py --input your_image.jpg --output result.png

## References
- OpenCV Official Documentation: https://docs.opencv.org/4.x/
- PyImageSearch Document Scanner Guide: https://pyimagesearch.com/2014/09/01/build-kick-ass-mobile-document-scanner-just-5-minutes/
