import cv2
import numpy as np
import tflite_runtime.interpreter as tflite
from picamera2 import Picamera2

# 모델 설정
MODEL_PATH = "model.tflite"
THRESHOLD = 0.5

# TFLite 인터프리터 초기화
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# 입력 크기, dtype
input_index = input_details[0]['index']
h_in, w_in = input_details[0]['shape'][1:3]
dtype_in   = input_details[0]['dtype']

# Picamera2 설정
picam2 = Picamera2()
# Capture at 320×320 resolution to match model input
capture_size = (320, 320)
config = picam2.create_preview_configuration(
    main={"format": "RGB888", "size": capture_size}
)
picam2.configure(config)

picam2.start()
# 윈도우를 조정 가능하도록 설정하고 초기 크기 지정
cv2.namedWindow("TFLite Hand Detection", cv2.WINDOW_NORMAL)
# 예: 최대 800×600 크기로 초기 윈도우 크기 설정
cv2.resizeWindow("TFLite Hand Detection", 800, 600)

try:
    while True:
        # 카메라에서 프레임 획득
        frame = picam2.capture_array()  # shape=(high_res[1], high_res[0], 3), RGB888
        # 모델 입력 크기로 리사이징
        resized = cv2.resize(frame, (w_in, h_in), interpolation=cv2.INTER_CUBIC)
        image = resized

        # TFLite 전처리
        inp = image.astype(np.float32) / 255.0    # [0,1] 정규화
        inp = np.expand_dims(inp, axis=0)         # shape=(1, h_in, w_in, 3)

        interpreter.set_tensor(input_index, inp)
        interpreter.invoke()

        # TFLite 결과 가져오기
        boxes   = interpreter.get_tensor(output_details[0]['index'])[0]  # [N,4]
        classes = interpreter.get_tensor(output_details[1]['index'])[0]  # [N]
        scores  = interpreter.get_tensor(output_details[2]['index'])[0]  # [N]
        num     = int(interpreter.get_tensor(output_details[3]['index'])[0])

        h_out, w_out = image.shape[:2]
        # 탐지 결과 시각화
        for i in range(num):
            if scores[i] >= THRESHOLD:
                y1, x1, y2, x2 = boxes[i]
                p1 = (int(x1 * w_out), int(y1 * h_out))
                p2 = (int(x2 * w_out), int(y2 * h_out))
                cv2.rectangle(image, p1, p2, (0, 255, 0), 2)
                cv2.putText(image,
                            f"Hand {scores[i]:.2f}",
                            (p1[0], p1[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2)
                # 손 위치(center) 좌표 계산 및 표시
                cx = int((p1[0] + p2[0]) / 2)
                cy = int((p1[1] + p2[1]) / 2)
                # 좌측 상단 고정 좌표 표시 (행 간격 20px)
                cv2.putText(image,
                            f"Hand{i}: ({cx},{cy})",
                            (10, 30 + i*20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            1)

        # 원본 해상도 프레임에 시각화
        vis = frame.copy()
        for i in range(num):
            if scores[i] >= THRESHOLD:
                y1, x1, y2, x2 = boxes[i]
                # 정규화된 좌표를 원본 프레임 크기로 변환
                p1 = (int(x1 * vis.shape[1]), int(y1 * vis.shape[0]))
                p2 = (int(x2 * vis.shape[1]), int(y2 * vis.shape[0]))
                cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
                cv2.putText(vis,
                            f"Hand {scores[i]:.2f}",
                            (p1[0], p1[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2)
                # 손 위치(center) 좌표 계산 및 표시
                cx = int((p1[0] + p2[0]) / 2)
                cy = int((p1[1] + p2[1]) / 2)
                cv2.putText(vis,
                            f"Hand{i}: ({cx},{cy})",
                            (10, 30 + i * 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            1)
        # 화면 출력
        cv2.imshow("TFLite Hand Detection", vis)
        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    picam2.close()
    cv2.destroyAllWindows()

