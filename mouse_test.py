#!/usr/bin/env python3
import time
import cv2
import numpy as np
import pyautogui
from tflite_runtime.interpreter import Interpreter
from picamera2 import Picamera2

# TFLite 모델 경로
MODEL_PATH = "model.tflite"
# 검출 임계값
THRESHOLD = 0.5
# 입력 크기 (model_info.py 결과)
INPUT_SIZE = (300, 300)

PERSISTENCE = 5  # 박스 사라진 후 유지할 최대 프레임 수
DETECT_INTERVAL = 2  # 2프레임마다 한 번씩 검출

def move_mouse(x, y):
    """Move the system mouse using pyautogui."""
    pyautogui.moveTo(x, y)

def main():
    # TFLite 인터프리터 생성 및 초기화
    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Picamera2 설정: 전체 센서 해상도로 캡처
    picam2 = Picamera2()
    sensor_res = picam2.sensor_resolution
    half_res = (sensor_res[0]//2, sensor_res[1]//2)
    config = picam2.create_preview_configuration(main={"format":"RGB888","size":half_res})
    picam2.configure(config)
    picam2.start()

    cv2.namedWindow("Hand Detection", cv2.WINDOW_NORMAL)
    # 윈도우 크기 확장 (해상도 유지, 창만 크게)
    cv2.resizeWindow("Hand Detection", 800, 600)
    # FPS 계산용 변수
    start_time = time.time()
    frame_count = 0

    # 박스 유지용 변수 (함수 내 로컬)
    prev_boxes = []
    disappear_count = 0

    while True:
        frame = picam2.capture_array()  # BGR 이미지
        frame_count += 1
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        detect_now = (frame_count % DETECT_INTERVAL) == 0
        vis = frame.copy()
        H, W = frame.shape[:2]

        if detect_now:
            # 모델 입력용 전처리: BGR→RGB, 리사이즈, 정규화
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_CUBIC)
            input_data = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)

            # 추론 수행
            interpreter.set_tensor(input_details[0]['index'], input_data)
            interpreter.invoke()

            # 출력 텐서 읽기 (model_info.py의 인덱스 반영)
            boxes = interpreter.get_tensor(output_details[0]['index'])[0]   # [10,4]
            # classes = interpreter.get_tensor(output_details[1]['index'])[0]  # 필요 시 사용
            scores = interpreter.get_tensor(output_details[2]['index'])[0] # [10]
            num    = int(interpreter.get_tensor(output_details[3]['index'])[0])

            # 바운딩 박스 복원 및 시각화 (NMS 적용 + 지속 처리)
            boxes_list = []
            scores_list = []
            for i in range(num):
                if scores[i] < THRESHOLD:
                    continue
                ymin, xmin, ymax, xmax = boxes[i]
                x1, y1 = int(xmin * W), int(ymin * H)
                x2, y2 = int(xmax * W), int(ymax * H)
                w_box, h_box = x2 - x1, y2 - y1
                boxes_list.append([x1, y1, w_box, h_box])
                scores_list.append(float(scores[i]))

            # NMS 적용: IoU 임계값 0.2
            indices = cv2.dnn.NMSBoxes(boxes_list, scores_list, THRESHOLD, 0.2)
            current_boxes = []
            for idx in indices:
                sel = idx[0] if isinstance(idx, (list, tuple, np.ndarray)) else idx
                bx, by, bw, bh = boxes_list[sel]
                current_boxes.append((bx, by, bx + bw, by + bh, scores_list[sel]))

            # 박스 지속 로직
            if current_boxes:
                prev_boxes = current_boxes
                disappear_count = 0
            else:
                disappear_count += 1
                if disappear_count >= PERSISTENCE:
                    prev_boxes = []
        # else: skip detection, keep prev_boxes unchanged

        # 화면 크기 가져오기
        screen_w, screen_h = pyautogui.size()

        # 박스 그리기 (두께 증가)
        for (x1, y1, x2, y2, score) in prev_boxes:
            # 마우스 위치 이동
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            # Directly map camera frame coords to screen with pyautogui
            target_x = int(cx / W * screen_w)
            target_y = int(cy / H * screen_h)
            move_mouse(target_x, target_y)

            # 박스 선 두께만 강화 (Anti-Aliasing 제거)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), thickness=8)
            label = f"{score:.2f}"
            # 박스 위 텍스트 크기 확대
            cv2.putText(vis, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 5)
        # 화면 왼쪽 상단에 손 위치(중심 좌표) 표시
        y_offset = 30
        for idx, (x1, y1, x2, y2, score) in enumerate(prev_boxes):
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            coord_text = f"Hand{idx}: ({cx},{cy})"
            # 화면 좌측 상단 좌표 텍스트 크기 확대
            cv2.putText(vis, coord_text, (10, y_offset + idx * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 4)

        # FPS 표시 (우측 상단)
        fps_text = f"FPS: {fps:.1f}"
        (tw, th), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(vis, fps_text, (W - tw - 10, th + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        # 결과 표시
        cv2.imshow("Hand Detection", vis)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            break

    picam2.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
