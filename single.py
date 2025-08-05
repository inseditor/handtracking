#!/usr/bin/env python3
import time
import cv2
import numpy as np
from tflite_runtime.interpreter import Interpreter
from picamera2 import Picamera2

# 설정
MODEL_PATH = "model.tflite"
THRESHOLD = 0.5
INPUT_SIZE = (300, 300)

def main():
    # 1) 인터프리터 초기화
    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details, output_details = interpreter.get_input_details(), interpreter.get_output_details()

    # 2) Picamera2 초기화 (반 해상도 예시)
    picam2 = Picamera2()
    sensor_w, sensor_h = picam2.sensor_resolution
    half_res = (sensor_w//2, sensor_h//2)
    config = picam2.create_preview_configuration(main={"format":"RGB888", "size":half_res})
    picam2.configure(config)
    picam2.start()

    # 3) 메인 루프
    start = time.time()
    frame_count = 0
    cv2.namedWindow("Hand Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Hand Detection", 800, 600)

    while True:
        frame = picam2.capture_array()
        frame_count += 1
        elapsed = time.time() - start
        fps = frame_count / elapsed if elapsed > 0 else 0.0

        vis = frame.copy()
        H, W = frame.shape[:2]

        # 전처리 및 추론
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_CUBIC)
        inp = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)
        interpreter.set_tensor(input_details[0]['index'], inp)
        interpreter.invoke()

        boxes = interpreter.get_tensor(output_details[0]['index'])[0]
        scores = interpreter.get_tensor(output_details[2]['index'])[0]
        num = int(interpreter.get_tensor(output_details[3]['index'])[0])

        # NMS 및 시각화
        boxes_list, scores_list = [], []
        for i in range(num):
            if scores[i] < THRESHOLD: continue
            y1, x1, y2, x2 = boxes[i]
            x1_i, y1_i = int(x1 * W), int(y1 * H)
            x2_i, y2_i = int(x2 * W), int(y2 * H)
            boxes_list.append([x1_i, y1_i, x2_i - x1_i, y2_i - y1_i])
            scores_list.append(float(scores[i]))
        indices = cv2.dnn.NMSBoxes(boxes_list, scores_list, THRESHOLD, 0.3)
        for idx in indices:
            sel = idx[0] if isinstance(idx, (list, tuple, np.ndarray)) else idx
            bx, by, bw, bh = boxes_list[sel]
            cv2.rectangle(vis, (bx, by), (bx+bw, by+bh), (0, 255, 0), 3)
            cv2.putText(vis, f"{scores_list[sel]:.2f}", (bx, by-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

        # FPS 표시
        cv2.putText(vis, f"FPS: {fps:.1f}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3)

        # 디스플레이
        display = cv2.resize(vis, (800, 600), interpolation=cv2.INTER_AREA)
        cv2.imshow("Hand Detection", display)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    picam2.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
