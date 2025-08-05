#!/usr/bin/env python3
import time
import cv2
import numpy as np
from tflite_runtime.interpreter import Interpreter
from picamera2 import Picamera2

# —— 설정 —— #
MODEL_PATH    = "model.tflite"
THRESHOLD     = 0.5
INPUT_SIZE    = (300, 300)
MAX_TRAIL_LEN = 50      # 트레일(궤적) 최대 길이
PERSISTENCE   = 5       # 검출 실패 후 박스 유지 프레임 수
DETECT_INTERVAL = 2     # N프레임마다 검출

def main():
    # 1) TFLite 인터프리터
    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # 2) Picamera2 초기화 (센서 최대 해상도 절반 캡처 예시)
    picam2     = Picamera2()
    sensor_res = picam2.sensor_resolution
    half_res   = (sensor_res[0]//2, sensor_res[1]//2)
    config     = picam2.create_preview_configuration(
                    main={"format":"RGB888", "size":half_res})
    picam2.configure(config)
    picam2.start()

    # 3) 윈도우 및 FPS 변수
    cv2.namedWindow("Hand Trail", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Hand Trail", 800, 600)
    start_time = time.time()
    frame_count= 0

    # 4) 트레일, 박스 유지용 변수
    trail_pts    = []    # [(x,y),…]
    prev_boxes   = []
    disappear_ct = 0

    while True:
        frame = picam2.capture_array()  # BGR888
        frame_count += 1
        elapsed     = time.time() - start_time
        fps         = frame_count / elapsed if elapsed>0 else 0
        detect_now  = (frame_count % DETECT_INTERVAL)==0

        vis = frame.copy()
        H, W = frame.shape[:2]

        # — 검출 & NMS & 박스 유지 — #
        if detect_now:
            # 전처리
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_CUBIC)
            inp     = np.expand_dims(resized.astype(np.float32)/255.0, axis=0)

            interpreter.set_tensor(input_details[0]['index'], inp)
            interpreter.invoke()

            boxes  = interpreter.get_tensor(output_details[0]['index'])[0]
            scores = interpreter.get_tensor(output_details[2]['index'])[0]
            num    = int(interpreter.get_tensor(output_details[3]['index'])[0])

            # NMS 전 리스트 구성
            boxes_list = []
            scores_list= []
            for i in range(num):
                if scores[i] < THRESHOLD: continue
                ymin,xmin,ymax,xmax = boxes[i]
                x1,y1 = int(xmin*W), int(ymin*H)
                x2,y2 = int(xmax*W), int(ymax*H)
                w_box,h_box = x2-x1, y2-y1
                boxes_list.append([x1,y1,w_box,h_box])
                scores_list.append(float(scores[i]))

            # NMS
            inds = cv2.dnn.NMSBoxes(boxes_list, scores_list, THRESHOLD, 0.2)
            current_boxes = []
            for idx in inds:
                sel = idx[0] if isinstance(idx, (list,tuple,np.ndarray)) else idx
                bx,by,bw,bh = boxes_list[sel]
                current_boxes.append((bx,by,bx+bw,by+bh,scores_list[sel]))

            # 유지 로직
            if current_boxes:
                prev_boxes   = current_boxes
                disappear_ct = 0
                # 트레일 업데이트 (센터 포인트)
                trail_pts.append(((current_boxes[0][0]+current_boxes[0][2])//2,
                                  (current_boxes[0][1]+current_boxes[0][3])//2))
                if len(trail_pts) > MAX_TRAIL_LEN:
                    trail_pts.pop(0)
            else:
                disappear_ct += 1
                if disappear_ct >= PERSISTENCE:
                    prev_boxes = []

        # — 트레일 그리기 — #
        if len(trail_pts) > 1:
            for j in range(1, len(trail_pts)):
                cv2.line(vis, trail_pts[j-1], trail_pts[j], (0,0,255), 2)

        # — 박스 그리기 — #
        for (x1,y1,x2,y2,score) in prev_boxes:
            cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), thickness=3)
            label = f"{score:.2f}"
            cv2.putText(vis, label, (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)

        # — FPS 표시 — #
        fps_text = f"FPS:{fps:.1f}"
        (tw,th),_ = cv2.getTextSize(fps_text,
                         cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
        cv2.putText(vis, fps_text, (W - tw - 20, th + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)

        cv2.imshow("Hand Trail", vis)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    picam2.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
