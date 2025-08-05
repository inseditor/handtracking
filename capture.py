#!/usr/bin/env python3
import os
import time
import cv2
from picamera2 import Picamera2

# 저장 설정
SAVE_DIR   = "calib_images"
NUM_IMAGES = 100     # 자동 캡처할 이미지 개수
DELAY_SEC  = 0.1     # 캡처 간 대기 시간 (초)

def main():
    # 저장 폴더 생성
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Picamera2 초기화 (640×480)
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"format": "RGB888", "size": (640, 480)}
    )
    picam2.configure(config)
    picam2.start()
    time.sleep(0.5)  # 카메라 워밍업

    # 미리보기 창 띄우기
    cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Preview", 640, 480)
    print("스페이스바를 눌러 자동 캡처를 시작하세요. (ESC: 종료)")

    # 스페이스바 대기
    while True:
        frame = picam2.capture_array()
        cv2.imshow("Preview", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):    # 스페이스바 → 캡처 시작
            break
        elif key == 27:        # ESC → 종료
            picam2.close()
            cv2.destroyAllWindows()
            return

    cv2.destroyWindow("Preview")
    print("자동 캡처 시작!")

    # 자동 캡처 루프
    for i in range(NUM_IMAGES):
        frame = picam2.capture_array()
        filename = f"{i:03d}.jpg"
        filepath = os.path.join(SAVE_DIR, filename)
        cv2.imwrite(filepath, frame)
        print(f"[{i+1}/{NUM_IMAGES}] 저장: {filename}")
        time.sleep(DELAY_SEC)

    picam2.close()
    cv2.destroyAllWindows()
    print("✅ 모든 캡처 완료. 저장 폴더:", SAVE_DIR)

if __name__ == "__main__":
    main()
