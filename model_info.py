#!/usr/bin/env python3
from tflite_runtime.interpreter import Interpreter
import pprint

# 모델 파일 경로
model_path = "model.tflite"

# 인터프리터 생성 및 텐서 할당
interpreter = Interpreter(model_path=model_path)
interpreter.allocate_tensors()

# 입력 텐서 정보 가져오기
input_details = interpreter.get_input_details()
print("===== 입력 텐서 정보 =====")
pprint.pprint(input_details)

# 출력 텐서 정보 가져오기
output_details = interpreter.get_output_details()
print("===== 출력 텐서 정보 =====")
pprint.pprint(output_details)
