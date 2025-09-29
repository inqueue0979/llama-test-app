#!/usr/bin/env python3

import os
import tkinter as tk
from tkinter import messagebox

def test_imports():
    try:
        from PIL import Image, ImageTk
        print("✓ PIL/Pillow 가져오기 성공")
    except ImportError as e:
        print(f"✗ PIL/Pillow 가져오기 실패: {e}")
        return False

    try:
        from llama_cpp import Llama
        print("✓ llama-cpp-python 가져오기 성공")
    except ImportError as e:
        print(f"✗ llama-cpp-python 가져오기 실패: {e}")
        return False

    return True

def test_gui():
    try:
        root = tk.Tk()
        root.title("테스트")
        root.geometry("300x200")

        tk.Label(root, text="GUI 테스트 성공!").pack(pady=50)
        tk.Button(root, text="닫기", command=root.quit).pack()

        print("✓ GUI 테스트 창이 열립니다. 확인 후 닫아주세요.")
        root.mainloop()
        root.destroy()
        return True
    except Exception as e:
        print(f"✗ GUI 테스트 실패: {e}")
        return False

def main():
    print("=== 이미지 대체텍스트 평가기 테스트 ===\n")

    print("1. 필수 라이브러리 가져오기 테스트:")
    if not test_imports():
        print("\n필수 라이브러리 설치가 필요합니다.")
        return

    print("\n2. GUI 테스트:")
    test_gui()

    print("\n3. 모델 파일 경로 확인:")
    model_path = "models/gemma-3-4b-it-q4_k_m.gguf"
    mmproj_path = "models/mmproj-model-f16.gguf"

    if os.path.exists(model_path):
        print(f"✓ 모델 파일 발견: {model_path}")
    else:
        print(f"✗ 모델 파일 없음: {model_path}")

    if os.path.exists(mmproj_path):
        print(f"✓ 멀티모달 프로젝터 발견: {mmproj_path}")
    else:
        print(f"✗ 멀티모달 프로젝터 없음: {mmproj_path}")

    if not os.path.exists(model_path) or not os.path.exists(mmproj_path):
        print("  Gemma3 4B 모델과 멀티모달 프로젝터를 다운로드하여 models/ 폴더에 배치해주세요.")
        print("  필요한 파일들:")
        print("  - gemma-3-4b-it-q4_k_m.gguf (메인 모델)")
        print("  - mmproj-model-f16.gguf (멀티모달 프로젝터)")

    print("\n테스트 완료!")
    print("메인 애플리케이션 실행: python alt_text_evaluator.py")

if __name__ == "__main__":
    main()