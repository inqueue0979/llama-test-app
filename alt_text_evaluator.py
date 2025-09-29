import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import base64
import json
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
import os
from paddleocr import PaddleOCR

class AltTextEvaluator:
    def __init__(self, root):
        self.root = root
        self.root.title("이미지 대체텍스트 평가기")
        self.root.geometry("1000x800")

        # 모델 경로
        self.model_path = "models/gemma-3-4b-it-q4_k_m.gguf"  # 사용자가 직접 다운로드할 모델
        self.mmproj_path = "models/mmproj-model-f16.gguf"  # 멀티모달 프로젝터
        self.llm = None

        # PaddleOCR 초기화
        self.ocr = PaddleOCR(use_textline_orientation=True, lang='korean')

        self.setup_ui()

    def setup_ui(self):
        # 메인 프레임
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # 모델 로드 버튼
        model_frame = ttk.Frame(main_frame)
        model_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))

        ttk.Button(model_frame, text="모델 로드", command=self.load_model).pack(side=tk.LEFT)
        self.model_status = ttk.Label(model_frame, text="모델 미로드")
        self.model_status.pack(side=tk.LEFT, padx=(10, 0))

        # 이미지 영역
        image_frame = ttk.LabelFrame(main_frame, text="이미지", padding="5")
        image_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))

        ttk.Button(image_frame, text="이미지 선택", command=self.select_image).pack(pady=(0, 5))

        self.image_label = ttk.Label(image_frame, text="이미지를 선택하세요")
        self.image_label.pack(pady=5)

        # OCR 실행 버튼
        ttk.Button(image_frame, text="OCR 실행", command=self.run_ocr).pack(pady=(5, 0))

        self.selected_image_path = None

        # 대체텍스트 입력 영역
        alt_frame = ttk.LabelFrame(main_frame, text="대체텍스트", padding="5")
        alt_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0))

        ttk.Label(alt_frame, text="대체텍스트를 입력하세요:").pack(anchor=tk.W)
        self.alt_text_entry = scrolledtext.ScrolledText(alt_frame, height=5, width=40)
        self.alt_text_entry.pack(fill=tk.BOTH, expand=True, pady=(5, 10))

        # 평가 버튼
        ttk.Button(alt_frame, text="평가하기", command=self.evaluate_alt_text).pack(pady=(0, 10))

        # OCR 결과 영역
        ocr_frame = ttk.LabelFrame(main_frame, text="OCR 결과", padding="5")
        ocr_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))

        # OCR 결과 복사 버튼
        ocr_button_frame = ttk.Frame(ocr_frame)
        ocr_button_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Button(ocr_button_frame, text="OCR 결과 복사", command=self.copy_ocr_result).pack(side=tk.RIGHT)

        self.ocr_text = scrolledtext.ScrolledText(ocr_frame, height=8, width=80)
        self.ocr_text.pack(fill=tk.BOTH, expand=True)

        # 평가 결과 영역
        result_frame = ttk.LabelFrame(main_frame, text="평가 결과", padding="5")
        result_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))

        self.result_text = scrolledtext.ScrolledText(result_frame, height=10, width=80)
        self.result_text.pack(fill=tk.BOTH, expand=True)

        # 그리드 weight 설정
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        main_frame.rowconfigure(3, weight=1)

    def load_model(self):
        if not os.path.exists(self.model_path):
            messagebox.showerror("오류", f"모델 파일을 찾을 수 없습니다: {self.model_path}")
            return

        if not os.path.exists(self.mmproj_path):
            messagebox.showerror("오류", f"멀티모달 프로젝터 파일을 찾을 수 없습니다: {self.mmproj_path}")
            return

        try:
            self.model_status.config(text="모델 로딩 중...")
            self.root.update()

            # 멀티모달 지원을 위한 chat handler 설정
            chat_handler = Llava15ChatHandler(clip_model_path=self.mmproj_path)

            self.llm = Llama(
                model_path=self.model_path,
                chat_handler=chat_handler,
                n_ctx=1024,  # 컨텍스트 길이 줄임
                n_threads=8,  # 스레드 수 증가
                n_batch=512,  # 배치 크기 증가
                n_gpu_layers=-1,  # GPU 사용 (있다면)
                verbose=False
            )

            self.model_status.config(text="모델 로드 완료")
            messagebox.showinfo("성공", "모델이 성공적으로 로드되었습니다.")

        except Exception as e:
            self.model_status.config(text="모델 로드 실패")
            messagebox.showerror("오류", f"모델 로드 실패: {str(e)}")

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="이미지 선택",
            filetypes=[
                ("이미지 파일", "*.png *.jpg *.jpeg *.gif *.bmp"),
                ("모든 파일", "*.*")
            ]
        )

        if file_path:
            self.selected_image_path = file_path
            self.display_image(file_path)

    def display_image(self, file_path):
        try:
            # PIL로 이미지 열기
            image = Image.open(file_path)

            # 이미지 크기 조정 (최대 300x300)
            image.thumbnail((300, 300), Image.Resampling.LANCZOS)

            # tkinter용 이미지로 변환
            photo = ImageTk.PhotoImage(image)

            # 라벨에 이미지 표시
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # 참조 유지

        except Exception as e:
            messagebox.showerror("오류", f"이미지 로드 실패: {str(e)}")

    def run_ocr(self, show_ui=True):
        """OCR 실행 - show_ui=False면 UI 업데이트 없이 결과만 반환"""
        if not self.selected_image_path:
            if show_ui:
                messagebox.showerror("오류", "먼저 이미지를 선택해주세요.")
            return None

        try:
            if show_ui:
                self.ocr_text.delete(1.0, tk.END)
                self.ocr_text.insert(tk.END, "OCR 실행 중...\n")
                self.root.update()

            results = self.ocr.predict(self.selected_image_path)

            ocr_result = ""
            high_confidence_texts = []

            # OCRResult 객체에서 텍스트 추출
            if results and len(results) > 0:
                ocr_result_obj = results[0]

                # json 속성에서 rec_texts와 rec_scores 추출
                if hasattr(ocr_result_obj, 'json') and ocr_result_obj.json:
                    json_data = ocr_result_obj.json
                    if 'res' in json_data:
                        res_data = json_data['res']
                        texts = res_data.get('rec_texts', [])
                        scores = res_data.get('rec_scores', [])

                        if texts and scores:
                            all_texts = []

                            for text, score in zip(texts, scores):
                                if text and text.strip():
                                    all_texts.append(f"{text} (신뢰도: {score:.2f})")
                                    if score >= 0.8:  # 신뢰도 0.8 이상만
                                        high_confidence_texts.append(text)

                            if high_confidence_texts:
                                ocr_result += "=== 고신뢰도 텍스트 (0.8 이상) ===\n"
                                for text in high_confidence_texts:
                                    ocr_result += f"{text}\n"
                                ocr_result += "\n=== 전체 텍스트 ===\n"
                            else:
                                ocr_result += "=== 신뢰도 0.8 이상인 텍스트가 없습니다 ===\n=== 전체 텍스트 ===\n"

                            for text_with_score in all_texts:
                                ocr_result += f"{text_with_score}\n"
                        else:
                            ocr_result = "텍스트를 찾을 수 없습니다."
                    else:
                        ocr_result = "OCR 결과에서 'res' 키를 찾을 수 없습니다."
                else:
                    ocr_result = "OCR 결과에서 json 데이터를 찾을 수 없습니다."
            else:
                ocr_result = "OCR 결과가 없습니다."

            if show_ui:
                self.ocr_text.delete(1.0, tk.END)
                self.ocr_text.insert(tk.END, ocr_result)

            return high_confidence_texts

        except Exception as e:
            if show_ui:
                messagebox.showerror("오류", f"OCR 실행 실패: {str(e)}")
                self.ocr_text.delete(1.0, tk.END)
                self.ocr_text.insert(tk.END, f"OCR 오류: {str(e)}")
            return None

    def copy_ocr_result(self):
        """OCR 결과를 클립보드에 복사"""
        try:
            ocr_content = self.ocr_text.get("1.0", tk.END).strip()
            if not ocr_content:
                messagebox.showinfo("알림", "복사할 OCR 결과가 없습니다.")
                return

            # 신뢰도 정보 제거하고 텍스트만 추출
            lines = ocr_content.split('\n')
            clean_text = []
            for line in lines:
                if line.strip() and not line.startswith("OCR"):
                    # "(신뢰도: x.xx)" 부분 제거
                    if " (신뢰도: " in line:
                        clean_line = line.split(" (신뢰도: ")[0]
                        clean_text.append(clean_line)
                    else:
                        clean_text.append(line)

            final_text = '\n'.join(clean_text)
            self.root.clipboard_clear()
            self.root.clipboard_append(final_text)
            messagebox.showinfo("복사 완료", "OCR 결과가 클립보드에 복사되었습니다.")

        except Exception as e:
            messagebox.showerror("오류", f"복사 실패: {str(e)}")

    def preprocess_image_for_llm(self, image_path):
        """LLM 처리를 위해 이미지를 320x320으로 리사이즈 (성능 향상)"""
        import tempfile

        # 원본 이미지 열기
        image = Image.open(image_path)

        # 768x768으로 리사이즈 (텍스트 인식 향상)
        image.thumbnail((768, 768), Image.Resampling.LANCZOS)

        # 새 이미지 생성 (정확히 768x768)
        new_image = Image.new('RGB', (768, 768), (255, 255, 255))

        # 중앙에 배치
        x = (768 - image.width) // 2
        y = (768 - image.height) // 2
        new_image.paste(image, (x, y))

        # 임시 파일로 저장
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
        new_image.save(temp_file.name, 'JPEG', quality=60)

        return temp_file.name

    def image_to_base64(self, image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')

    def evaluate_alt_text(self):
        if not self.llm:
            messagebox.showerror("오류", "먼저 모델을 로드해주세요.")
            return

        if not self.selected_image_path:
            messagebox.showerror("오류", "이미지를 선택해주세요.")
            return

        alt_text = self.alt_text_entry.get("1.0", tk.END).strip()
        if not alt_text:
            messagebox.showerror("오류", "대체텍스트를 입력해주세요.")
            return

        try:
            # 평가 전에 OCR 자동 실행
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, "OCR 실행 중...\n")
            self.root.update()

            # OCR 실행하여 고신뢰도 텍스트 가져오기
            high_confidence_texts = self.run_ocr(show_ui=True)

            self.result_text.insert(tk.END, "평가 시작...\n")
            self.root.update()
            # 이미지 전처리 (896x896으로 리사이즈)
            processed_image_path = self.preprocess_image_for_llm(self.selected_image_path)

            # OCR 결과를 포함한 프롬프트 구성
            ocr_info = ""
            if high_confidence_texts and len(high_confidence_texts) > 0:
                ocr_info = f"\n\n참고: 이미지에서 OCR로 추출된 고신뢰도 텍스트는 다음과 같습니다: {', '.join(high_confidence_texts)}"
            else:
                ocr_info = "\n\n참고: 이미지에서 신뢰도 높은 텍스트를 추출하지 못했습니다."

            # 멀티모달 메시지 구성
            messages = [
                {
                    "role": "system",
                    "content": '''
당신은 웹 접근성 전문가입니다. 주어진 이미지와 사용자가 제공한 대체텍스트를 평가하는 것이 목표입니다.

중요: 이미지 안에 텍스트가 있더라도, 그것은 평가 대상이 아닙니다. 오직 사용자가 입력한 대체텍스트만을 평가하세요.

작업 순서:
1. 이미지를 분석하여 유형을 분류
2. 사용자가 입력한 대체텍스트가 이미지 내용을 적절히 설명하는지 평가
3. OCR로 추출된 텍스트 정보가 있다면 이를 참고하여 평가의 정확성을 높이세요

[ 이미지 유형 정의 ]
1. 정보성 이미지: 본문 내용을 보조하거나 문맥상 중요한 정보를 제공
2. 기능성 이미지: 클릭, 터치 등의 인터랙션을 유발하는 이미지
3. 장식적 이미지: 시각적 미관 목적, 정보 전달 역할 없음
4. 복합적 이미지: 표, 차트, 인포그래픽 등 구조적 설명이 필요한 경우

[ 평가 기준 ]
준수: 대체텍스트가 이미지의 핵심 정보를 25% 이상 포함하고 명확함
미준수: 핵심 정보 누락, 지나치게 길거나 불명확, 이미지와 무관한 내용

[출력 형식]
반드시 다음 json 형식으로만 응답하세요:
{
    "type": "이미지 유형 (정보성/기능성/장식적/복합적 중 하나)",
    "grade": "준수 등급 (매우높음/조금높음/조금낮음/매우낮음 중 하나)",
    "reason": "판단 근거를 간결히 설명하며 포함된 정보량을 %로 표시",
    "improvement": "개선된 대체텍스트만 제시 (설명 없이 대체텍스트 내용만)"
}
'''
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"이미지를 보고, 다음 대체텍스트를 평가해주세요.\n\n평가할 대체텍스트: \"{alt_text}\"{ocr_info}"},
                        {"type": "image_url", "image_url": {"url": f"file://{processed_image_path}"}}
                    ]
                }
            ]

            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, "평가 중...\n")
            self.root.update()

            # LLM으로 평가 수행
            response = self.llm.create_chat_completion(
                messages=messages,
                max_tokens=256,  # 토큰 수 줄임
                temperature=0.1,  # 온도 낮춤 (더 확정적)
                top_p=0.9,  # top_p 추가
                stop=["}"]  # JSON 종료 시 중단
            )

            result = response['choices'][0]['message']['content'].strip()

            # 결과 파싱 시도
            try:
                result_json = json.loads(result)
                formatted_result = self.format_result(result_json)
            except json.JSONDecodeError:
                formatted_result = f"원본 응답:\n{result}"

            # 결과 표시
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, formatted_result)

        except Exception as e:
            messagebox.showerror("오류", f"평가 실패: {str(e)}")
            self.result_text.delete(1.0, tk.END)
            self.result_text.insert(tk.END, f"오류 발생: {str(e)}")

    def format_result(self, result_json):
        formatted = "=== 평가 결과 ===\n\n"
        formatted += f"이미지 유형: {result_json.get('type', '알 수 없음')}\n"
        formatted += f"준수 등급: {result_json.get('grade', '알 수 없음')}\n\n"
        formatted += f"판단 근거:\n{result_json.get('reason', '알 수 없음')}\n\n"
        formatted += f"개선된 대체텍스트:\n{result_json.get('improvement', '알 수 없음')}\n"
        return formatted

def main():
    root = tk.Tk()
    AltTextEvaluator(root)
    root.mainloop()

if __name__ == "__main__":
    main()