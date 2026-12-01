"""
Persian Doc & Image Upscaler — نسخه Hugging Face Space
تفاوت‌های اصلی با app.py اصلی ریپو:
  ۱) بارگذاری مدل‌ها lazy است → شروع سرد Space سریع‌تر
  ۲) اتصال صریح 0.0.0.0:7860 (الزام Spaces)
  ۳) صف Gradio با محدودیت متناسب با CPU رایگان
"""
import os
import cv2
import numpy as np
import fitz  # PyMuPDF
import gradio as gr
from PIL import Image

# ---------- ZeroGPU (اختیاری) ----------
# روی Hugging Face ZeroGPU (سخت‌افزار رایگان zero-a10g) تابع سنگین با دکوریتور
# spaces.GPU اجرا می‌شود تا از GPU استفاده کند؛ بیرون از HF همان تابع روی CPU اجرا می‌شود.
try:
    import spaces  # noqa: F401 — فقط روی ZeroGPU در دسترس است
    _spaces_gpu = spaces.GPU
except Exception:
    _spaces_gpu = None

# ---------- سازگاری basicsr با torchvision جدید ----------
# basicsr 1.4.2 از ماژول حذف‌شدهٔ functional_tensor وارد می‌کند؛ shim می‌سازیم
# تا import روی torchvision ≥ 0.17 (الزام torch 2.8 / ZeroGPU) نشکند.
try:
    import sys as _sys
    import types as _types
    import torchvision.transforms.functional as _tvf
    if 'torchvision.transforms.functional_tensor' not in _sys.modules:
        _ft = _types.ModuleType('torchvision.transforms.functional_tensor')
        _ft.rgb_to_grayscale = _tvf.rgb_to_grayscale
        _sys.modules['torchvision.transforms.functional_tensor'] = _ft
except Exception:
    pass

# ---------- lazy engines ----------
_upsampler = None
_ocr = None


def get_upsampler():
    """Real-ESRGAN x4 فقط در اولین استفاده ساخته می‌شود."""
    global _upsampler
    if _upsampler is None:
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan import RealESRGANer
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=4)
        _upsampler = RealESRGANer(
            scale=4,
            model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            model=model,
            tile=256,
            tile_pad=10,
            pre_pad=0,
            half=False,  # CPU
        )
    return _upsampler


def get_ocr():
    """PaddleOCR فارسی فقط در اولین استفاده ساخته می‌شود."""
    global _ocr
    if _ocr is None:
        from paddleocr import PaddleOCR
        _ocr = PaddleOCR(use_angle_cls=True, lang="fa", use_gpu=False, show_log=False)
    return _ocr


# ---------- pipeline ----------
def _enhance_persian_image(img_cv):
    output, _ = get_upsampler().enhance(img_cv, outscale=4)
    gray = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (0, 0), 2.0)
    sharpened = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
    binary = cv2.adaptiveThreshold(
        sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


# روی ZeroGPU همان تابع با سهمیهٔ GPU اجرا می‌شود (۱۲۰ ثانیه برای PDF چندصفحه‌ای)
if _spaces_gpu is not None:
    enhance_persian_image = _spaces_gpu(duration=120)(_enhance_persian_image)
else:
    enhance_persian_image = _enhance_persian_image


def run_ocr(path):
    result = get_ocr().ocr(path, cls=True)
    text, conf_sum, count = "", 0.0, 0
    if result and result[0]:
        for line in result[0]:
            text += line[1][0] + "\n"
            conf_sum += line[1][1]
            count += 1
    avg = (conf_sum / count * 100) if count else 0.0
    return text, avg


def process_image_file(image):
    if image is None:
        return None, "لطفاً یک تصویر آپلود کنید."
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    enhanced = enhance_persian_image(img_cv)
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    tmp = "/tmp/ocr.png"
    cv2.imwrite(tmp, enhanced)
    try:
        text, avg = run_ocr(tmp)
        ocr_out = f"✅ متن استخراج شده:\n\n{text}\n\n📊 میانگین اطمینان: {avg:.2f}%"
    except Exception as e:
        ocr_out = f"❌ خطا در OCR: {e}"
    return enhanced_rgb, ocr_out


def process_pdf_file(pdf_file):
    if pdf_file is None:
        return None, "لطفاً یک فایل PDF آپلود کنید."
    with open(pdf_file, "rb") as f:
        data = f.read()
    doc = fitz.open(stream=data, filetype="pdf")
    n = len(doc)
    pages = []
    all_text = ""
    tmp_dir = "/tmp/pdf_pages"
    os.makedirs(tmp_dir, exist_ok=True)
    progress = f"⏳ در حال پردازش {n} صفحه...\n"
    for i in range(n):
        pix = doc[i].get_pixmap(matrix=fitz.Matrix(3.0, 3.0))
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, pix.n))
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        elif pix.n == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        enhanced = enhance_persian_image(img)
        pages.append(enhanced)
        ppath = os.path.join(tmp_dir, f"p{i}.png")
        cv2.imwrite(ppath, enhanced)
        try:
            text, _ = run_ocr(ppath)
            all_text += f"\n--- صفحه {i+1} ---\n{text}"
        except Exception as e:
            all_text += f"\n--- صفحه {i+1} ---\nخطا: {e}\n"
        progress += f"✅ صفحه {i+1} از {n} پردازش شد\n"

    out_pdf = fitz.open()
    for j, page in enumerate(pages):
        rgb = cv2.cvtColor(page, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        ipath = os.path.join(tmp_dir, "t.png")
        pil.save(ipath, "PNG")
        np_page = out_pdf.new_page(width=pil.width, height=pil.height)
        np_page.insert_image(np_page.rect, filename=ipath)
    out_path = "/tmp/enhanced_document.pdf"
    out_pdf.save(out_path)
    return out_path, f"{progress}\n\n📝 متن استخراج شده:\n{all_text}"


# ---------- UI ----------
with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue"), title="Persian Doc Upscaler") as demo:
    gr.Markdown("# 🇮🇷 Persian Doc & Image Upscaler + OCR")
    gr.Markdown("افزایش کیفیت خودکار اسناد، تصاویر و PDFهای فارسی + استخراج متن — نسخه آنلاین رایگان (CPU)")
    gr.Markdown("⏳ اولین پردازش ممکن است تا ~۱ دقیقه طول بکشد (دانلود و بارگذاری مدل‌ها)")

    with gr.Tab("پردازش تصویر"):
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="تصویر را آپلود کنید (JPG, PNG, BMP, TIFF)")
                btn_i = gr.Button("🚀 افزایش کیفیت و استخراج متن", variant="primary")
            with gr.Column():
                out_img = gr.Image(type="numpy", label="تصویر بهبودیافته (۴ برابر)")
                out_txt = gr.Textbox(label="متن استخراج‌شده", lines=8, show_copy_button=True)
        btn_i.click(process_image_file, inputs=inp, outputs=[out_img, out_txt])

    with gr.Tab("پردازش PDF"):
        with gr.Row():
            with gr.Column():
                inp_p = gr.File(label="فایل PDF را آپلود کنید", file_types=[".pdf"])
                btn_p = gr.Button("🚀 پردازش PDF و استخراج متن", variant="primary")
            with gr.Column():
                out_pdf = gr.File(label="PDF بهبودیافته (دانلود)")
                out_txt_p = gr.Textbox(label="متن استخراج‌شده از تمام صفحات", lines=12, show_copy_button=True)
        btn_p.click(process_pdf_file, inputs=inp_p, outputs=[out_pdf, out_txt_p])

if __name__ == "__main__":
    # روی Spaces (از جمله ZeroGPU) gradio خودش server_name/port را از env می‌گیرد؛
    # پاس دادن صریح 0.0.0.0 در محیط ZeroGPU باعث خطای «localhost is not accessible» می‌شود.
    demo.launch(max_threads=2, show_error=True)
