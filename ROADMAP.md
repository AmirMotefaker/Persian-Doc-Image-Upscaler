# ROADMAP — Persian-Doc-Image-Upscaler

> آخرین به‌روزرسانی: ۲۰۲۶-۱۱-۳۰ · وضعیت main: ۲ کامیت، `app.py` تکی‌فایل + Gradio 4.44.1

## وضعیت فعلی (بررسی ۲۰۲۶-۱۱-۳۰)

- ✅ هسته کار می‌کند: Real-ESRGAN x4 (CPU، tile=256) → پس‌پردازش OpenCV → OCR فارسی PaddleOCR → پردازش PDF با PyMuPDF.
- ✅ وزن مدل (~64MB) و مدل‌های OCR در اولین اجرا خودکار دانلود می‌شوند — ریپو سبک (~400KB).
- ✅ **MIT LICENSE اضافه شد** (این کامیت) — ریپو قبلاً بدون لایسنس بود.
- 🟡 سه برنچ بزرگ merge نشده: `feat/p0-platform-rebuild` (PR #2)، `feat/p1-persian-ocr-v2` (PR #5)، `feat/p2-generative-document-restoration` (PR #7).
- 🟡 ۴ issue باز (P0/P1/P2) بدون roadmap متنی — همین فایل جای آن را می‌گیرد.
- 🆕 پوشه `huggingface-space/` آماده انتشار آنلاین (این کامیت) — راهنما: `docs/hf-space-guide.md`.

## فاز ۰ — انتشار آنلاین (این هفته) 🎯
- [x] افزودن LICENSE (MIT)
- [ ] ساخت HF Space با محتویات `huggingface-space/` (README با frontmatter + app.py)
- [ ] تست Space روی CPU رایگان: بارگذاری یک نمونه اسناد فارسی کم‌کیفیت → خروجی واضح
- [ ] افزودن لینک Space به README اصلی و به داشبورد status

## فاز ۱ — تثبیت پلتفرم (PR #2 → merge)
- [ ] بازبینی و merge `feat/p0-platform-rebuild`: بسته `src/persian_upscaler/` + تست‌ها
- [ ] رفع مشکل شناخته‌شده `basicsr 1.4.2` با `torchvision>=0.17` (پین `torchvision<0.17` یا پچ `degradations.py`)
- [ ] lazy-init مدل‌ها (ESRGAN و PaddleOCR فقط در اولین درخواست) → شروع سرد Space کوتاه‌تر
- [ ] README با تصویر «قبل/بعد» واقعی از یک سند فارسی

## فاز ۲ — دقت OCR فارسی (PR #5 → merge)
- [ ] merge `feat/p1-persian-ocr-v2`: بازخوانی جدول‌های کم‌وضوح، نرمال‌سازی متن فارسی، خروجی x4 تضمین‌شده
- [ ] بنچمارک دقت روی یک مجموعه نمونه ۲۰ صفحه‌ای متون فارسی (نرخ خطای کاراکتر) — عدد در README
- [ ] خروجی PDF قابل‌جست‌وجو (لایه متن زیر تصویر ارتقایافته)

## فاز ۳ — بازیابی سند مولد (PR #7 → merge)
- [ ] merge `feat/p2-generative-document-restoration`: بنچمارک fidelity + ncnn-vulkan + safety gates
- [ ] حالت «حفاظت از متن» پیش‌فرض: هیچ ارتقایی نباید متن را تفسیر/دستکاری کند

## فاز ۴ — محصول نهایی
- [ ] ONNX Runtime یا WebGPU برای اجرای درون‌مرورگری نسخه‌های سبک
- [ ] پردازش دسته‌ای (چند تصویر/PDF چندفایلی) + صف در Gradio
- [ ] انتشار نسخه v1.0 با tag و CHANGELOG
- [ ] مشاهده پایداری در داشبورد status (Space به مانیتورینگ اضافه شود)

## قواعد ثابت
- CPU-first: هر قابلیت باید روی Space رایگان (۲ vCPU / 16GB) کار کند
- خروجی تصویر فقط باید «وضوح» اضافه کند، نه محتوا — متن مقدس است
- هر فاز قبل از merge: تست‌ها سبز + یک نمونه واقعی فارسی
