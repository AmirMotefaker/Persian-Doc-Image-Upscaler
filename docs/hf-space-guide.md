# راهنمای انتشار روی Hugging Face Space (رایگان)

> هدف: انتشار آنلاین ابزار بدون هزینه، روی CPU رایگان Spaces (۲ vCPU / 16GB RAM).

## چرا HF Space؟
- رایگان برای همیشه (پلن Space basic — بدون کارت اعتباری)
- SDK گرادیو یعنی همان `app.py` اصلی تقریباً بدون تغییر کار می‌کند
- وزن مدل RealESRGAN (~64MB) و مدل‌های PaddleOCR (~20MB) در اولین اجرا خودکار دانلود می‌شوند — نیازی به آپلود وزن نیست
- Space بعد از ۴۸ ساعت بی‌استفاده می‌خوابد ولی با اولین بازدید خودش بیدار می‌شود

## مراحل انتشار (حدود ۱۰ دقیقه)

1. **ساخت Space**
   - huggingface.co → New → Space
   - نام: `persian-doc-upscaler` (یا هر نام دلخواه)
   - License: MIT · SDK: **Gradio** · Hardware: **CPU basic — free**
2. **آپلود فایل‌ها**
   - محتویات پوشه `huggingface-space/` این ریپو را در ریشه Space قرار بدهید:
     - `app.py` (نسخه Space — lazy init + اتصال 0.0.0.0:7860)
     - `requirements.txt` (پین‌شده شامل `torchvision==0.15.2` — مهم!)
   - `README.md` خودِ Space با فرمت frontmatter (نمونه در همین پوشه) — نسخه `sdk_version` با `requirements.txt` سازگار باشد
3. **صبر برای build** — حدود ۱۰–۱۵ دقیقه (پaddle سنگین است؛ این یک‌بار اتفاق می‌افتد)
4. **تست**
   - یک تصویر سند فارسی کم‌کیفیت آپلود کنید → خروجی ۴برابری + متن OCR
   - یک PDF چندصفحه‌ای کوچک (۲–۳ صفحه) تست کنید
5. **اتصال به ریپوی GitHub**
   - بخش «پیش‌نمایش آنلاین» README ریپو → لینک Space
   - داشبورد status: در `sites.json` بخش products، فیلد `site` را با آدرس Space پر کنید

## نکات فنی مهم
- **`torchvision<0.17`** الزامی است — `basicsr 1.4.2` با تابع حذف‌شده `functional_tensor` می‌شکند؛ در `requirements.txt` این پوشه پین شده.
- اولین پردازش کاربر ~۱ دقیقه طول می‌کشد (دانلود وزن‌ها)؛ از این پس کش می‌شود.
- PDFهای بزرگ را محدود کنید: روی CPU رایگان هر صفحه چند ده ثانیه طول می‌کشد. پیام UI همین را توضیح می‌دهد.
- اگر بعداً سرعت مهم شد: Hardware Space را به CPU Upgrade (پولی کم‌هزینه) یا خروجی ONNX ببرید (فاز ۴ رودمپ).

## پس از انتشار — چک‌لیست
- [ ] لینک Space در README اصلی ریپو
- [ ] به‌روزرسانی `products` در ریپوی status (فیلد `site` ابزار)
- [ ] یک commit با پیام «feat: online demo via Hugging Face Space»
