---
title: Persian Doc Image Upscaler
emoji: 🖼️
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.26.0
python_version: '3.10'
app_file: app.py
pinned: true
license: mit
short_description: افزایش کیفیت ۴برابری تصویر و PDF فارسی + استخراج متن (OCR)
---

# Persian Doc & Image Upscaler — نسخه Hugging Face Space

پیش‌نمایش آنلاین رایگان ابزار ارتقای کیفیت اسناد و تصاویر فارسی (Real-ESRGAN ×4 + OCR فارسی).

**نحوه انتشار:** خودکار است — هر push به ریپو با اکشن `deploy-hf-space.yml` این پوشه را
روی Space [amirmotefaker/Persian-Doc-Image-Upscaler](https://huggingface.co/spaces/amirmotefaker/Persian-Doc-Image-Upscaler)
منتشر می‌کند (secret `HF_TOKEN`). راهنما: `docs/hf-space-guide.md`.

تفاوت با `app.py` اصلی ریپو:
- بارگذاری مدل‌ها **lazy** است (فقط در اولین درخواست) → شروع سرد Space کوتاه‌تر
- اتصال صریح به `0.0.0.0:7860` (الزام Spaces)
- سازگار با **ZeroGPU**: تابع ارتقای کیفیت با دکوریتور `spaces.GPU` روی GPU رایگان اجرا می‌شود؛ بیرون از HF همان کد روی CPU کار می‌کند
- `python_version: 3.10` — سازگار با `torch==2.8.0` (الزام ZeroGPU) و `paddlepaddle==2.6.2`
