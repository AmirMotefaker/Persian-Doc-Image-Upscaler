---
title: Persian Doc Image Upscaler
emoji: 🖼️
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: true
license: mit
short_description: افزایش کیفیت ۴برابری تصویر و PDF فارسی + استخراج متن (OCR)
---

# Persian Doc & Image Upscaler — نسخه Hugging Face Space

پیش‌نمایش آنلاین رایگان ابزار ارتقای کیفیت اسناد و تصاویر فارسی (Real-ESRGAN ×4 + OCR فارسی).

**نحوه انتشار این پوشه:** محتویات همین پوشه (`app.py`، `requirements.txt`) را در یک Space جدید
با SDK گرادیو قرار بدهید — راهنمای کامل: `docs/hf-space-guide.md`.

تفاوت با `app.py` اصلی ریپو:
- بارگذاری مدل‌ها **lazy** است (فقط در اولین درخواست) → شروع سرد Space کوتاه‌تر
- اتصال صریح به `0.0.0.0:7860` (الزام Spaces)
- صف با محدودیت (مناسب CPU رایگان ۲ vCPU)
