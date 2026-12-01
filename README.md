# 🇮🇷 Persian Doc & Image Upscaler

[![Release](https://img.shields.io/github/v/release/AmirMotefaker/Persian-Doc-Image-Upscaler)](https://github.com/AmirMotefaker/Persian-Doc-Image-Upscaler/releases)
[![Roadmap](https://img.shields.io/badge/roadmap-ROADMAP.md-6366f1)](ROADMAP.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![HF Space](https://img.shields.io/badge/🤗_Space-نسخهٔ_آنلاین-ffb55c)](https://huggingface.co/spaces/amirmotefaker/Persian-Doc-Image-Upscaler)

A free, open-source platform specifically designed to enhance the quality of Persian documents, images, and PDFs. It solves the common issue of blurred Persian characters (dots and teeth) in generic upscalers, coupled with accurate Persian OCR.

## ✨ Features
- **4x Super-Resolution**: Powered by Real-ESRGAN.
- **PDF Support**: Process multi-page Persian PDFs, enhance quality, and extract text.
- **Persian-Specific Post-Processing**: Custom OpenCV Adaptive Thresholding to preserve Persian diacritics (نقطه‌ها) and cursive connections (دندانه‌ها).
- **Built-in Persian OCR**: Integrated PaddleOCR optimized for the Persian language (`lang='fa'`).
- **100% Free & Open Source**.

## 🛠️ Tech Stack
- **Frontend**: Gradio
- **Upscaling**: Real-ESRGAN (BasicSR)
- **Image Processing**: OpenCV (Custom Persian text enhancement pipeline)
- **PDF Processing**: PyMuPDF (fitz)
- **OCR**: PaddleOCR

## 🌐 Run Online

نسخهٔ آنلاین (بدون نصب) روی Hugging Face Space رایگان:
**[huggingface.co/spaces/amirmotefaker/Persian-Doc-Image-Upscaler](https://huggingface.co/spaces/amirmotefaker/Persian-Doc-Image-Upscaler)**

- دیپلوی کاملاً خودکار است: هر تغییر در پوشهٔ `huggingface-space/` این ریپو با اکشن [deploy-hf-space.yml](.github/workflows/deploy-hf-space.yml) مستقیم روی Space منتشر می‌شود.
- راهنمای کامل راه‌اندازی یک‌باره: [docs/hf-space-guide.md](docs/hf-space-guide.md)

## 📋 Roadmap

نقشهٔ راه کامل محصول در [ROADMAP.md](ROADMAP.md) — مراحل تکمیل‌شده و بعدی، شامل انتشار HF Space، بهینه‌سازی مدل برای CPU، و نسخهٔ اندروید.

## 💻 Local Installation
```bash
git clone https://github.com/AmirMotefaker/Persian-Doc-Image-Upscaler.git
cd Persian-Doc-Image-Upscaler
pip install -r requirements.txt
python app.py