# เริ่มใช้งาน

กลับไปที่ [คู่มือหลัก](README.md) เพื่อดูเส้นทางตั้งแต่ข้อมูลถึงคำตอบ

รันคำสั่งจากรากโปรเจกต์ ใช้ขั้นตอน CPU เพื่อทดลองค้นก่อน แล้วค่อยเลือกเปิด BGE-M3 หรือ Typhoon ตามงาน

## เตรียมเครื่อง

- Python 3.10 ขึ้นไป และ `pip`
- Node.js 22 พร้อม npm สำหรับ build หน้าเว็บ
- อินเทอร์เน็ตสำหรับดาวน์โหลดชุดข้อมูลและโมเดลจาก Hugging Face ครั้งแรก
- CPU ใช้กับ Binary BoW, TF-IDF และ Word2Vec ได้ ส่วนการสร้างดัชนี BGE-M3 ทั้งคลังอาจใช้เวลาและหน่วยความจำมาก; Typhoon ประมวลผลผ่าน API

ถ้ายังไม่มีโค้ดในเครื่อง ให้ clone repo แล้วเปิด terminal ในโฟลเดอร์โปรเจกต์

```bash
git clone https://github.com/01aptx01/ThaiLegalRAG-Embedding-NLPLab.git
cd ThaiLegalRAG-Embedding-NLPLab
```

หากกำลังลองโค้ดจาก Pull Request ให้ checkout branch ของ PR ก่อนติดตั้ง

สร้างสภาพแวดล้อมแยกสำหรับ Python บน macOS หรือ Linux

```bash
python -m venv .venv
source .venv/bin/activate
```

บน Windows PowerShell ใช้

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## เปิดหน้าเว็บบนเครื่อง

ติดตั้งแพ็กเกจพร้อมส่วนเสริมสำหรับเว็บ แล้ว build ไฟล์หน้าเว็บ

```bash
python -m pip install -e ".[web]"
cd frontend
npm ci
npm run build
cd ..
```

สร้างดัชนีบน CPU และเปิดเซิร์ฟเวอร์

```bash
thai-legal-rag-web build-index --output inference_index/sparse --no-dense --device cpu
thai-legal-rag-web serve --index inference_index/sparse --retrieval-only --device cpu --evaluation-run docs/evaluation-results/test-20261205
```

เปิด [http://127.0.0.1:8000](http://127.0.0.1:8000) แล้วลองถามว่า “บุคคลบรรลุนิติภาวะเมื่ออายุเท่าใด” เลือก TF-IDF และกดค้นหลักฐาน จากนั้นเปิดตัวบทในผลค้น โหมดนี้ใช้สามวิธีและปิดการสร้างคำตอบ ดัชนีอยู่ใน `inference_index/sparse` หากจะเปิดใหม่ ให้รันเฉพาะ `serve` จากโฟลเดอร์เดิม

ครั้งถัดไปไม่ต้องสร้างดัชนีใหม่ ให้เปิดเซิร์ฟเวอร์โดยใช้ดัชนีเดิมด้วย `thai-legal-rag-web serve --index inference_index/sparse --retrieval-only --device cpu` หากดัชนีของคุณอยู่ใน `inference_index/` โดยตรง ให้ใช้ `thai-legal-rag-web serve --device cpu` แทน

## เปิดทั้งสี่วิธีและสร้างคำตอบ

สร้างดัชนีครบในอีกโฟลเดอร์หนึ่ง แล้วเริ่มเว็บโดยตั้ง `TYPHOON_API_KEY` ใน environment ของ backend ใช้คีย์จาก [Typhoon Playground](https://playground.opentyphoon.ai/) ตัวอย่างนี้ใช้ Bash หรือ Zsh

```bash
read -rs TYPHOON_API_KEY
export TYPHOON_API_KEY
thai-legal-rag-web build-index --output inference_index/full --device auto
thai-legal-rag-web serve --index inference_index/full --device auto --evaluation-run docs/evaluation-results/test-20261205
```

ใช้ `--device auto` ทั้งตอนสร้างและเปิดดัชนีเพื่อเลือก CUDA, Intel XPU หรือ Apple MPS ที่ใช้ได้ก่อน CPU หรือระบุ `--device mps`, `--device xpu` หรือ `--device cpu` เอง ชนิดตัวเลขตอนสร้างและเปิดดัชนีต้องตรงกัน การสร้างเวกเตอร์ทั้งคลังบน CPU อาจใช้เวลานาน

หากต้องการลอง Typhoon กับดัชนีสามวิธีที่สร้างไว้แล้ว ให้เปิดเซิร์ฟเวอร์ดังนี้

```bash
thai-legal-rag-web serve --index inference_index/sparse --device cpu
```

เว็บใช้ `typhoon-v2.5-30b-a3b-instruct` ผ่าน Typhoon API ค่าเริ่มต้นของ `--max-new-tokens` คือ 1,024 และรับค่า 1–1,536 เมื่อคำตอบถูกตัด ระบบลองอีกครั้งด้วยงบ 1,536 token ถ้ายังเปิดเซิร์ฟเวอร์เดิม ให้หยุดก่อนหรือเลือกพอร์ตเพิ่มเติมด้วย `--port 8001`

## รันการทดลองจาก Terminal

ถ้าใช้คำสั่งทดลอง ให้ติดตั้งด้วย `python -m pip install -e .` แล้วรันคำสั่งนี้

```bash
thai-legal-rag run --mode test --retrieval-only
```

หากต้องการสร้างคำตอบด้วย ให้สร้างไฟล์ `.env` ที่รากโปรเจกต์ (โฟลเดอร์เดียวกับ `pyproject.toml`) จาก `.env.example` แล้วใส่คีย์จริงในบรรทัด `TYPHOON_API_KEY=...` อย่าใส่ `--retrieval-only`. CLI จะโหลดไฟล์นี้โดยอัตโนมัติ ไม่ว่ารันจาก root หรือ `frontend/`:

```powershell
Copy-Item .env.example .env
# เปิด .env แล้วแทน YOUR_KEY ด้วยคีย์จาก Typhoon Playground
thai-legal-rag run --mode test
```

เก็บ `.env` ไว้ในเครื่องเท่านั้น ไฟล์นี้ถูกละเว้นจาก Git แล้ว หากมี `TYPHOON_API_KEY` ตั้งใน environment อยู่ ค่านั้นจะมีลำดับความสำคัญสูงกว่าค่าใน `.env`.

คำสั่งทดลองยังสร้างเวกเตอร์ BGE-M3 ให้ครบทั้งคลัง แม้เปิด `--retrieval-only` ซึ่งข้ามเฉพาะการสร้างคำตอบ ถ้าต้องการลองบน CPU แบบสั้น ให้ใช้เส้นทางเปิดเว็บด้านบน ดูขั้นตอนทดสอบและรูปแบบผลที่ [การทดลองและการประเมินผล](evaluation.md)

## ปัญหาที่พบบ่อย

| อาการ | วิธีตรวจ |
| --- | --- |
| Terminal หา `thai-legal-rag-web` ไม่เจอ | เปิด virtual environment ให้ตรงกับที่ติดตั้ง `".[web]"` และรันคำสั่งจากราก repo |
| หา `frontend/dist/index.html` ไม่เจอ | รัน `npm ci` และ `npm run build` ใน `frontend/` |
| โปรแกรมแจ้งว่าโฟลเดอร์ดัชนีมีอยู่แล้ว | ใช้ดัชนีเดิมกับ `serve` หรือระบุโฟลเดอร์ใหม่ด้วย `build-index --output` |
| หน้าเว็บไม่มี BGE-M3 | ตรวจว่า `--index` ชี้ไปยังดัชนีที่สร้างโดยเปิด BGE-M3 |
| หน่วยความจำไม่พอตอนสร้างเวกเตอร์ | ลด `--batch-size` สำหรับเว็บ หรือ `--bge-batch-size` สำหรับการทดลอง |
| โฟลเดอร์ดาวน์โหลดเต็ม | ตั้งตัวแปร `HF_HOME` เป็นตำแหน่งบนดิสก์ที่มีพื้นที่ ก่อนรันคำสั่ง |
| CUDA ใช้งานไม่ได้ | ตรวจด้วย `python -c "import torch; print(torch.cuda.is_available())"` หากได้ `False` ให้เริ่มจากเว็บแบบ CPU ด้านบน |
| Evaluate ไม่มีตาราง | เปิด `serve` ด้วย `--evaluation-run` ที่ชี้ไปยังโฟลเดอร์ที่มี `retrieval_summary.csv` |
