# โครงสร้างโปรเจกต์ Thai Legal RAG

[คู่มือหลัก](README.md)

คู่มือนี้อธิบายหน้าที่ของไฟล์และโฟลเดอร์ที่เก็บใน Git พร้อมจุดเริ่มอ่านโค้ดตามงานที่ต้องทำ สำหรับคำสั่งติดตั้งและรัน ดู [เริ่มใช้งาน](getting-started.md)

## โฟลเดอร์หลัก

| โฟลเดอร์ | ใช้ทำอะไร |
| --- | --- |
| [`src/`](../src/) | เก็บแพ็กเกจ Python ที่ติดตั้งได้จากรากโปรเจกต์ โดยโค้ดอยู่ใน [`src/thai_legal_rag/`](../src/thai_legal_rag/) ทั้งคำสั่งทดลองและเซิร์ฟเวอร์ inference |
| [`frontend/`](../frontend/) | เก็บหน้าเว็บ TypeScript และการตั้งค่า Vite โค้ดที่ผู้ใช้โต้ตอบอยู่ใน [`frontend/src/`](../frontend/src/) |
| [`notebooks/`](../notebooks/) | เก็บ Notebook สำหรับนำเสนอ EDA การสร้างเวกเตอร์ การจัดอันดับ การประเมิน และตัวอย่างคำตอบจากสี่วิธีค้น |
| [`examples/`](../examples/) | เก็บสคริปต์สร้างตัวอย่างอธิบายเส้นทางจากข้อมูลไปถึงคำตอบ |
| [`tests/`](../tests/) | เก็บชุดทดสอบ Python สำหรับส่วนทดลอง ดัชนี และ API |
| [`docs/`](./) | เก็บคู่มือ ตัวอย่างผลรัน และภาพหน้าจอสำหรับอ่านประกอบ |

## เริ่มอ่านโค้ดตามงาน

| งาน | ลำดับที่แนะนำ |
| --- | --- |
| รันการทดลอง `pilot` หรือ `test` | [`pyproject.toml`](../pyproject.toml) ผูกคำสั่ง `thai-legal-rag run` กับ [`cli.py`](../src/thai_legal_rag/cli.py) จากนั้น [`pipeline.py`](../src/thai_legal_rag/pipeline.py) เรียกส่วนเตรียมข้อมูล ค้นมาตรา และสร้างคำตอบตามการตั้งค่า |
| รวมคะแนนจากคนตรวจ | `thai-legal-rag review` รับตำแหน่งโฟลเดอร์ผลรันผ่าน [`cli.py`](../src/thai_legal_rag/cli.py) แล้วให้ [`review.py`](../src/thai_legal_rag/review.py) ตรวจว่าคำถามใดให้คะแนนครบทุกวิธีก่อนสรุปผล |
| ไล่คำถามจากหน้าเว็บถึงคำตอบ | [`main.ts`](../frontend/src/main.ts) ส่งคำถามไปที่ `POST /api/infer` ใน [`web.py`](../src/thai_legal_rag/web.py) เซิร์ฟเวอร์ค้นตัวบทผ่าน [`inference_index.py`](../src/thai_legal_rag/inference_index.py) แล้วส่งตัวบทไปที่ [`inference_generation.py`](../src/thai_legal_rag/inference_generation.py) เมื่อเปิดการสร้างคำตอบ |
| ตามว่าคะแนนในหน้า Evaluate มาจากไหน | [`retrieval.py`](../src/thai_legal_rag/retrieval.py) เขียน `retrieval_summary.csv` ตอนรันการทดลอง และ [`web.py`](../src/thai_legal_rag/web.py) อ่านไฟล์จากตำแหน่ง `--evaluation-run` ให้หน้าเว็บทาง `GET /api/evaluate` |
| ตามผลรันจริงทีละขั้น | เปิด [Notebook แสดงผลตัวอย่าง](examples/output_preview.ipynb) หรือ [รายงานสองคำถาม](examples/run/cases.md) แล้วเปิดสคริปต์ [`export_walkthrough.py`](../examples/export_walkthrough.py) เมื่อต้องการดูวิธีสร้างไฟล์เบื้องหลัง |

## ส่วนประกอบของระบบ

| ส่วน | ไฟล์หลักและหน้าที่ |
| --- | --- |
| การตั้งค่า | [pyproject.toml](../pyproject.toml) ระบุ dependencies และคำสั่งติดตั้ง ส่วน [config.py](../src/thai_legal_rag/config.py) กำหนดค่าเริ่มต้นของการทดลองและบางส่วนของเว็บ |
| ข้อมูล | [data.py](../src/thai_legal_rag/data.py) กำหนดชุดข้อมูล จัดรูปข้อความ จับคู่มาตรา และเลือกคำถาม |
| การค้น | [retrieval.py](../src/thai_legal_rag/retrieval.py) สร้างเวกเตอร์ จัดอันดับ และวัดผล ส่วน [inference_index.py](../src/thai_legal_rag/inference_index.py) สร้างและโหลดดัชนีเว็บ |
| การสร้างคำตอบ | [generation.py](../src/thai_legal_rag/generation.py) จัด prompt และบันทึกผลทดลอง ส่วน [inference_generation.py](../src/thai_legal_rag/inference_generation.py) ทยอยส่งผล จัดรูปคำตอบ และตรวจรหัสอ้างอิงบนเว็บ |
| หน้าเว็บ | [main.ts](../frontend/src/main.ts) จัดการคำถาม ผลค้น และประวัติ ส่วน [evaluate.ts](../frontend/src/evaluate.ts) แสดงกราฟและตารางผลประเมิน |
| การทดสอบ | [tests/](../tests/) มีชุดทดสอบการจับคู่ข้อมูล การจัดอันดับ prompt ดัชนี API และการรวมคะแนนคนตรวจ รันด้วย `python -m unittest discover -s tests -v` |
| สคริปต์ประกอบ | [export_walkthrough.py](../examples/export_walkthrough.py) ส่งออกข้อมูลตัวอย่าง เช่น เวกเตอร์และผลจัดอันดับ ส่วน [render_cases.py](../examples/render_cases.py) สร้างรายงาน Markdown จากไฟล์ผลรัน |

เปิด [คู่มือหลัก](README.md) เพื่อเลือกเอกสารตามงาน และดูที่มาและรายการไฟล์ใน [ผลรันตัวอย่าง](examples/README.md) หรือ [ภาพหน้าจอ](screenshots/README.md)

## โฟลเดอร์ที่เกิดขึ้นเมื่อรันบนเครื่อง

ค่าเริ่มต้นด้านล่างอ้างจากคำสั่งทดลอง คำสั่งเว็บ และ [`.gitignore`](../.gitignore) ของโปรเจกต์ รุ่นของชุดข้อมูลและโมเดลตรวจได้จาก `manifest.json` ของรอบหรือดัชนีนั้น

| ตำแหน่ง | เกิดขึ้นเมื่อใดและใช้ทำอะไร |
| --- | --- |
| `rag_results/` | `thai-legal-rag run` สร้างโฟลเดอร์ตามชื่อโหมดและเวลารัน มีไฟล์ตรวจสอบข้อมูล ผลรายข้อ ตารางสรุป และผลสร้างคำตอบตามโหมดที่เลือก เมื่อรันสำเร็จจะมี ZIP คู่กับโฟลเดอร์รอบนั้น |
| `inference_index/` | `thai-legal-rag-web build-index` สร้าง `corpus.json`, `manifest.json`, ไฟล์ตัวแปลงคำถาม และเมทริกซ์เวกเตอร์เพื่อให้ `serve` ใช้ซ้ำ เมทริกซ์ของ BGE-M3 จะมีเมื่อสร้างดัชนีพร้อมวิธี R4 |
| `frontend/node_modules/` | `npm ci` ติดตั้งแพ็กเกจ JavaScript ตาม lockfile เพื่อใช้พัฒนาและ build หน้าเว็บ |
| `frontend/dist/` | `npm run build` สร้าง `index.html` และ assets ที่ FastAPI เสิร์ฟเมื่อเปิดเว็บ |
| `.venv/` หรือ `venv/` | สภาพแวดล้อม Python ที่สร้างในเครื่องเพื่อแยก dependencies ของโปรเจกต์ |
