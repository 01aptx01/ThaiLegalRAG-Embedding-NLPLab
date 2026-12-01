# คู่มือ Thai Legal RAG

โปรเจกต์นี้เปรียบเทียบสี่วิธีค้นตัวบทกฎหมายไทย และใช้ Typhoon สร้างคำตอบจากตัวบทที่ค้นได้ เปิดเว็บเพื่อทดลองกับคำถามของตัวเอง หรือรันการทดลองบนชุดคำถามที่มีมาตราอ้างอิงเพื่อวัดผล

| อยากทำอะไร | เริ่มที่ไหน |
| --- | --- |
| เปิดเว็บและลองค้นทันที | [เริ่มใช้งาน](getting-started.md#เปิดหน้าเว็บบนเครื่อง) |
| ตามข้อมูลจริงจากแถวดิบถึงคำตอบ | [เส้นทางข้อมูลและผลลัพธ์](#เส้นทางข้อมูลและผลลัพธ์) |
| วัดผลหรือให้คนตรวจคำตอบ | [การทดลองและการประเมินผล](evaluation.md) |
| ใช้ Playground, Compare, Evaluate, History หรือ API | [หน้าเว็บและ API](inference-web.md) |
| หาโค้ดและชุดทดสอบที่เกี่ยวข้อง | [โครงสร้างโปรเจกต์](repository-structure.md) · [เทียบกับ Notebook ต้นฉบับ](#เทียบกับ-notebook-ต้นฉบับ) |

## เปิดเว็บครั้งแรก

จากรากโปรเจกต์ ให้เตรียม Python 3.10 ขึ้นไปและ Node.js 22 พร้อม npm แล้วรันตามลำดับ คำสั่งเปิด virtual environment ด้านล่างใช้กับ macOS/Linux และมีขั้นตอน PowerShell ใน [คู่มือเริ่มใช้งาน](getting-started.md#เตรียมเครื่อง)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[web]"
npm --prefix frontend ci
npm --prefix frontend run build
thai-legal-rag-web build-index --no-dense --device cpu
thai-legal-rag-web serve --retrieval-only --device cpu
```

เปิด [Playground](http://127.0.0.1:8000) ถาม “บุคคลบรรลุนิติภาวะเมื่ออายุเท่าใด” แล้วเลือก TF-IDF ผลจะแสดงรายการตัวบทและเวลาในการค้น หลังสร้างดัชนีครั้งแรกให้ใช้ `serve` เพื่อเปิดซ้ำ ส่วนการเพิ่ม BGE-M3 หรือเปิด Typhoon ดู [การตั้งค่าเว็บ](getting-started.md#เปิดทั้งสี่วิธีและสร้างคำตอบ)

## เส้นทางข้อมูลและผลลัพธ์

| ขั้น | ระบบทำอะไร | ดูผลจริง |
| ---: | --- | --- |
| 1. โหลดข้อมูล | อ่านคลังหนึ่งแถวต่อมาตรา และกำหนดรหัสอย่าง `S01628` ให้ติดตามตัวบทได้ ในการทดลองจะจับคู่มาตราอ้างอิงของ pilot และ test เข้ากับคลัง | [JSON ดิบและตัวอย่างจากทั้งสามชุด](data.md) |
| 2. สร้างเวกเตอร์ | Binary BoW และ TF-IDF ใช้ช่องที่ผูกกับคำ ส่วน Word2Vec เฉลี่ยเวกเตอร์คำ และ BGE-M3 เข้ารหัสข้อความทั้งมาตรา | [ดูตัวบทห้ามาตราในเวกเตอร์ทั้งสี่แบบ](retrieval.md#ตัวอย่างเวกเตอร์จากดัชนีจริง) |
| 3. จัดอันดับ | แปลงคำถามด้วยวิธีเดียวกับตัวบท ใช้ cosine similarity จัดอันดับและเก็บสูงสุดสิบรายการ | [หลักการจัดอันดับ](retrieval.md#จากเวกเตอร์ไปเป็นอันดับ) · [คะแนนรายข้อ](examples/run/rankings.json) |
| 4. สร้างคำตอบ | พิจารณาตัวบทจากห้าอันดับแรกตามงบ token ส่งให้ Typhoon และตรวจรหัสที่โมเดลอ้าง | [อ่าน prompt และคำตอบ](generation.md) · [ผลสร้างคำตอบจริง](examples/run/generation/generation_rows.jsonl) |
| 5. ประเมิน | เทียบอันดับกับมาตราอ้างอิงด้วย Recall, Hit, nDCG และ MRR แล้วใช้คะแนนจากคนตรวจเพื่อประเมินคำตอบ | [อ่านคะแนนและนำเข้าผลตรวจ](evaluation.md) |

## เลือกตัวอย่างให้ตรงกับสิ่งที่อยากดู

| ตัวอย่าง | ขอบเขต | เปิดอ่าน |
| --- | --- | --- |
| ตัวบทห้ามาตรา | ค่าจากดัชนีเว็บที่สร้างจากคลัง 5,127 มาตรา ใช้เปรียบเทียบรูปแบบเวกเตอร์ | [ข้อมูลดิบ](data.md#ข้อมูลดิบก่อนประมวลผล) · [เวกเตอร์](retrieval.md#ตัวอย่างเวกเตอร์จากดัชนีจริง) |
| คำถามพร้อมคำตอบ Typhoon | Pilot และ test อย่างละหนึ่งข้อ จัดอันดับด้วยสี่วิธีบนตัวบท 72 รายการ | [รายงาน](examples/run/cases.md) · [Notebook พร้อมผล](examples/output_preview.ipynb) · [วิธีทำซ้ำ](examples/README.md) |
| ภาพเว็บและคะแนน Evaluate | หน้าจอจริงพร้อม R1–R4 และ Typhoon ส่วนคะแนนในภาพมาจาก pilot 40 ข้อบน CPU ครบสี่วิธี | [ภาพและที่มา](screenshots/README.md) · [ตารางคะแนน](evaluation-results/pilot-20261201/retrieval_summary.csv) |

ถ้าต้องการวัดผลทั้งสี่วิธี ให้ใช้ `thai-legal-rag run` ตาม [คู่มือการทดลอง](evaluation.md#เลือกรอบที่จะรัน) ส่วนหน้า Evaluate อ่านผลจากโฟลเดอร์ที่ส่งผ่าน `serve --evaluation-run`

## เทียบกับ Notebook ต้นฉบับ

เลขในตารางนับทุกเซลล์ตั้งแต่ 1 ใน [Thai_Legal_RAG_Clean.ipynb](../notebooks/Thai_Legal_RAG_Clean.ipynb)

| เซลล์ | งาน | ไฟล์ Python หรือไฟล์ตั้งค่า |
| --- | --- | --- |
| 3–4 | ติดตั้งและกำหนดค่าเริ่มต้น | [pyproject.toml](../pyproject.toml), [config.py](../src/thai_legal_rag/config.py), [cli.py](../src/thai_legal_rag/cli.py) |
| 6, 8–9, 11 | โหลดข้อมูล จับคู่มาตรา และเลือกคำถาม | [data.py](../src/thai_legal_rag/data.py) |
| 13, 15–16, 18–19 | วัดความยาวมาตรา จัดอันดับ และคำนวณคะแนน | [retrieval.py](../src/thai_legal_rag/retrieval.py) |
| 21, 23 | สร้างคำตอบ ตรวจรหัสอ้างอิง และเตรียมแบบประเมิน | [generation.py](../src/thai_legal_rag/generation.py) |
| 25 | นำเข้าคะแนนจากคนตรวจ | [review.py](../src/thai_legal_rag/review.py) |
| 27 | รวมผลเป็น ZIP | [pipeline.py](../src/thai_legal_rag/pipeline.py) |
