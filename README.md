<div align="center">
  <h1>Thai Legal RAG</h1>
  <p>ค้นมาตรากฎหมายไทย เปรียบเทียบวิธีค้น 4 แบบ และตรวจหลักฐานที่ใช้สร้างคำตอบ</p>
  <p><a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-blue"></a> <a href="pyproject.toml"><img alt="Python 3.10 ขึ้นไป" src="https://img.shields.io/badge/Python-3.10%2B-3776AB"></a></p>
  <p><a href="#เริ่มใช้งาน">เริ่มใช้งาน</a> · <a href="#ผล-pilot-ที่เก็บใน-repository">ผล pilot</a> · <a href="docs/README.md">คู่มือ</a> · <a href="docs/inference-web.md">เว็บและ API</a></p>
</div>

## เกี่ยวกับโปรเจกต์

Thai Legal RAG เป็นโปรเจกต์ทดลองค้นตัวบทกฎหมายไทยและเปรียบเทียบ Retriever สี่วิธีบนคลังเดียวกัน ระบบจัดอันดับมาตรา แล้วอาจส่งหลักฐานให้ Typhoon API สร้างคำตอบภาษาไทย พร้อมตรวจการอ้างอิงและความสอดคล้องกับหลักฐานก่อนแสดงผล ผู้ใช้สามารถเปิดดูตัวบทที่ค้นได้และรายละเอียดการประมวลผล

| วิธี | การแทนข้อความ |
| --- | --- |
| R1 · Binary BoW | เวกเตอร์แสดงว่ามีคำในข้อความหรือไม่ |
| R2 · TF-IDF | ถ่วงน้ำหนักคำตามความถี่ในข้อความและคลัง |
| R3 · Word2Vec | เฉลี่ยเวกเตอร์คำที่ฝึกจากคลัง |
| R4 · BGE-M3 | ใช้โมเดล `BAAI/bge-m3` เข้ารหัสข้อความ |

R1–R3 ใช้ตัวตัดคำภาษาไทย `newmm` และใช้ cosine similarity จัดอันดับ เช่นเดียวกับ R4 ที่ใช้ tokenizer ของโมเดลเอง ค่าเริ่มต้นเก็บอันดับสูงสุด 10 รายการ และพิจารณาห้าอันดับแรกในการเลือกหลักฐานสำหรับสร้างคำตอบ ดูรายละเอียดใน [การค้นมาตรา](docs/retrieval.md) และ [การสร้างคำตอบ](docs/generation.md)

## หน้าจอ

![หน้า Evaluate แสดงคะแนน retrieval จาก pilot 100 คำถาม](docs/screenshots/evaluate-current.jpg)

ภาพจากหน้า Evaluate ของแอปที่รันจริง โดยโหลด [ผล pilot 100 คำถาม](docs/evaluation-results/pilot-100-reused-index/) ผ่าน `--evaluation-run` ภาพจับขณะเปิดเซิร์ฟเวอร์โหมดค้นอย่างเดียวด้วยดัชนี R1–R3 ส่วนกราฟแสดงผลทดลอง R1–R4 ที่บันทึกไว้ ดู [รายละเอียดภาพ](docs/screenshots/README.md)

- **Playground** — ถามคำถาม เลือก Retriever และดูตัวบทที่ค้นได้ รวมถึงคำตอบเมื่อเปิด Generator
- **Compare** — เปรียบเทียบผลค้นและเวลาจากหลายวิธีสำหรับคำถามเดียวกัน เลือกปิดการสร้างคำตอบได้
- **Evaluate** — แสดงคะแนนและเวลาจากไฟล์ `retrieval_summary.csv` ที่ระบุให้เซิร์ฟเวอร์
- **History** — ดูรายการที่เพิ่งรันในแท็บปัจจุบัน ประวัติจะหายเมื่อรีเฟรชหรือปิดหน้า

แต่ละผลเปิด **หลักฐานที่ค้นได้** และ **Trace และการใช้ token** เพื่อตรวจขั้นตอนเพิ่มเติมได้ ดู [หน้าเว็บและ API](docs/inference-web.md)

## ข้อจำกัดของคลังกฎหมาย

หน้าเว็บค้นจาก `VISAI-AI/nitibench-statute` ชุด `ccl` ดัชนีที่ใช้ทดลองมี **5,127 รายการจากชื่อกฎหมาย 36 ชื่อ** เน้นแพ่งและพาณิชย์ ภาษี ตลาดทุน และธุรกิจสถาบันการเงิน ผล pilot และ test จึงสะท้อนประสิทธิภาพบนคลังและชุดคำถามที่ใช้ทดลอง [ข้อมูลและการจับคู่มาตรา](docs/data.md)

- **ความครอบคลุม** ตัวอย่างกฎหมายที่ยังไม่มีในดัชนี ได้แก่ รัฐธรรมนูญ ประมวลกฎหมายอาญา ประมวลกฎหมายวิธีพิจารณาความแพ่งและอาญา ประมวลกฎหมายที่ดิน รวมถึงกฎหมายคุ้มครองแรงงาน ประกันสังคม คุ้มครองผู้บริโภค และคุ้มครองข้อมูลส่วนบุคคล ดัชนียังไม่มีเอกสารกฎหมายลำดับรอง เช่น กฎกระทรวงและประกาศ รวมถึงคำพิพากษาและคำวินิจฉัยของศาล
- **ความเป็นปัจจุบัน** ดัชนีเก็บชื่อกฎหมาย เลขมาตรา และข้อความตัวบท โดยยังไม่มีช่วงวันที่ที่ตัวบทแต่ละฉบับมีผลใช้บังคับ เช่น ป.พ.พ. มาตรา 1448 ในคลังยังใช้คำว่า “ชายและหญิง” และเกณฑ์อายุ 17 ปี ฉบับแก้ไขที่มีผลตั้งแต่ 23 มกราคม 2568 ใช้คำว่า “บุคคลทั้งสองฝ่าย” และเกณฑ์อายุ 18 ปี โดยยังมีข้อยกเว้นที่ศาลอนุญาตได้ การค้นพบเลขมาตราที่ถูกต้องจึงยังอาจให้คำตอบจากตัวบทฉบับเก่า [ฉบับแก้ไขในราชกิจจานุเบกษา](https://ratchakitcha.soc.go.th/documents/36482.pdf#page=4) · [วันมีผลใช้บังคับ](https://thailand.go.th/public/issue-focus-detail/thailand-ready-for-equal-marriage-law-to-take-effect-on-23-january-2025?hl=th)

### แหล่งข้อมูลสำหรับขยายคลัง

- **ตัวบทฉบับรวมแก้ไข** ตรวจข้อความและประวัติการแก้ไขจากฐานข้อมูลกฤษฎีกา ชุด Open Law Data Thailand มีไฟล์ JSONL แยกข้อความตามมาตราและลิงก์กลับไปยังต้นทาง [ฐานข้อมูลกฤษฎีกา](https://www.ocs.go.th/searchlaw) · [ชุดข้อมูลกฤษฎีกาแบบ JSONL](https://huggingface.co/datasets/open-law-data-thailand/ocs-krisdika)
- **ฉบับประกาศและกฎหมายลำดับรอง** ใช้ราชกิจจานุเบกษาตรวจข้อความและวันมีผลใช้บังคับ ใช้ฐานข้อมูลของหน่วยงานที่ออกประกาศค้นกฎเกณฑ์เฉพาะด้าน [ราชกิจจานุเบกษา](https://ratchakitcha.soc.go.th/) · [ชุดข้อมูลราชกิจจานุเบกษา](https://huggingface.co/datasets/open-law-data-thailand/soc-ratchakitcha) · [ก.ล.ต.](https://web-nrs.sec.or.th/annual-search) · [ธปท.](https://www.bot.or.th/th/notifications/subpage.html) · [กรมสรรพากร](https://www.rd.go.th/284.html)
- **คำพิพากษาและคำวินิจฉัย** ใช้ฐานข้อมูลของศาลที่ออกคำพิพากษาหรือคำวินิจฉัย [ศาลฎีกา](https://coj.go.th/th/content/category/articles/id/3/cid/16) · [ศาลปกครอง](https://www.admincourt.go.th/) · [ศาลรัฐธรรมนูญ](https://constitutionalcourt.or.th/th/Home)

เมื่อเพิ่มตัวบท ควรเก็บลิงก์เอกสารต้นฉบับ วันประกาศ ช่วงวันที่มีผลใช้บังคับ และสถานะการยกเลิก เพื่อให้ระบบเลือกข้อความฉบับที่ตรงกับวันที่ในคำถามได้

## ผล pilot ที่เก็บใน repository

ผลชุดนี้ใช้คำถาม pilot 100 ข้อ seed 42 กับคลัง CCL 5,127 รายการ เปรียบเทียบ R1–R4 บน Apple MPS โดยใช้ดัชนีที่สร้างไว้แล้ว ตัวเลขเวลาเป็นเวลาเฉลี่ยต่อคำถามในการเข้ารหัสและจัดอันดับแบบ batch ไม่รวมเวลาสร้างดัชนี

| วิธีค้น | Recall@5 | Hit@5 | nDCG@5 | MRR@10 | เวลาค้น/ข้อ (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| R1 · Binary BoW | 0.426 | 0.520 | 0.357 | 0.396 | 0.483 |
| R2 · TF-IDF | 0.515 | 0.640 | 0.445 | 0.489 | 0.373 |
| R3 · Word2Vec | 0.349 | 0.460 | 0.275 | 0.310 | 0.433 |
| R4 · BGE-M3 | **0.674** | **0.750** | **0.610** | **0.653** | 15.028 |

BGE-M3 ได้คะแนนสูงสุดในชุดนี้ แต่ใช้เวลาค้นเฉลี่ยมากกว่าวิธีอื่น รอบนี้ **ไม่ได้ประเมินการสร้างคำตอบ** และไม่ได้วัดเวลาสร้างดัชนี จึงไม่ควรนำคะแนนนี้ไปสรุปคุณภาพคำตอบของ Generator

ตัวอย่างคำถาม `pilot-04144` มีมาตราอ้างอิง `S00755` โดย R1 จัดมาตรานี้ไว้อันดับ 6 จึงมี Recall@5 เป็น 0 และ reciprocal rank@10 เป็น 1/6 ดู [ผลรายข้อ](docs/evaluation-results/pilot-100-reused-index/retrieval_rows.jsonl), [ตารางคะแนน](docs/evaluation-results/pilot-100-reused-index/retrieval_summary.csv) และ [manifest](docs/evaluation-results/pilot-100-reused-index/manifest.json)

## เริ่มใช้งาน

เตรียม Python 3.10 ขึ้นไปและ Node.js พร้อม npm ตัวอย่างนี้ใช้ macOS/Linux, CPU และโหมดค้นอย่างเดียว ครั้งแรกต้องดาวน์โหลดชุดข้อมูลและโมเดลที่ใช้สร้างดัชนี

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[web]"
npm --prefix frontend ci
npm --prefix frontend run build
thai-legal-rag-web build-index --output inference_index/sparse --no-dense --device cpu
thai-legal-rag-web serve --index inference_index/sparse --retrieval-only --device cpu --evaluation-run docs/evaluation-results/pilot-100-reused-index
```

เปิด [http://127.0.0.1:8000](http://127.0.0.1:8000) เลือก Retriever แล้วส่งคำถาม ดัชนีนี้มี R1–R3 และใช้ซ้ำได้ ครั้งต่อไปเริ่มจากคำสั่ง `serve` โดยไม่ต้องสร้างดัชนีซ้ำ

หากต้องการ R4 ให้สร้างดัชนีใหม่โดยไม่ใช้ `--no-dense` การสร้างเวกเตอร์ BGE-M3 ทั้งคลังต้องใช้เวลาและหน่วยความจำมาก:

```bash
thai-legal-rag-web build-index --output inference_index/full --device auto
thai-legal-rag-web serve --index inference_index/full --retrieval-only --device auto --evaluation-run docs/evaluation-results/pilot-100-reused-index
```

`--device auto` เลือก accelerator ที่รองรับเมื่อมี หรือใช้ CPU ดัชนีใช้ไฟล์ joblib ที่อาจรันโค้ดขณะโหลด ควรเปิดเฉพาะดัชนีที่เชื่อถือได้

### เปิดการสร้างคำตอบ

ตั้ง `TYPHOON_API_KEY` ใน environment ของ backend แล้วเปิด `serve` โดยไม่ใส่ `--retrieval-only` ระบบใช้ `typhoon-v2.5-30b-a3b-instruct` ผ่าน Typhoon API ค่าเริ่มต้นใช้ `temperature=0` และงบคำตอบ 1,024 tokens ดูวิธีตั้งค่าและรายละเอียดใน [คู่มือเริ่มใช้งาน](docs/getting-started.md#เปิดทั้งสี่วิธีและสร้างคำตอบ) และ [การตั้งค่า](src/thai_legal_rag/config.py)

### รันการทดลอง

```bash
thai-legal-rag run --mode pilot --retrieval-only
```

คำสั่งนี้สร้างดัชนีสำหรับการทดลองรวม BGE-M3 และบันทึกผลใน `rag_results/` หากต้องการสร้างคำตอบให้ตั้ง `TYPHOON_API_KEY` และละ `--retrieval-only` ใช้ `thai-legal-rag run --help` ดูจำนวนคำถาม seed อุปกรณ์ และ revision ที่กำหนดได้ ดูวิธีอ่านผลและสรุปคะแนนคนตรวจใน [การทดลองและการประเมินผล](docs/evaluation.md)

## โครงสร้างโปรเจกต์

| ตำแหน่ง | หน้าที่ |
| --- | --- |
| [`src/thai_legal_rag/`](src/thai_legal_rag/) | เตรียมข้อมูล ค้น สร้างคำตอบ ประเมินผล และให้บริการ API |
| [`frontend/`](frontend/) | หน้าเว็บ TypeScript และ Vite |
| [`tests/`](tests/) | ชุดทดสอบ Python |
| [`examples/`](examples/) | สคริปต์ส่งออกตัวอย่างขั้นตอนข้อมูล เวกเตอร์ และผลค้น |
| [`docs/`](docs/) | คู่มือและผลประเมินที่เก็บใน repository |
| [`notebooks/`](notebooks/) | Notebook สำหรับนำเสนอ ซึ่งอ้างถึงไฟล์ผลตัวอย่างบางส่วนที่ยังไม่มีใน repository ปัจจุบัน |

ดู [โครงสร้างโปรเจกต์](docs/repository-structure.md), [ข้อมูลและการจับคู่มาตรา](docs/data.md) และ [หน้าเว็บและ API](docs/inference-web.md) สำหรับรายละเอียดเพิ่มเติม เอกสารบางหน้ามีลิงก์ไปยัง `docs/examples/` หรือผลรันเก่าที่ไม่ได้รวมไว้ใน repository ปัจจุบัน

## ทดสอบและร่วมพัฒนา

```bash
python -m unittest discover -s tests -v
npm --prefix frontend run build
```

เมื่อแจ้งปัญหาให้แนบคำสั่ง ข้อความผิดพลาด และรุ่นข้อมูลหรือโมเดลจาก `manifest.json` หากมี

## สัญญาอนุญาตและแหล่งข้อมูล

โค้ดใช้ [MIT License](LICENSE) ชุดข้อมูลและโมเดลอยู่ภายใต้เงื่อนไขของผู้เผยแพร่แต่ละราย ดู [ชุดข้อมูลที่ใช้](docs/data.md#ชุดข้อมูลที่ใช้) และ [วิธีค้นทั้งสี่แบบ](docs/retrieval.md#วิธีค้นทั้งสี่แบบ)
