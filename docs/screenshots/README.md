# ที่มาของภาพใน README

[คู่มือหลัก](../README.md) · [หน้าเว็บและ API](../inference-web.md)

ภาพหน้าเว็บชุดปัจจุบันจับเมื่อ 2 ธันวาคม 2026 จาก frontend และ FastAPI ที่รันจริง โดยใช้ธีมแดงอิฐและเหลืองครีม ไม่มีการแทน API response หรือใส่คำตอบจำลองในหน้าเว็บ

## สภาพแวดล้อมที่ใช้

- โค้ดอ้างอิง commit `0d7829b` พร้อมการแก้หน้าเว็บและ prompt ใน working tree
- Python 3.12.16, CPU, ดัชนีครบทั้งสี่วิธีและ Typhoon
- frontend build จาก source ปัจจุบัน
- คลัง CCL 5,127 มาตรา รุ่น `069e774f015a50e801dbe2055a29be580c54a83c`
- ใช้งาน R1 Binary BoW, R2 TF-IDF, R3 Word2Vec, R4 BGE-M3 และ Typhoon
- ภาพหน้าเว็บกว้าง 1,440 พิกเซล

## ภาพแต่ละส่วน

| ไฟล์ | ที่มา |
| --- | --- |
| `overview.jpg` | Playground หลัง API และดัชนีพร้อม ก่อนส่งคำถาม |
| `playground.jpg` | ส่งคำถาม “บุคคลบรรลุนิติภาวะเมื่ออายุเท่าใด” ให้ R4 BGE-M3 และ Typhoon |
| `compare.jpg` | ส่งคำถาม “ผู้เยาว์ทำนิติกรรมโดยไม่ได้รับความยินยอมจากผู้แทนโดยชอบธรรม มีผลอย่างไร” ให้ R1–R4 โดยปิดการสร้างคำตอบ |
| `evaluate.jpg` | กราฟจากผล pilot ครบสี่วิธีใน `../evaluation-results/pilot-20261201/` |
| `history.jpg` | ประวัติจากการเปรียบเทียบใน browser session เดียวกัน |
| `trace.jpg` | เปิด Trace ของผลค้น R4 จากคำถามใน Playground |

## ผลที่ใช้ใน Evaluate

ภาพ Evaluate ใช้ [ผล pilot ครบสี่วิธี](../evaluation-results/pilot-20261201/) จากคำถาม 40 ข้อ seed 42 บน CPU ส่วนภาพ Compare ใช้การค้นจริงแยกต่างหาก จึงมีเวลาค้นต่างจากตาราง pilot

## การตรวจสอบ

- `python -m unittest discover -s tests -v` ผ่าน 38 ข้อ
- ทดสอบผ่าน browser ตั้งแต่ส่งคำถาม → `/api/infer` → ดัชนีจริง → แสดงหลักฐานและ Trace → Compare → Evaluate → History
- ไม่พบ JavaScript console error ระหว่างจับภาพ
- TypeScript และ Vite build ผ่านด้วย Node ที่ลงลายเซ็นสำหรับเครื่องนี้

เวลาค้นในภาพและในตารางเป็นค่าจากคนละคำขอ จึงไม่จำเป็นต้องเท่ากัน ผลค้นในภาพเป็นข้อมูลจากคลังสำหรับการทดลอง ให้ตรวจตัวบทฉบับปัจจุบันกับแหล่งทางการก่อนนำไปอ้างอิง
