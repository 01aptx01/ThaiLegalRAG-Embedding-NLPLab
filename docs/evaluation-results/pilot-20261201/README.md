# ผล pilot สี่วิธี

รอบนี้ค้นคำถาม pilot 40 ข้อบนคลังเต็ม 5,127 มาตรา ด้วย seed 42 บนอุปกรณ์ CPU ใช้ snapshot ชุดข้อมูลและรุ่น BGE-M3 กับ Typhoon ตาม [manifest](manifest.json) การจัดอันดับเก็บสิบอันดับต่อคำถาม ส่วนคะแนนหลักใน README ใช้ Recall@5, Hit@5, nDCG@5 และ MRR@10

| ไฟล์ | เนื้อหา |
| --- | --- |
| [retrieval_summary.csv](retrieval_summary.csv) | คะแนนรวม เวลา และจำนวนคำถามของแต่ละวิธี |
| [retrieval_rows.jsonl](retrieval_rows.jsonl) | คำถาม มาตราอ้างอิง อันดับค้น และคะแนนรายข้อ แถวละหนึ่งวิธี |
| [generation_summary.csv](generation_summary.csv) | สถิติ citation หลักฐาน token และเวลาสร้างคำตอบ |
| [generation_rows.jsonl](generation_rows.jsonl) | คำตอบ Typhoon พร้อมรหัสมาตราและข้อมูลหลักฐาน แถวละหนึ่งวิธีต่อคำถาม |
| [run_config.json](run_config.json) | ค่าที่ใช้รัน รวมจำนวนคำถาม เพดาน token และ prompt |

ส่วนสร้างคำตอบใช้คำถาม 4 ข้อ รวม 16 คำตอบ โดย 13 คำตอบหยุดเมื่อถึงเพดาน 256 tokens รอบนี้ยังไม่มีคะแนนตรวจจากคน
