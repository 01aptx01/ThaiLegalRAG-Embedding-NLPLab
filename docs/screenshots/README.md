# ที่มาของภาพใน README

[README](../../README.md) · [หน้าเว็บและ API](../inference-web.md)

`evaluate-current.jpg` จับเมื่อ 5 ธันวาคม 2026 จาก frontend build ปัจจุบันและ FastAPI ที่รันจริง ภาพแสดงหน้า Evaluate โดยอ่าน [ผล pilot 100 คำถาม](../evaluation-results/pilot-100-reused-index/) ซึ่งใช้ดัชนีเดิม R1–R4 บน MPS และไม่ได้ประเมินการสร้างคำตอบ

เซิร์ฟเวอร์ที่ใช้จับภาพเปิดโหมดค้นอย่างเดียวด้วยดัชนี R1–R3 บน CPU และระบุ `--evaluation-run docs/evaluation-results/pilot-100-reused-index` ดังนั้นผลในกราฟเป็นผลทดลองที่บันทึกไว้ ไม่ใช่ผลที่วัดจากเซิร์ฟเวอร์ในขณะจับภาพ คลังที่โหลดมี 5,127 รายการ รุ่น `069e774f015a50e801dbe2055a29be580c54a83c` ภาพมีขนาด 1,280 × 720 พิกเซล
