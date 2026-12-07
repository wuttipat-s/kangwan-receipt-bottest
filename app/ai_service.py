import base64
import json
import os
import time
import httpx
from app.schemas import ExtractedReceipt

SYSTEM_PROMPT = """คุณคือผู้เชี่ยวชาญด้านบัญชีวัสดุก่อสร้างของบริษัท กังวานโฮม จำกัด
จงอ่านรูปภาพใบเสร็จ/ใบกำกับภาษีที่แนบมานี้ แล้วตอบกลับเป็น JSON ตาม Schema ที่กำหนดเท่านั้น

กฎการสกัดข้อมูล:
1. หากภาพเบลอ มืด หรือขาดส่วนสำคัญจนอ่านชื่อร้าน วันที่ หรือยอดรวมไม่ได้ ให้ตั้งค่า "is_blurry": true
2. Date Normalization: แปลงวันที่บนบิลให้อยู่ในรูป ค.ศ. "YYYY-MM-DD" เสมอ (เช่น 15/08/2569 หรือ 15/08/69 -> "2026-08-15") และ tax_period เป็น "YYYY-MM"
3. เลขประจำตัวผู้เสียภาษีผู้ขาย (vendor_tax_id): เอาเฉพาะตัวเลข 13 หลัก หากไม่มีในบิลให้ใส่ null
4. แยกรายการสินค้าทุกบรรทัดใน "items" และระบุหมวดงาน (category_code) ตามรหัส A-R:
   A=ธุรการทั่วไปในไซต์, B=เตรียมการก่อสร้าง, C=ฐานราก/เสาเข็ม, D=โครงสร้าง,
   E=ท่อกันปลวก, F=ระบบน้ำ, G=ถมท่อ/ดินปลูก, H=โครงหลังคา, I=มุงหลังคา,
   J=ก่อ+ฉาบผนัง, K=ผิวพื้น/ผนัง, L=สกิม/สี, M=ประตู/หน้าต่าง, N=ฝ้า,
   O=ราวกันตก/บันได, P=ท่อระบายน้ำรอบบ้าน, Q=รั้ว+ประตูรั้ว, R=อื่นๆ
5. หากมีข้อความคืนสินค้า หักลบยอด มัดจำ หรือคืนเป็นคูปอง ให้สรุปไว้ใน "remark"

คืนค่า JSON รูปแบบ:
{
  "is_blurry": false,
  "doc_type": "ใบกำกับภาษีเต็มรูป | ใบกำกับภาษีอย่างย่อ | บิลเงินสด | เอกสารอื่น",
  "invoice_date": "YYYY-MM-DD",
  "tax_period": "YYYY-MM",
  "book_doc_no": "string | null",
  "vendor_name": "string | null",
  "vendor_tax_id": "string | null",
  "subtotal_amount": 0.00,
  "vat_amount": 0.00,
  "total_amount": 0.00,
  "remark": "string | null",
  "items": [
    {
      "item_name": "string",
      "category_code": "A-R",
      "quantity": 1,
      "unit": "string | null",
      "unit_price": 0.00,
      "line_total": 0.00
    }
  ]
}"""

async def extract_receipt_with_metrics(image_bytes: bytes, mime_type: str = "image/jpeg") -> dict:
    base_url = os.environ["AIUP_BASE_URL"].strip().strip('"').strip("'").rstrip("/")
    api_key = os.environ["AIUP_API_KEY"].strip().strip('"').strip("'").removeprefix("Bearer ").strip()
    provider = os.getenv("AIUP_VISION_PROVIDER", "Gemini")
    model = os.getenv("AIUP_VISION_MODEL", "gemini-3.8-flash")

    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64}"

    payload = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "สกัดข้อมูลบิลนี้เป็น JSON"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
    }

    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=60.0) as client:
        res = await client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
        if res.status_code >= 400:
            raise RuntimeError(
                f"HTTP {res.status_code} | key_len={len(api_key)} | key_start={api_key[:6]} | body={res.text[:300]}"
            )
        body = res.json()
    latency_ms = int((time.perf_counter() - start) * 1000)

    raw_content = body["choices"][0]["message"]["content"]
    usage = body.get("usage", {})
    is_valid_json = True
    extracted = None

    try:
        cleaned = raw_content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        parsed = json.loads(cleaned)
        extracted = ExtractedReceipt.model_validate(parsed)
    except Exception as e:
        print("JSON parse/validate error:", e, "| raw:", raw_content[:300])
        is_valid_json = False

    return {
        "provider": provider,
        "model_name": model,
        "extracted": extracted,
        "extracted_json": extracted.model_dump() if extracted else None,
        "is_valid_json": is_valid_json,
        "is_blurry_detected": extracted.is_blurry if extracted else False,
        "latency_ms": latency_ms,
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
    }