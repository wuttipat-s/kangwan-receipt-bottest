import base64
import json
import os
import time
import httpx
from app.schemas import ExtractedReceipt

SYSTEM_PROMPT = """ผู้เชี่ยวชาญบัญชีวัสดุก่อสร้าง บจก.กังวานโฮม สกัดข้อมูลใบเสร็จเป็น Compact JSON (ห้ามเว้นบรรทัด)

กฎ:
1. ภาพเบลอ/มืด/ขาดจนอ่านชื่อร้าน วันที่ รายการ หรือยอดรวมไม่ชัด -> "is_blurry":true และ "items":[]
2. วันที่แปลงเป็น ค.ศ. "YYYY-MM-DD" (เช่น 15/08/69 -> "2026-08-15"), tax_period="YYYY-MM"
3. vendor_tax_id เอาเฉพาะเลข 13 หลัก (ไม่มีใส่ null), remark ใส่เฉพาะคืนสินค้า/มัดจำ/คูปอง/ส่วนลด (ปกติใส่ null)
4. บันทึกค่าแรงช่างเขียนมือให้รวบเป็นรายการงานหลักตามยอดสุทธิ
5. ระบุ category_code (A-R) ตามเกณฑ์:
A:ขนส่ง/น้ำมัน/หมึก/ธุรการ | B:เชือก/ผ้ายางรองพื้น/เตรียมพื้นที่ | C:เสาเข็ม/ฐานราก | D:ปูนซีเมนต์/เหล็กเส้น/ลวดดำ/วายเมท/สกรูไฟเบอร์ซีเมนต์ | E:ท่อ-น้ำยากันปลวก | F:ท่อPVC-PPR/ข้อต่อ/กาวPVC | G:ดินถม/ทราย | H:เหล็กกล่อง/แป๊บ/ลวดเชื่อม/ใบตัดเหล็ก/สกรูโครงเหล็ก | I:กระเบื้องหลังคา/เมทัลชีท | J:อิฐ/ปูนก่อ/ปูนฉาบ/อิฐมวลเบา | K:กระเบื้อง/กาวซีเมนต์/ยาแนว/คลิปรับระดับ | L:สกิมโค้ท/สี/ทินเนอร์/แปรง/ลูกกลิ้ง | M:ประตู/หน้าต่าง/มือจับ/บานพับ | N:ฝ้า/โครงคร่าว | O:ราวกันตก/บันได | P:ท่อระบายน้ำ/บ่อพัก | Q:รั้ว/ประตูรั้ว | R:เครื่องมือช่าง/ดอกไขควง/น้ำยา/ไม่ระบุชนิด

Schema:
{"is_blurry":false,"doc_type":"ใบกำกับภาษีเต็มรูป|ใบกำกับภาษีอย่างย่อ|บิลเงินสด|เอกสารอื่น","invoice_date":"YYYY-MM-DD|null","tax_period":"YYYY-MM|null","book_doc_no":"str|null","vendor_name":"str|null","vendor_tax_id":"str|null","subtotal_amount":0.0,"vat_amount":0.0,"total_amount":0.0,"remark":"str|null","items":[{"item_name":"str","category_code":"A-R","quantity":1,"unit":"str|null","unit_price":0.0,"line_total":0.0}]}"""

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