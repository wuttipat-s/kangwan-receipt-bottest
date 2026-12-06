import os
import time
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from linebot.v3 import WebhookParser
from linebot.v3.exceptions import InvalidSignatureError
from linebot.v3.messaging import (
    ApiClient, Configuration, MessagingApi, MessagingApiBlob,
    ReplyMessageRequest, TextMessage,
)
from linebot.v3.webhooks import ImageMessageContent, MessageEvent
from app.ai_service import extract_receipt_with_metrics
from app.benchmark_logger import log_benchmark_run
from app.schemas import BenchmarkRunPayload

load_dotenv()
app = FastAPI(title="Kangwan AI Benchmark Bot")

CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET", "")
CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "")
parser = WebhookParser(CHANNEL_SECRET)
line_config = Configuration(access_token=CHANNEL_ACCESS_TOKEN)

async def show_loading(user_id: str) -> None:
    if not user_id:
        return
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(
                "https://api.line.me/v2/bot/chat/loading/start",
                headers={"Authorization": f"Bearer {CHANNEL_ACCESS_TOKEN}", "Content-Type": "application/json"},
                json={"chatId": user_id, "loadingSeconds": 20},
            )
    except Exception:
        pass

@app.get("/")
@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/callback")
async def callback(request: Request, x_line_signature: str = Header(default="")):
    body_text = (await request.body()).decode("utf-8")
    try:
        events = parser.parse(body_text, x_line_signature)
    except InvalidSignatureError:
        raise HTTPException(status_code=400, detail="Invalid LINE signature")

    with ApiClient(line_config) as api_client:
        messaging_api = MessagingApi(api_client)
        blob_api = MessagingApiBlob(api_client)

        for event in events:
            if not isinstance(event, MessageEvent):
                continue

            if not isinstance(event.message, ImageMessageContent):
                messaging_api.reply_message(ReplyMessageRequest(
                    reply_token=event.reply_token,
                    messages=[TextMessage(text="รองรับเฉพาะรูปภาพบิลเท่านั้น")],
                ))
                continue

            user_id = getattr(event.source, "user_id", "")
            await show_loading(user_id)

            try:
                t0 = time.perf_counter()
                image_bytes = blob_api.get_message_content(event.message.id)
                result = await extract_receipt_with_metrics(image_bytes)
                e2e_ms = int((time.perf_counter() - t0) * 1000)

                try:
                    await log_benchmark_run(BenchmarkRunPayload(
                        provider=result["provider"],
                        model_name=result["model_name"],
                        extracted_json=result["extracted_json"],
                        is_valid_json=result["is_valid_json"],
                        is_blurry_detected=result["is_blurry_detected"],
                        latency_ms=result["latency_ms"],
                        input_channel="LINE_OA",
                        line_end_to_end_ms=e2e_ms,
                        input_tokens=result["input_tokens"],
                        output_tokens=result["output_tokens"],
                        total_tokens=result["total_tokens"],
                    ))
                except Exception as log_err:
                    print("Supabase log error:", log_err)

                if result["is_blurry_detected"]:
                    msg = "รูปไม่ชัด กรุณาถ่ายรูปส่งใหม่อีกครั้ง"
                elif result["extracted"]:
                    ex = result["extracted"]
                    preview_items = "\n".join(
                        f"- [{it.category_code}] {it.item_name}: {it.line_total:,.2f}"
                        for it in ex.items[:5]
                    )
                    more = f"\n...และอีก {len(ex.items) - 5} รายการ" if len(ex.items) > 5 else ""
                    msg = (
                        f"อ่านบิลสำเร็จ ({result['model_name']})\n"
                        f"เวลา: {e2e_ms / 1000:.2f} วินาที\n"
                        f"ร้าน: {ex.vendor_name or '-'}\n"
                        f"ยอดรวม: {ex.total_amount:,.2f} บาท\n"
                        f"รายการ ({len(ex.items)}):\n{preview_items}{more}"
                    )
                else:
                    msg = "AI ไม่สามารถแปลงผลลัพธ์เป็น JSON ที่ถูกต้องได้"
            except Exception as err:
                msg = f"เกิดข้อผิดพลาดในการประมวลผลบิล: {err}"

            messaging_api.reply_message(ReplyMessageRequest(
                reply_token=event.reply_token,
                messages=[TextMessage(text=msg[:4500])],
            ))

    return {"status": "ok"}