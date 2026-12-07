from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

CategoryCode = Literal[
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "J", "K", "L", "M", "N", "O", "P", "Q", "R"
]

class ReceiptItem(BaseModel):
    item_name: str = ""
    category_code: CategoryCode = "R"
    quantity: float = 1.0
    unit: Optional[str] = None
    unit_price: float = 0.0
    line_total: float = 0.0

    @field_validator("category_code", mode="before")
    @classmethod
    def normalize_cat(cls, v):
        if isinstance(v, str) and v.strip():
            ch = v.strip().upper()[0]
            if "A" <= ch <= "R":
                return ch
        return "R"

    @field_validator("quantity", mode="before")
    @classmethod
    def normalize_qty(cls, v):
        try:
            val = float(v)
            return val if val > 0 else 1.0
        except (TypeError, ValueError):
            return 1.0

    @field_validator("unit_price", "line_total", mode="before")
    @classmethod
    def normalize_money(cls, v):
        try:
            return float(v) if v is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

class ExtractedReceipt(BaseModel):
    is_blurry: bool = False
    doc_type: Optional[str] = None
    invoice_date: Optional[str] = None
    tax_period: Optional[str] = None
    book_doc_no: Optional[str] = None
    vendor_name: Optional[str] = None
    vendor_tax_id: Optional[str] = None
    subtotal_amount: float = 0.0
    vat_amount: float = 0.0
    total_amount: float = 0.0
    remark: Optional[str] = None
    items: list[ReceiptItem] = Field(default_factory=list)

    @field_validator("subtotal_amount", "vat_amount", "total_amount", mode="before")
    @classmethod
    def normalize_header_money(cls, v):
        try:
            return float(v) if v is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

class BenchmarkRunPayload(BaseModel):
    dataset_id: Optional[str] = None
    provider: str
    model_name: str
    extracted_json: Optional[dict] = None
    is_valid_json: bool = True
    is_blurry_detected: bool = False
    latency_ms: int
    input_channel: Literal["BATCH", "LINE_OA"] = "BATCH"
    line_end_to_end_ms: Optional[int] = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0