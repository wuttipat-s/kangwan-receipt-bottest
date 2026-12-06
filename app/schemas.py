from typing import Literal, Optional
from pydantic import BaseModel, Field

CategoryCode = Literal[
    "A", "B", "C", "D", "E", "F", "G", "H", "I",
    "J", "K", "L", "M", "N", "O", "P", "Q", "R"
]

class ReceiptItem(BaseModel):
    item_name: str
    category_code: CategoryCode = "R"
    quantity: float = Field(default=1.0, gt=0)
    unit: Optional[str] = None
    unit_price: float = Field(default=0.0, ge=0)
    line_total: float = Field(default=0.0, ge=0)

class ExtractedReceipt(BaseModel):
    is_blurry: bool = False
    doc_type: Optional[str] = None
    invoice_date: Optional[str] = None
    tax_period: Optional[str] = None
    book_doc_no: Optional[str] = None
    vendor_name: Optional[str] = None
    vendor_tax_id: Optional[str] = None
    subtotal_amount: float = Field(default=0.0, ge=0)
    vat_amount: float = Field(default=0.0, ge=0)
    total_amount: float = Field(default=0.0, ge=0)
    remark: Optional[str] = None
    items: list[ReceiptItem] = Field(default_factory=list)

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