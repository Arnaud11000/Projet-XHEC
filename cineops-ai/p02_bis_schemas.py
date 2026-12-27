from pydantic import BaseModel
from typing import Literal

class CustomerRequest(BaseModel):
    intent: Literal["refund", "information", "booking", "other"]
    booking_id: str | None
    reason: str