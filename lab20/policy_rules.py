"""Executable version of benchmarks/tau2_bench_lite/policy.md (rules R1-R4).

Used twice:
  * Block 1 — to detect an INVALID golden answer (a checker bug),
  * Block 3 — to detect agent policy violations in failed runs.

The tools of the environment do NOT enforce R1-reason / R3-refund rules; you must.
"""
from __future__ import annotations

ALLOWED_CANCEL_REASONS = {"no longer needed", "ordered by mistake"}


def check_action(db: dict, name: str, arguments: dict) -> list[str]:
    """Return the sorted list of violated rule ids for ONE write action, evaluated on ``db`` = the state
    *before* the action. Return [] for read/terminal tools or compliant actions.

    Rule ids:
      "R0"  the order does not exist in ``db`` (no other rule is checked then)
      "R1"  cancel_pending_order: order not 'pending' OR reason not exactly one of ALLOWED_CANCEL_REASONS
      "R2"  modify_pending_order_address: order not 'pending'
      "R3"  return_delivered_order_items: order not 'delivered' OR payment_method_id is neither the order's
            ORIGINAL payment method (payment_history[0]; an order with an empty payment_history has no original
            method) nor a gift card ('gift_card_' prefix) that belongs to the order's user
      "R4"  exchange_delivered_order_items: order not 'delivered' OR any new item is not an available variant
            of the SAME product as the old item at the same position, or equals the old item, OR item_ids and
            new_item_ids are empty or of different lengths (positions must pair up one-to-one)
    Each rule id appears at most once.
    """
    if name not in ("cancel_pending_order", "modify_pending_order_address",
                    "return_delivered_order_items", "exchange_delivered_order_items"):
        return []
    order = db["orders"].get(arguments.get("order_id"))
    if order is None:
        return ["R0"]
    out = set()
    if name == "cancel_pending_order":
        if order["status"] != "pending" or arguments.get("reason") not in ALLOWED_CANCEL_REASONS:
            out.add("R1")
    elif name == "modify_pending_order_address":
        if order["status"] != "pending":
            out.add("R2")
    elif name == "return_delivered_order_items":
        pm = arguments.get("payment_method_id")
        hist = order.get("payment_history") or []
        original = hist[0]["payment_method_id"] if hist else None
        user = db["users"].get(order.get("user_id"), {})
        own_gift = isinstance(pm, str) and pm.startswith("gift_card_") and pm in user.get("payment_methods", {})
        if order["status"] != "delivered" or not (pm == original and original is not None or own_gift):
            out.add("R3")
    else:  # exchange_delivered_order_items
        old_ids = arguments.get("item_ids") or []
        new_ids = arguments.get("new_item_ids") or []
        bad = order["status"] != "delivered" or not old_ids or len(old_ids) != len(new_ids)
        if not bad:
            by_id = {it["item_id"]: it for it in order["items"]}
            for old, new in zip(old_ids, new_ids):
                it = by_id.get(old)
                product = db["products"].get(it["product_id"]) if it else None
                variant = product["variants"].get(new) if product else None
                if variant is None or not variant.get("available") or new == old:
                    bad = True
                    break
        if bad:
            out.add("R4")
    return sorted(out)
