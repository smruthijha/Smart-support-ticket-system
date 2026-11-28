ROUTING = {
    "Account Access": "Account Management",
    "Billing": "Billing and Payments",
    "Technical Support": "Technical Support",
    "Order and Delivery": "Order Fulfilment",
    "General Enquiry": "Customer Relations",
    "Security": "Trust and Security"
}

def route_ticket(category: str) -> str:
    return ROUTING.get(category, "Customer Relations")
