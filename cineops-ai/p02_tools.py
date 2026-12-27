BOOKINGS = {
    "BK-1042": {
        "movie": "Interstellar",
        "tickets": 2,
        "price": 28
    },
    "BK-1043": {
        "movie": "Dune",
        "tickets": 3,
        "price": 42
    },
    "BK-1044": {
        "movie": "Inception",
        "tickets": 1,
        "price": 14
    }
}


def get_booking(booking_id: str) -> dict:
    """
    Retrieve the details of a cinema booking.

    Args:
        booking_id: The customer's booking identifier.
    """
    return BOOKINGS.get(
        booking_id,
        {"error": "Booking not found"}
    )

def calculate_ticket_price(number_of_tickets: int) -> dict:
    """
    Calculate the total price of additional cinema tickets.

    Args:
        number_of_tickets: Number of tickets to purchase.
    """
    return {
        "number_of_tickets": number_of_tickets,
        "total_price": number_of_tickets * 14
    }