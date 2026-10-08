# Reservation Approval Procedure (INTERNAL)

**Internal document for reservation administrators.**

Every reservation request from the chat assistant must be reviewed by an administrator before it is confirmed. The target response time is 30 minutes.

## Checks before approving

1. **Complete details**: first name, surname, car registration number and reservation period are all present.
2. **Valid period**: the reservation is between 1 hour and 14 days long, starts in the future, and starts no more than 60 days from today.
3. **Registration number**: the format looks valid. Check for obvious typos, such as the letter O used in place of the number 0.
4. **Capacity**: there is enough free capacity for the whole period. Keep 5% of spaces free for drive-up customers.
5. **No overlap**: the same registration number does not already have a reservation that overlaps this period.
6. **Watch list**: the registration number is not on the watch list (unpaid charges, three or more no-shows in the last 6 months, or serious rule violations).

## Decision

- If all checks pass, **approve** the request.
- If any check fails, **decline** it and choose a reason from the list below. The reason is shown to the customer, so keep it short and polite.

Standard decline reasons:
- "The car park is fully booked for the requested period."
- "The reservation period is outside our booking limits."
- "The registration number appears to be invalid."
- "We are unable to accept a reservation for this vehicle. Please contact our office."

Never tell the customer that a vehicle is on the watch list, or why.

## After approval

Approved reservations are recorded in the reservations log in the format:
`Name | Car Number | Reservation Period | Approval Time`.
The ANPR system reads this log to open the barrier for reserved vehicles.

## Escalation

If you are unsure about a request, for example a 14-day booking for an oversized vehicle during a busy period, ask the facility manager before deciding.
