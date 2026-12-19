import json

from solution.assistant import analyse_ticket

ticket = {
    "ticket_id": "T-99999",
    "created_at": "2026-12-19T10:00:00Z",
    "client_id": "C-999",
    "priority": "P2",
    "module": "finance",
    "subject": "Invoice cannot be posted",
    "description": "System shows FIN-AP-217 when posting an old invoice.",
    "attachments_text": None
}

prediction = analyse_ticket(ticket)

print(json.dumps(prediction, indent=2))