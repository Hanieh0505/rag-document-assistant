"""Create the two fictional PDF documents in sample_data/.

The PDFs are committed, so you only need this script if you want to change them:
    python scripts/build_sample_pdfs.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

SAMPLE_FOLDER = Path(__file__).resolve().parent.parent / "sample_data"
STYLES = getSampleStyleSheet()
NOTICE = "FICTIONAL SAMPLE DOCUMENT. Quillhaven Software is an invented company used only for this demo."


def title(text):
    return Paragraph(text, STYLES["Title"])


def heading(text):
    return Paragraph(text, STYLES["Heading2"])


def body(text):
    return Paragraph(text, STYLES["BodyText"])


def table(rows):
    result = Table(rows, hAlign="LEFT", repeatRows=1)
    result.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EDF2")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A8B3BF")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    return result


def pricing_guide():
    return [
        title("Quillhaven Desk Pricing Guide 2026"),
        body(NOTICE),
        heading("Plans"),
        body("All prices are in US dollars and exclude tax. Prices are per agent."),
        Spacer(1, 6),
        table([
            ["Plan", "Monthly price", "Annual price per month", "Maximum agents", "Storage"],
            ["Starter", "$19", "$15", "5", "10 GB"],
            ["Growth", "$49", "$41", "50", "100 GB"],
            ["Scale", "$89", "$74", "Unlimited", "1 TB"],
        ]),
        heading("Add-ons"),
        table([
            ["Add-on", "Price", "Available on"],
            ["Voice", "$12 per agent per month", "Growth, Scale"],
            ["Single sign-on", "$150 per month per account", "Growth"],
            ["Extra storage 100 GB", "$20 per month", "All plans"],
            ["Sandbox account", "$60 per month", "Scale"],
        ]),
        PageBreak(),
        heading("Discounts"),
        body("Registered non-profit organisations receive 25% off any annual plan. Schools and "
             "universities receive 30% off any annual plan. Discounts cannot be combined."),
        body("Volume discounts apply to annual Scale contracts: 8% from 100 agents and 15% from 250 agents."),
        heading("Billing and Payment"),
        body("Monthly plans are paid by card. Annual plans can be paid by card or bank transfer. "
             "Invoices for bank transfer are due within 21 days."),
        body("When a payment fails, the system retries after 3, 7 and 10 days. The account is "
             "suspended if the third retry fails."),
        PageBreak(),
        heading("Changing Plans"),
        body("Upgrades take effect immediately and the price difference is charged for the days left "
             "in the billing period. Downgrades take effect at the next renewal date."),
        heading("Implementation Service"),
        body("The optional guided setup costs $1,200 as a one-time fee. It includes data import, two "
             "training sessions of 90 minutes, and a named project contact for 30 days."),
    ]


def internal_procedures():
    return [
        title("Quillhaven Internal Procedures"),
        body(NOTICE),
        heading("Refund Approval Procedure"),
        body("1. The support agent checks the purchase date and plan in the billing system."),
        body("2. The agent opens a refund request with form FIN-207."),
        body("3. A team lead approves refunds up to $500."),
        body("4. The finance manager approves refunds above $500."),
        body("5. Finance sends the payment within 7 business days of approval."),
        heading("Escalation Contacts"),
        table([
            ["Situation", "Contact", "Channel"],
            ["Severity 1 incident", "On-call engineer", "Pager, then #incident-room"],
            ["Suspected data breach", "Security lead", "Phone, never by chat"],
            ["Billing dispute", "Finance manager", "finance queue"],
        ]),
        PageBreak(),
        heading("Severity 1 Incident Procedure"),
        body("1. The first responder pages the on-call engineer within 5 minutes."),
        body("2. The on-call engineer opens the #incident-room channel and names an incident lead."),
        body("3. The incident lead publishes a status page update within 15 minutes."),
        body("4. The incident lead posts a new update every 30 minutes until the service is restored."),
        body("5. The team holds a review meeting within 3 business days and records it with form OPS-112."),
        heading("Data Breach Procedure"),
        body("The security lead must be told within 1 hour of a suspected breach. Affected customers "
             "are notified within 48 hours of confirmation. Staff must not discuss a suspected breach "
             "in public channels."),
        PageBreak(),
        heading("New Agent Onboarding"),
        body("New support agents complete 5 days of training before they answer customers. During the "
             "first 2 weeks, a senior agent reviews every reply. Laptop requests use form IT-034 and "
             "take 4 business days."),
        heading("Access Reviews"),
        body("Team leads review system access every quarter. Access for people who leave the company is "
             "removed on their last working day."),
    ]


def write_pdf(file_name, document_title, content):
    def draw_footer(canvas, document):
        canvas.setFont("Helvetica", 8)
        canvas.drawString(2 * cm, 1.2 * cm, f"Fictional sample - {document_title} - Page {document.page}")

    document = SimpleDocTemplate(
        str(SAMPLE_FOLDER / file_name), pagesize=A4, title=document_title,
        author="Fictional sample data", invariant=1,
    )
    document.build(content, onFirstPage=draw_footer, onLaterPages=draw_footer)


if __name__ == "__main__":
    write_pdf("pricing_guide_2026.pdf", "Quillhaven Desk Pricing Guide 2026", pricing_guide())
    write_pdf("internal_procedures.pdf", "Quillhaven Internal Procedures", internal_procedures())
    print(f"Sample PDFs written to {SAMPLE_FOLDER}")
