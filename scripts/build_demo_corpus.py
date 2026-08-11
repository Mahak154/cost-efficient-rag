"""Create the fixed mixed-format corpus used by the evaluation harness."""
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1] / "data" / "corpus"
ROOT.mkdir(parents=True, exist_ok=True)

DOCUMENTS = {
    "security_policy.md": """# Identity and Access Policy

All workforce members must use multi-factor authentication for company systems. Passwords must contain at least 12 characters and may not be shared. Shared accounts are prohibited; approved service accounts must have an owner recorded in the access register.

Session tokens expire after eight hours of inactivity. Privileged access is granted through role-based groups, reviewed quarterly by the system owner, and removed within one business day after employment ends. Security incidents involving credentials must be reported through the incident process immediately.
""",
    "incident_response.md": """# Incident Response Runbook

A severity P1 incident is one that causes a complete outage of a customer-facing production service or a confirmed material security breach. The on-call engineer must acknowledge a P1 alert within 15 minutes and assign an Incident Commander. The Incident Commander coordinates responders and owns the decision log in the incident channel.

The communications lead posts an initial internal status update within 30 minutes. The incident is closed only after customer impact has ended and the Incident Commander has documented recovery. A blameless postmortem, including corrective actions and owners, is due within five business days.
""",
    "pricing.md": """# Collaboration Product Price Guide

The Team plan costs $24 per seat per month when billed annually. It includes shared workspaces, standard support, and up to 25 projects. The Business plan costs $44 per seat per month when billed annually. Business adds single sign-on, audit exports, and unlimited projects.

Customers paying annually receive a 20 percent discount relative to the monthly-billed rate. Nonprofits are evaluated individually by the sales team; this guide does not promise a nonprofit discount. Taxes are excluded from advertised prices.
""",
    "data_retention.md": """# Data Retention Standard

Application logs are retained for 30 days in the central logging platform. Encrypted production database backups are retained for 35 days. Backup restore tests are performed every quarter by the platform team.

On a verified deletion request, user profile data is removed from active systems within 30 days unless a legal hold applies. Security investigation records are retained for one year. Access to retained data is restricted to authorized administrators and is audited.
""",
}

for filename, text in DOCUMENTS.items():
    (ROOT / filename).write_text(text, encoding="utf-8")

(ROOT / "benefits.html").write_text("""<!doctype html><html><head><title>People Benefits</title></head><body>
<h1>People Benefits Handbook</h1>
<p>Each employee receives an annual wellbeing allowance of $750. Eligible expenses include fitness, mindfulness programs, and ergonomic equipment. Claims must be submitted by December 15.</p>
<p>New parents receive 16 weeks of paid parental leave. Remote employees can claim a one-time $500 home-office equipment stipend after completing 90 days of employment. The stipend does not cover recurring internet charges.</p>
</body></html>""", encoding="utf-8")

(ROOT / "deployment.html").write_text("""<!doctype html><html><head><title>Platform Deployment Guide</title></head><body>
<h1>Platform Deployment Guide</h1>
<p>The production API health endpoint is <code>/health</code>. The API autoscaler adds capacity when average CPU utilization exceeds 65 percent for five minutes. All new releases use blue-green deployment.</p>
<p>During a blue-green release, traffic moves to the new environment only after smoke tests pass. Roll back to the previous environment if the five-minute error rate exceeds 3 percent or if the health endpoint fails twice in succession.</p>
</body></html>""", encoding="utf-8")

pdf_path = ROOT / "vendor_management.pdf"
pdf = canvas.Canvas(str(pdf_path), pagesize=letter)
pdf.setFont("Helvetica-Bold", 14)
pdf.drawString(72, 740, "Vendor Management Standard")
pdf.setFont("Helvetica", 11)
lines = [
    "Vendors that process confidential data require a security review before onboarding.",
    "Critical vendors must provide an annual SOC 2 Type II report or equivalent evidence.",
    "The procurement owner reviews vendor risk at least once every 12 months.",
    "Contracts must include a 30-day breach-notification obligation and a data-return clause.",
]
y = 710
for line in lines:
    pdf.drawString(72, y, line)
    y -= 22
pdf.save()
print(f"Created reproducible corpus in {ROOT}")
