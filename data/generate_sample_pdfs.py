"""Generate the 3 sample PDFs in data/ with a dependency-free PDF writer.

Run:  python data/generate_sample_pdfs.py
The PDFs are deliberately factual and specific so the RAG evaluation
questions have unambiguous, page-grounded answers. A repeated header
("Acme Corp - Internal Document") is printed on every page so the
text-cleaner header/footer removal can be exercised.
"""
from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent
HEADER = "Acme Corp - Internal Document"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap(text: str, width: int = 95) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if len(cand) > width:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def write_pdf(path: Path, title: str, paragraphs: list[str]) -> None:
    lines: list[str] = [title, ""]
    for para in paragraphs:
        lines.extend(_wrap(para))
        lines.append("")
    while lines and lines[-1] == "":
        lines.pop()  # no trailing blank page
    # Paginate: 20 text lines per page + header (so each sample doc is 2 pages).
    per_page = 20
    pages = [lines[i:i + per_page] for i in range(0, len(lines), per_page)] or [[]]

    # Object ids: 1: catalog, 2: pages, 3: font; then per page: page obj + content obj.
    n_pages = len(pages)
    page_obj_ids = [4 + 2 * i for i in range(n_pages)]
    content_obj_ids = [5 + 2 * i for i in range(n_pages)]
    total = 3 + 2 * n_pages

    def content_stream(page_lines: list[str]) -> bytes:
        ops = ["BT /F1 11 Tf 50 740 Td 15 TL"]
        ops.append(f"({ _escape(HEADER) }) Tj T*")
        ops.append(f"({ _escape('') }) Tj T*")
        for ln in page_lines:
            if not ln:
                ops.append("T*")
            else:
                # Long lines are already wrapped; split defensively.
                for part in _wrap(ln, 95) if len(ln) > 95 else [ln]:
                    ops.append(f"({ _escape(part) }) Tj T*")
        ops.append("ET")
        return "\n".join(ops).encode("latin-1", "replace")

    streams = [content_stream(p) for p in pages]
    objs: dict[int, bytes] = {}
    kids = " ".join(f"{i} 0 R" for i in page_obj_ids)
    objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[2] = f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode()
    objs[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    for pid, cid, stream in zip(page_obj_ids, content_obj_ids, streams):
        objs[pid] = (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                     f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>").encode()
        objs[cid] = b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"

    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for i in range(1, total + 1):
        offsets[i] = len(out)
        out += f"{i} 0 obj\n".encode() + objs[i] + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {total + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for i in range(1, total + 1):
        out += f"{offsets[i]:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {total + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n").encode()
    path.write_bytes(bytes(out))
    print(f"Wrote {path} ({n_pages} pages)")


CLOUD_POLICY = [
    "1. Overview. This Cloud Infrastructure Policy governs how Acme Corp designs, deploys, and operates its cloud systems. It applies to all engineering, data, and operations teams. The policy was approved in January 2024 and is reviewed every twelve months by the Cloud Governance Board.",
    "2. Cloud Infrastructure. All production workloads run in Amazon Web Services in the us-east-1 region. A secondary disaster recovery region is us-west-2. Production services run on Amazon EKS Kubernetes clusters, and all infrastructure is provisioned with Terraform. No production resource may be created manually through the AWS console.",
    "All production data is backed up every 24 hours and backups are retained for 30 days. The recovery time objective (RTO) is 4 hours and the recovery point objective (RPO) is 1 hour. Backup restores are tested every quarter and the test results are recorded by the platform team.",
    "3. Data Security. All production data must be encrypted with AES-256 encryption at rest and TLS 1.2 or higher in transit. Multi-factor authentication is required for all production access, without exception. Secrets and API keys must be stored in AWS Secrets Manager and must never be committed to source code.",
    "Access to production systems is reviewed every quarter, and access that is no longer needed must be removed within 5 business days. All production databases are private, with no public internet access. Security patches for critical vulnerabilities must be applied within 72 hours of release.",
    "4. Incident Response. Any suspected security incident must be reported to the security team within 1 hour of discovery. The incident commander declares the severity, coordinates the response, and writes a postmortem within 5 business days of resolution. Customer notification, when required, is handled by the legal team.",
    "5. Compliance and Audit. Acme Corp maintains SOC 2 Type II certification and complies with GDPR for customer data from the European Union. An external audit is completed once per year. Employees must complete security training every year, and new engineers must complete it within their first 30 days.",
    "6. Cost Management. Cloud spending is reviewed monthly by the platform team. Any service whose monthly cost exceeds 10,000 dollars requires approval from the engineering manager. Unused resources must be deleted within 14 days of being identified.",
]

FIN_2024 = [
    "Acme Corp Financial Summary 2024. This document summarises the financial results for the fiscal year ending 31 December 2024. All figures are in US dollars and are unaudited.",
    "Revenue. Total revenue for 2024 was 12.4 million dollars, an increase of 18 percent compared with 2023. Subscription revenue was 9.8 million dollars and professional services revenue was 2.6 million dollars. The company added 42 new enterprise customers during the year.",
    "Profitability. Net profit for 2024 was 1.8 million dollars. Gross margin was 68 percent. Operating expenses were 6.6 million dollars, of which engineering was 3.1 million dollars and sales and marketing was 2.4 million dollars.",
    "Cloud Spending. Total cloud infrastructure spending in 2024 was 1.2 million dollars, of which Amazon Web Services accounted for 0.9 million dollars. Cloud spending was 9.7 percent of total revenue.",
    "People. Headcount at the end of 2024 was 84 employees, up from 71 at the end of 2023. The engineering team had 38 people and the sales team had 19 people. Employee attrition for the year was 9 percent.",
    "Outlook. For 2025 the company expects revenue growth of 20 to 25 percent, driven by the new analytics product launched in November 2024. The board approved a 2025 cloud budget of 1.5 million dollars.",
]

FIN_2025 = [
    "Acme Corp Financial Summary 2025. This document summarises the financial results for the fiscal year ending 31 December 2025. All figures are in US dollars and are unaudited.",
    "Revenue. Total revenue for 2025 was 15.8 million dollars, an increase of 27 percent compared with 2024. Subscription revenue was 13.1 million dollars and professional services revenue was 2.7 million dollars. The company added 58 new enterprise customers during the year.",
    "Profitability. Net profit for 2025 was 2.6 million dollars. Gross margin was 71 percent. Operating expenses were 8.5 million dollars, of which engineering was 4.2 million dollars and sales and marketing was 3.0 million dollars.",
    "Cloud Spending. Total cloud infrastructure spending in 2025 was 1.45 million dollars, of which Amazon Web Services accounted for 1.1 million dollars. Cloud spending was 9.2 percent of total revenue. The analytics product launched in 2024 contributed 2.3 million dollars of revenue in 2025.",
    "People. Headcount at the end of 2025 was 102 employees, up from 84 at the end of 2024. The engineering team had 47 people and the sales team had 24 people. Employee attrition for the year was 8 percent.",
    "Outlook. For 2026 the company expects revenue growth of 18 to 22 percent. The board approved a 2026 cloud budget of 1.8 million dollars, and the company plans to open a second office in Austin, Texas.",
]


def main() -> None:
    write_pdf(OUT / "cloud-infrastructure-policy.pdf", "Cloud Infrastructure Policy", CLOUD_POLICY)
    write_pdf(OUT / "financial-summary-2024.pdf", "Financial Summary 2024", FIN_2024)
    write_pdf(OUT / "financial-summary-2025.pdf", "Financial Summary 2025", FIN_2025)


if __name__ == "__main__":
    main()
