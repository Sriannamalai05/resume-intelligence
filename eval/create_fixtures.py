from pathlib import Path
import argparse
from docx import Document

RESUMES = {
    "Mira_Sen.docx": [
        "Name: Mira Sen",
        "PROFESSIONAL EXPERIENCE",
        "Data Analyst at Northstar Labs | January 2023 - December 2024",
        "Built sales forecasting dashboards with Python, SQL, Tableau, and Excel.",
        "PROJECTS",
        "Retail Demand Forecasting: used XGBoost and Python to reduce stockout rate by 12%.",
        "EDUCATION",
        "BSc Statistics, Riverbend University | CGPA: 8.6/10",
        "Class XII: 88% | Class X: 92%",
        "CERTIFICATIONS",
        "Google Data Analytics Professional Certificate",
        "SKILLS",
        "Python, SQL, Tableau, Excel, XGBoost",
    ],
    "Arjun_Rao.docx": [
        "Name: Arjun Rao",
        "PROFESSIONAL EXPERIENCE",
        "Software Engineer at CedarWorks Systems | March 2021 - Present",
        "Built backend services with Java, Spring Boot, PostgreSQL, and Docker.",
        "PROJECTS",
        "Inventory API: designed REST endpoints for inventory tracking and order updates.",
        "EDUCATION",
        "BTech Computer Science, Lakeview Institute of Technology | CGPA: 8.9/10",
        "Class XII: 91% | Class X: 94%",
        "CERTIFICATIONS",
        "AWS Certified Cloud Practitioner",
        "SKILLS",
        "Java, Spring Boot, PostgreSQL, Docker",
    ],
    "Nila_Das.docx": [
        "Name: Nila Das",
        "PROFESSIONAL EXPERIENCE",
        "QA Automation Engineer at Bright Harbor Digital | June 2022 - May 2025",
        "Automated browser tests using Rust, Playwright, and TypeScript.",
        "PROJECTS",
        "ReleaseGuard: created a Rust test runner that shortened regression checks by 30%.",
        "EDUCATION",
        "BSc Information Technology, Westbridge College | CGPA: 7.9/10",
        "Class XII: 86% | Class X: 90%",
        "SKILLS",
        "Rust, Playwright, TypeScript, test automation",
    ],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, lines in RESUMES.items():
        doc = Document()
        for line in lines:
            doc.add_paragraph(line)
        doc.save(args.output_dir / name)
    print(f"Created {len(RESUMES)} synthetic resumes in {args.output_dir}")


if __name__ == "__main__":
    main()
