"""Student-friendly offline RTI tools: letter drafts, filing deadlines, and keyword highlighting."""
import html
import re
from datetime import date, timedelta


def calculate_rti_deadlines(filing_date, life_or_liberty=False, transferred=False):
    """Return key statutory RTI Act, 2005 deadlines starting from filing_date."""
    if not isinstance(filing_date, date):
        raise ValueError("filing_date must be a datetime.date object")

    transfer_deadline = filing_date + timedelta(days=5)
    # Section 7(1): 30 days (or 48 hours for life or liberty).
    # Note: If transferred under s.6(3), the receiving PIO's 30 days runs from receipt of transfer.
    pio_days = 2 if life_or_liberty else (35 if transferred else 30)
    pio_deadline = filing_date + timedelta(days=pio_days)
    first_appeal_end = pio_deadline + timedelta(days=30)
    faa_disposal_30 = first_appeal_end + timedelta(days=30)
    faa_disposal_45 = first_appeal_end + timedelta(days=45)
    second_appeal_end = faa_disposal_30 + timedelta(days=90)

    return {
        "filing_date": filing_date,
        "transfer_deadline": transfer_deadline,
        "pio_deadline": pio_deadline,
        "pio_label": "48 hours (Section 7(1) Proviso)" if life_or_liberty else "30 days (Section 7(1))",
        "first_appeal_end": first_appeal_end,
        "faa_disposal_30": faa_disposal_30,
        "faa_disposal_45": faa_disposal_45,
        "second_appeal_end": second_appeal_end,
    }


def generate_rti_application(
    department,
    pio_address,
    questions,
    applicant_name="[YOUR FULL NAME]",
    applicant_address="[YOUR POSTAL ADDRESS]",
    bpl=False,
    payment_details="Rs. 10 (Central RTI Rules, 2012 - Rule 3)",
    language="English",
    today=None,
):
    """Generate a structured Section 6(1) RTI Application letter in English or Hindi."""
    today_str = (today or date.today()).strftime("%d-%m-%Y")
    clean_questions = [q.strip() for q in questions if q and q.strip()]
    numbered = "\n".join(f"{i}. {q}" for i, q in enumerate(clean_questions, start=1)) or "1. [Describe the information sought clearly]"

    if language == "Hindi":
        fee_line = (
            "मैं गरीबी रेखा से नीचे (BPL) श्रेणी से संबंधित हूँ और RTI नियम 2012 के नियम 5 के अंतर्गत शुल्क से छूट हेतु वैध BPL प्रमाणपत्र की प्रति संलग्न कर रहा/रही हूँ।"
            if bpl
            else f"आवेदन शुल्क विवरण: {payment_details}"
        )
        return (
            f"दिनांक: {today_str}\n\n"
            f"सेवा में,\n"
            f"केंद्रीय / राज्य जन सूचना अधिकारी (PIO),\n"
            f"{department or '[विभाग / कार्यालय का नाम]'}\n"
            f"{pio_address or '[कार्यालय का पता]'}\n\n"
            f"विषय: सूचना का अधिकार अधिनियम, 2005 की धारा 6(1) के अंतर्गत सूचना प्राप्त करने हेतु आवेदन।\n\n"
            f"महोदय / महोदया,\n\n"
            f"कृपया सूचना का अधिकार अधिनियम, 2005 की धारा 6(1) के अंतर्गत निम्नलिखित सूचना उपलब्ध कराने का कष्ट करें:\n\n"
            f"{numbered}\n\n"
            f"{fee_line}\n"
            f"यदि यह विषय किसी अन्य लोक प्राधिकारी से संबंधित है, तो कृपया धारा 6(3) के अंतर्गत 5 दिनों के भीतर इसे संबंधित अधिकारी को अंतरित करें।\n\n"
            f"भवदीय,\n"
            f"{applicant_name}\n"
            f"{applicant_address}\n"
            f"संपर्क (वैकल्पिक): [EMAIL / PHONE]\n"
        )

    fee_line = (
        "I belong to the Below Poverty Line (BPL) category and enclose a copy of my valid BPL certificate "
        "for fee exemption under Section 7(5) proviso / Central RTI Rules, 2012 (Rule 5)."
        if bpl
        else f"Application Fee Details: {payment_details}"
    )
    return (
        f"Date: {today_str}\n\n"
        f"To,\n"
        f"The Public Information Officer (PIO),\n"
        f"{department or '[Name of Department / Public Authority]'}\n"
        f"{pio_address or '[Office Address]'}\n\n"
        f"Subject: Application for Information under Section 6(1) of the Right to Information Act, 2005.\n\n"
        f"Sir / Madam,\n\n"
        f"Kindly provide the following information under Section 6(1) of the RTI Act, 2005:\n\n"
        f"{numbered}\n\n"
        f"{fee_line}\n\n"
        f"Note: Under Section 6(2), an applicant is not required to give any reason for requesting information. "
        f"If any part of this request is held by another public authority, kindly transfer it within 5 days under Section 6(3) "
        f"and inform me immediately.\n\n"
        f"Yours faithfully,\n"
        f"{applicant_name}\n"
        f"{applicant_address}\n"
        f"Contact (optional): [EMAIL / PHONE]\n"
    )


def generate_first_appeal(
    department,
    faa_address,
    rti_date,
    pio_name_or_office,
    ground,
    brief_facts,
    applicant_name="[YOUR FULL NAME]",
    applicant_address="[YOUR POSTAL ADDRESS]",
    language="English",
    today=None,
):
    """Generate a structured Section 19(1) First Appeal draft in English or Hindi."""
    today_str = (today or date.today()).strftime("%d-%m-%Y")
    rti_date_str = rti_date.strftime("%d-%m-%Y") if isinstance(rti_date, date) else str(rti_date)

    if language == "Hindi":
        return (
            f"दिनांक: {today_str}\n\n"
            f"सेवा में,\n"
            f"प्रथम अपीलीय अधिकारी (First Appellate Authority),\n"
            f"{department or '[विभाग / कार्यालय का नाम]'}\n"
            f"{faa_address or '[अपीलीय अधिकारी का पता]'}\n\n"
            f"विषय: सूचना का अधिकार अधिनियम, 2005 की धारा 19(1) के अंतर्गत प्रथम अपील।\n\n"
            f"महोदय / महोदया,\n\n"
            f"1. मूल RTI आवेदन दिनांक: {rti_date_str}\n"
            f"2. संबंधित जन सूचना अधिकारी (PIO): {pio_name_or_office or '[PIO का विवरण]'}\n"
            f"3. अपील का आधार: {ground}\n\n"
            f"संक्षिप्त तथ्य एवं निवेदन:\n"
            f"{brief_facts or '[कृपया अपने आवेदन और उत्तर न मिलने या अस्वीकृति का संक्षिप्त विवरण लिखें]'}\n\n"
            f"अतः आपसे अनुरोध है कि धारा 19(1) के अंतर्गत मेरी अपील स्वीकार करें और PIO को निःशुल्क / उचित सूचना उपलब्ध कराने का निर्देश दें।\n\n"
            f"भवदीय,\n"
            f"{applicant_name}\n"
            f"{applicant_address}\n"
        )

    return (
        f"Date: {today_str}\n\n"
        f"To,\n"
        f"The First Appellate Authority (FAA),\n"
        f"{department or '[Name of Department / Public Authority]'}\n"
        f"{faa_address or '[FAA Office Address]'}\n\n"
        f"Subject: First Appeal under Section 19(1) of the Right to Information Act, 2005.\n\n"
        f"Sir / Madam,\n\n"
        f"1. Date of Original RTI Application: {rti_date_str}\n"
        f"2. Concerned PIO: {pio_name_or_office or '[PIO Name / Designation]'}\n"
        f"3. Ground of Appeal: {ground}\n\n"
        f"Brief Facts and Relief Sought:\n"
        f"{brief_facts or '[State what information was requested, when it was sent, and why you are aggrieved]'}\n\n"
        f"Prayer: Under Section 19(1) and Section 19(6) (disposal within 30 days, extendable up to 45 days for reasons recorded in writing), "
        f"I respectfully request you to direct the PIO to furnish the requested information. "
        f"(If delayed beyond the Section 7(1) time limit, kindly note information is to be provided free of charge under Section 7(6).)\n\n"
        f"Yours faithfully,\n"
        f"{applicant_name}\n"
        f"{applicant_address}\n"
    )


def highlight_keywords_html(text, terms):
    """Safely HTML-escape passage text and highlight matched search keywords."""
    escaped = html.escape(text)
    unique_terms = sorted({t for t in terms if len(t) >= 3}, key=len, reverse=True)[:12]
    if not unique_terms:
        return escaped
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in unique_terms) + r"\w*)\b",
        re.IGNORECASE,
    )
    return pattern.sub(
        r"<mark style='background-color:#fef08a;padding:0 2px;border-radius:3px;'>\1</mark>",
        escaped,
    )
