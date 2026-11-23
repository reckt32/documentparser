"""Report page: tax."""

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

from backend.analysis.llm_sections import compute_regime_comparison
from backend.reports.flowables import SavingCardFlowable, TagFlowable
from backend.reports.helpers import _as_dict, _as_list, _fmt_rs, _num
from backend.reports.theme import _report_styles


def build_page_tax(client_facts, allocation_output):
    styles = _report_styles()
    itr = client_facts.get("itr") or {}
    gross = _num(itr.get("gross_total_income") or (client_facts.get("income") or {}).get("annualIncome"), 0)
    deductions = _as_list(itr.get("deductions_claimed"))
    claimed = {"80C": 0, "80D": 0, "80CCD_1B": 0, "other": 0}
    for d in deductions:
        d = _as_dict(d)
        sec = str(d.get("section") or "").upper().replace(" ", "")
        amt = _num(d.get("amount"), 0)
        if sec.startswith("80CCD") or "NPS" in sec:
            claimed["80CCD_1B"] += amt
        elif sec.startswith("80DD") or sec.startswith("80DDB"):
            claimed["other"] += amt
        elif sec.startswith("80D"):
            claimed["80D"] += amt
        elif sec.startswith("80C"):
            claimed["80C"] += amt
        else:  # 24(b) home-loan interest, 80DD, 80E, 80G ... (old regime only)
            claimed["other"] += amt

    current = compute_regime_comparison(gross, claimed["80C"], claimed["80D"], claimed["80CCD_1B"], other_deductions=claimed["other"])
    optimized = compute_regime_comparison(gross, 150000, 75000, 50000, other_deductions=claimed["other"])
    selected = str(itr.get("tax_regime") or (client_facts.get("tax") or {}).get("tax_regime") or "").lower()
    verdict = regime_verdict(selected, current, optimized)
    def _tax_cell(val, better):
        col = "#27AE60" if better else "#C0392B"
        return Paragraph(f"<b><font color='{col}'>{_fmt_rs(val, False)}</font></b>", styles["table"])

    # Top Tables and Card
    comparison_rows = [[
        Paragraph("SCENARIO", styles["table_head_dark"]), 
        Paragraph("OLD REGIME", styles["table_head_dark"]), 
        Paragraph("NEW REGIME", styles["table_head_dark"]), 
        Paragraph("BETTER", styles["table_head_dark"])
    ]]
    
    for label, res in [("Current ITR", current), ("Max Deductions", optimized)]:
        comparison_rows.append([
            Paragraph(label, styles["table"]),
            _tax_cell(res["old_regime"]["tax_liability"], res["better_regime"] == "old"),
            _tax_cell(res["new_regime"]["tax_liability"], res["better_regime"] == "new"),
            TagFlowable(f"✓ {res['better_regime'].title()}", bg_tint=True)
        ])
        
    comp_table = Table(comparison_rows, colWidths=[90, 80, 80, 70])
    comp_table.setStyle(TableStyle([
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F8FAFC")),
        ("LINEBELOW", (0, 0), (-1, -2), 0.5, colors.HexColor("#E2E8F0")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    
    saving_card = SavingCardFlowable(verdict["saving"], width=225, height=120, subtext=verdict["card_note"])
    
    top_split = Table([[comp_table, Spacer(1, 1), saving_card]], colWidths=[320, 20, 225])
    top_split.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    
    # Bottom Actions Table
    action_rows = [[
        Paragraph("#", styles["table_head_dark"]), 
        Paragraph("ACTION", styles["table_head_dark"]), 
        Paragraph("WHY", styles["table_head_dark"]), 
        Paragraph("HOW / NOTE", styles["table_head_dark"])
    ]]
    
    std_deduction = 75000 if verdict["regime"] == "new" else 50000
    raw_actions = [
        verdict["action"],
        ("Maximise Employer NPS", "Deductible under both regimes", "Up to 14% of Basic (New) / 10% (Old) via Section 80CCD(2)"),
        ("Hold Equity Funds >1 Year", "LTCG 12.5% vs STCG 20%", "Avoid redemptions before 12-month mark"),
        ("Claim Standard Deduction", f"{_fmt_rs(std_deduction, False)} automatically applied", "Confirm with payroll / CA before filing"),
    ]

    for i, (act, why, how) in enumerate(raw_actions):
        action_rows.append([
            Paragraph(str(i+1), styles["table"]),
            Paragraph(f"<b>{act}</b>", styles["table"]),
            Paragraph(why, styles["table"]),
            Paragraph(how, styles["table"])
        ])
        
    actions_table = Table(action_rows, colWidths=[30, 130, 150, 160])
    actions_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
    ]))

    return [
        Spacer(1, 16),
        Paragraph("TAX ANALYSIS", ParagraphStyle("ta", parent=styles["label"], textColor=colors.HexColor("#A8813C"), spaceAfter=2)),
        Paragraph("Regime Comparison & Structured Actions", ParagraphStyle("mk_tax_title", parent=styles["h2"], fontName="Times-Bold", fontSize=26, leading=30)),
        Spacer(1, 24),
        Paragraph("OLD VS NEW REGIME", ParagraphStyle("ovn", parent=styles["label"], textColor=colors.HexColor("#64748B"), fontSize=8)),
        Spacer(1, 8),
        top_split,
        Spacer(1, 32),
        Paragraph("KEY ACTIONS — WHAT, WHY & HOW", ParagraphStyle("ka", parent=styles["label"], textColor=colors.HexColor("#A8813C"), spaceAfter=8)),
        actions_table
    ]


def regime_verdict(selected, current, optimized):
    """Pick the regime to recommend and how to word it.

    current   = comparison on the deductions the client actually claims.
    optimized = comparison if 80C / 80D / 80CCD(1B) are maxed out.
    New-regime tax is the same in both (no deductions), so optimized["savings"]
    is what maxing deductions under Old would save versus staying on New.
    """
    cur_save = _num(current.get("savings"), 0)
    opt_save = _num(optimized.get("savings"), 0)
    old_now = _num(current["old_regime"]["tax_liability"], 0)
    old_max = _num(optimized["old_regime"]["tax_liability"], 0)
    new_tax = _num(current["new_regime"]["tax_liability"], 0)
    on = selected if selected in ("old", "new") else None

    if current["better_regime"] == "old":
        if on == "old":
            extra = old_now - old_max
            how = (f"Maxing 80C/80D/NPS could cut a further {_fmt_rs(extra, False)}/year" if extra > 0
                   else "Keep claiming your current deductions")
            return {"regime": "old", "saving": cur_save, "card_note": "by staying on the Old Tax Regime",
                    "action": ("Stay on Old Regime", f"Saves {_fmt_rs(cur_save, False)}/year vs New Regime", how)}
        return {"regime": "old", "saving": cur_save, "card_note": "by switching to the Old Tax Regime",
                "action": ("Switch to Old Regime", f"Your deductions save {_fmt_rs(cur_save, False)}/year vs New Regime",
                           "Opt for Old Regime while filing ITR; inform employer for TDS")}

    # New regime wins on today's deductions.
    if optimized["better_regime"] == "old" and opt_save > 0:
        how = f"Old Regime would save {_fmt_rs(opt_save, False)}/year if you max out 80C (Rs. 1.5L), 80D and NPS (80CCD-1B)"
        if on == "old":
            return {"regime": "new", "saving": cur_save, "card_note": "by switching to the New Tax Regime",
                    "action": ("Switch to New Regime, or max deductions", f"Saves {_fmt_rs(cur_save, False)}/year on current deductions", how)}
        return {"regime": "new", "saving": opt_save, "card_note": "by maxing deductions under the Old Regime",
                "action": ("Review Old Regime with full deductions", f"New Regime is cheaper today ({_fmt_rs(new_tax, False)} tax)", how)}

    if on == "old":
        return {"regime": "new", "saving": cur_save, "card_note": "by switching to the New Tax Regime",
                "action": ("Switch to New Regime", f"Saves {_fmt_rs(cur_save, False)}/year vs Old Regime",
                           "Even with maximum deductions Old Regime costs more; inform employer before April")}
    return {"regime": "new", "saving": 0, "card_note": "New Regime is already your best option",
            "action": ("Stick with New Regime", "Lowest tax even if you max out every Old Regime deduction",
                       f"Old Regime with full deductions would cost {_fmt_rs(old_max - new_tax, False)}/year more")}
