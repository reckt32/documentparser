"""Report page: tax."""

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

from backend.analysis.llm_sections import compute_regime_comparison, normalize_tax_regime
from backend.reports.flowables import SavingCardFlowable, TagFlowable
from backend.reports.helpers import _as_dict, _as_list, _fmt_rs, _num
from backend.reports.theme import _report_styles


def build_page_tax(client_facts, allocation_output):
    styles = _report_styles()
    t = tax_regime_verdict(client_facts)
    current, optimized, verdict = t["current"], t["optimized"], t["verdict"]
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
    
    saving_card = SavingCardFlowable(verdict["saving"], width=225, height=120, subtext=verdict["card_note"],
                                     label=verdict["card_label"])
    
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
        Paragraph("OLD VS NEW REGIME" + (f" — YOU ARE ON THE {t['selected'].upper()} REGIME" if t["selected"] else ""),
                  ParagraphStyle("ovn", parent=styles["label"], textColor=colors.HexColor("#64748B"), fontSize=8)),
        Spacer(1, 8),
        top_split,
        Spacer(1, 32),
        Paragraph("KEY ACTIONS — WHAT, WHY & HOW", ParagraphStyle("ka", parent=styles["label"], textColor=colors.HexColor("#A8813C"), spaceAfter=8)),
        actions_table
    ]


def tax_regime_verdict(client_facts):
    """Old-vs-New comparison + recommendation for the client's selected regime.
    Shared by the tax page, action-plan roadmap and review schedule."""
    itr = client_facts.get("itr") or {}
    gross = _num(itr.get("gross_total_income") or (client_facts.get("income") or {}).get("annualIncome"), 0)
    claimed = {"80C": 0, "80D": 0, "80CCD_1B": 0, "other": 0}
    for d in _as_list(itr.get("deductions_claimed")):
        d = _as_dict(d)
        sec = str(d.get("section") or "").upper().replace(" ", "")
        amt = _num(d.get("amount"), 0)
        if sec.startswith("80CCD") or "NPS" in sec:
            claimed["80CCD_1B"] += amt
        elif sec.startswith("80DD"):
            claimed["other"] += amt
        elif sec.startswith("80D"):
            claimed["80D"] += amt
        elif sec.startswith("80C"):
            claimed["80C"] += amt
        else:  # 24(b) home-loan interest, 80DD, 80E, 80G ... (old regime only)
            claimed["other"] += amt
    current = compute_regime_comparison(gross, claimed["80C"], claimed["80D"], claimed["80CCD_1B"], other_deductions=claimed["other"])
    optimized = compute_regime_comparison(gross, 150000, 75000, 50000, other_deductions=claimed["other"])
    selected = normalize_tax_regime((client_facts.get("tax") or {}).get("tax_regime") or itr.get("tax_regime"))
    return {"selected": selected, "current": current, "optimized": optimized,
            "verdict": regime_verdict(selected, current, optimized)}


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
    on = normalize_tax_regime(selected)

    def out(regime, switch, saving, label, note, action, timeline):
        return {"regime": regime, "switch": switch, "saving": saving, "card_label": label,
                "card_note": note, "action": action, "timeline": timeline}

    if current["better_regime"] == "old":
        if on == "old":
            extra = old_now - old_max
            how = (f"Maxing 80C/80D/NPS could cut a further {_fmt_rs(extra, False)}/year" if extra > 0
                   else "Keep claiming your current deductions")
            return out("old", False, cur_save, "SAVING VS NEW REGIME", "Stay on the Old Tax Regime",
                       ("Stay on Old Regime", f"Saves {_fmt_rs(cur_save, False)}/year vs New Regime", how),
                       "Stay on Old Regime")
        return out("old", True, cur_save, "POTENTIAL ANNUAL SAVING", "by switching to the Old Tax Regime",
                   ("Switch to Old Regime", f"Your current deductions save {_fmt_rs(cur_save, False)}/year vs New Regime",
                    "Opt for Old Regime while filing ITR; inform employer for TDS"),
                   "Switch to Old Regime")

    # New regime is cheaper on the deductions claimed today.
    if optimized["better_regime"] == "old" and opt_save > 0:
        how = f"Max out 80C (Rs. 1.5L), 80D and NPS 80CCD(1B), then file under Old Regime"
        if on == "old":
            return out("new", True, cur_save, "POTENTIAL ANNUAL SAVING", "by switching to the New Tax Regime",
                       ("Switch to New Regime", f"Saves {_fmt_rs(cur_save, False)}/year on your current deductions",
                        f"Or stay on Old and max out deductions to save {_fmt_rs(opt_save, False)}/year vs New"),
                       "Switch to New (or max Old deductions)")
        return out("new", False, opt_save, "POSSIBLE SAVING IN OLD REGIME", "only if you max out 80C, 80D & NPS",
                   ("Stay on New unless you max deductions",
                    f"New Regime is cheaper today; Old would save {_fmt_rs(opt_save, False)}/year with full deductions", how),
                   "Stay on New, or max deductions + Old")

    if on == "old":
        return out("new", True, cur_save, "POTENTIAL ANNUAL SAVING", "by switching to the New Tax Regime",
                   ("Switch to New Regime", f"Saves {_fmt_rs(cur_save, False)}/year vs Old Regime",
                    "Even with maximum deductions Old Regime costs more; inform employer before April"),
                   "Switch to New Regime")
    stick = "Stick with New Regime" if on == "new" else "Choose New Regime"
    return out("new", on != "new", 0 if on == "new" else cur_save,
               "SAVING FROM SWITCHING" if on == "new" else "POTENTIAL ANNUAL SAVING",
               "No switch needed: stick with the New Regime" if on == "new" else "by choosing the New Tax Regime",
               (stick, "Lowest tax even if you max out every Old Regime deduction",
                f"Old Regime with full deductions would cost {_fmt_rs(old_max - new_tax, False)}/year more"),
               stick)
