"""Generate perfectly formatted Word deliverables matching CNS_MAFSI_Single_Column.tex:
  1. paper/CNS_MAFSI_Revised_Manuscript.docx (A4, 2.54 cm margins, Times New Roman 11 pt,
     justified, 1.15 line spacing, 6 pt after, native Heading 1/2, editable tables,
     embedded 600 DPI figures, page numbers, single column, black on white).
  2. paper/CNS_MAFSI_Editing_Audit.docx (complete itemized editing & verification audit).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIG_DIR = PAPER / "figures"

BLACK = RGBColor(0, 0, 0)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    run.font.color.rgb = BLACK
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls('w'))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls('w'))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls('w'))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls('w'))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def set_booktabs_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def configure_doc() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(2.54)
    sec.right_margin = Cm(2.54)
    add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for lvl, sz in [("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)]:
        st = doc.styles[lvl]
        st.font.name = "Times New Roman"
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = BLACK
        st.paragraph_format.space_before = Pt(12 if lvl == "Heading 1" else 9)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.line_spacing = 1.15
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        st.paragraph_format.keep_with_next = True
    return doc


def add_p(doc: Document, text: str, bold_prefix: str | None = None, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
          space_after: float = 6.0, italic: bool = False, size: float = 11.0, bold: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(size)
        rb.font.bold = True
        rb.font.color.rgb = BLACK
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = BLACK


def add_eq(doc: Document, eq_text: str, eq_num: str) -> None:
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    c0.width = Cm(14.0)
    c1.width = Cm(1.9)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(3)
    p0.paragraph_format.space_after = Pt(3)
    r0 = p0.add_run(eq_text)
    r0.font.name = "Times New Roman"
    r0.font.size = Pt(11)
    r0.font.italic = True
    r0.font.color.rgb = BLACK

    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(3)
    p1.paragraph_format.space_after = Pt(3)
    r1 = p1.add_run(f"({eq_num})")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(11)
    r1.font.color.rgb = BLACK
    # Remove borders on equation layout table
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:bottom w:val="none"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
    )
    tbl._tbl.tblPr.append(borders)


def add_tbl(doc: Document, caption: str, headers: list[str], rows: list[list[str]], font_pt: float = 8.5) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    rc = p.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10)
    rc.font.bold = True
    rc.font.color.rgb = BLACK

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_booktabs_borders(tbl)
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cp = cell.paragraphs[0]
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_before = Pt(2)
        cp.paragraph_format.space_after = Pt(2)
        cp.paragraph_format.line_spacing = 1.05
        rh = cp.add_run(h)
        rh.font.name = "Times New Roman"
        rh.font.size = Pt(font_pt)
        rh.font.bold = True
        rh.font.color.rgb = BLACK

    for i, rdata in enumerate(rows):
        for j, val in enumerate(rdata):
            cell = tbl.rows[i + 1].cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cp = cell.paragraphs[0]
            cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.space_before = Pt(1.5)
            cp.paragraph_format.space_after = Pt(1.5)
            cp.paragraph_format.line_spacing = 1.05
            rv = cp.add_run(val)
            rv.font.name = "Times New Roman"
            rv.font.size = Pt(font_pt)
            rv.font.color.rgb = BLACK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(6)


def add_fig(doc: Document, filename: str, caption: str, width_cm: float = 15.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(FIG_DIR / filename), width=Cm(width_cm))

    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_after = Pt(8)
    pc.paragraph_format.line_spacing = 1.1
    rc = pc.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(9.5)
    rc.font.italic = True
    rc.font.color.rgb = BLACK


def format_bib_entries(bib_path: Path) -> list[str]:
    raw = bib_path.read_text()
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip().startswith("@article")]
    formatted = []
    for b in blocks:
        fields = {}
        for m in re.finditer(r'(\w+)\s*=\s*\{(.*?)\}(?:,|\s*\n|\s*\})', b, flags=re.S):
            fields[m.group(1).lower()] = re.sub(r'\s+', ' ', m.group(2)).strip()
        auth = fields.get("author", "").replace(" and ", ", ")
        yr = fields.get("year", "")
        title = fields.get("title", "").replace(r"\&", "&").replace("--", "–")
        journal = fields.get("journal", "").replace(r"\&", "&")
        vol = fields.get("volume", "")
        num = fields.get("number", "")
        pg = fields.get("pages", "").replace("--", "–")
        doi = fields.get("doi", "")
        line = f"{auth} ({yr}). {title}. {journal}"
        if vol:
            line += f", {vol}"
        if num:
            line += f"({num})"
        if pg:
            line += f", {pg}"
        line += "."
        if doi:
            line += f" https://doi.org/{doi}"
        formatted.append(line)
    return sorted(formatted)


def build_manuscript_docx() -> None:
    doc = configure_doc()

    # Title & Author (single column, centred, black on white)
    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt.paragraph_format.space_before = Pt(4)
    pt.paragraph_format.space_after = Pt(10)
    rt = pt.add_run("A Neuro-Symbolic Multi-Agent Intelligence Framework for Causal Systemic Risk Propagation, Contagion Modelling and Adaptive Financial Stability Optimisation")
    rt.font.name = "Times New Roman"; rt.font.size = Pt(16); rt.font.bold = True; rt.font.color.rgb = BLACK

    add_p(doc, "Rupesh Kohli\nIndependent Researcher\nRepository: https://github.com/kohlirupesh19/neuro-symbolic-financial-stability\nEmail: kohlirupesh12@gmail.com",
          align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12, size=11)

    # Abstract & Keywords (unnumbered)
    add_p(doc, "Abstract", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=12, space_after=4)
    add_p(doc, (
        "Forecasting systemic financial distress requires modelling nonlinear feedback across macroeconomic shocks, bilateral exposures, "
        "funding withdrawals, and fire-sale liquidations under explicit regulatory constraints. Existing approaches either rely on static "
        "clearing rules without learned temporal dynamics or deploy unconstrained predictors disconnected from adaptive policy control. "
        "This paper presents CNS-MAFSI (Causal Neuro-Symbolic Multi-Agent Financial Stability Intelligence), an executable five-module "
        "framework. It integrates: (i) a dynamic directed causal financial knowledge graph separating 558 domain-assumed contractual edges "
        "from 229 statistical correlation edges; (ii) a neuro-symbolic reasoning engine encoding eight Basel III-aligned rules via "
        "differentiable constraint penalties and auditable violation reports; (iii) five communicating agents operating over a synchronous "
        "message bus; (iv) a multi-task temporal graph neural network (CNS-TGNN); and (v) a constrained Model-Predictive Control (SLSQP) "
        "stability optimiser. Evaluation uses a reproducible hybrid dataset combining 299 real monthly US macroeconomic observations from "
        "FRED (2001–2025) with a calibrated synthetic financial network of 60 entities, 48 monthly steps, and 60 independent scenarios "
        "(172,800 institution-time rows) under strictly scenario-disjoint splits. On held-out test scenarios, CNS-TGNN achieves the highest "
        "system-wide instability R² (0.9965) among eight predictive models and significantly outperforms LSTM in Brier score (Holm-adjusted "
        "p = 0.0367). Conversely, gradient-boosted trees lead single-institution active-only onset prediction (LightGBM PR-AUC = 0.8656 versus "
        "0.7592). Controlled 20-seed ablations confirm that removing vulnerability alerts to the policy agent raises systemic losses by "
        "109.7% and triples final defaults (21.5% to 67.8%). Cross-topology tests show that adaptive MPC lowers intervention cost across "
        "core–periphery, Erdős–Rényi, and scale-free networks, but exhibits higher variance and under-intervention under scale-free hub "
        "cascades relative to centrality-weighted bailouts. Findings represent simulation-based methodological evidence and underscore the "
        "need for empirical supervisory calibration before operational deployment."
    ))
    add_p(doc, "systemic risk forecasting; financial contagion; neuro-symbolic AI; multi-agent simulation; temporal graph neural networks; adaptive policy optimisation.",
          bold_prefix="Keywords: ", space_after=10)

    # Section 1
    doc.add_heading("1. Introduction", level=1)
    add_p(doc, "Systemic financial risk describes the danger that localized distress triggers widespread disruption across interconnected institutions and markets. Financial contagion spreads when losses at one entity impair its counterparties, deplete liquidity buffers, and depress shared asset prices (Brunnermeier, 2009; Acemoglu et al., 2015). Liquidity and solvency shocks reinforce each other through funding withdrawals and forced asset sales.")
    add_p(doc, "Conventional institution-level forecasting models overlook these network feedback loops. Clearing and DebtRank models (Eisenberg & Noe, 2001; Battiston et al., 2012) trace contractual exposures clearly, yet they lack learned temporal forecasting and closed-loop policy optimisation. Econometric connectedness measures (Billio et al., 2012; Adrian & Brunnermeier, 2016) capture statistical co-movement rather than contractual causal obligations. Modern graph neural networks (GNNs) (Zandi et al., 2025; Franch et al., 2024) improve relational forecasting, but they rarely enforce explicit regulatory rules or evaluate constrained interventions.")
    add_p(doc, "Interpretable, constraint-aware financial intelligence addresses these gaps for several stakeholders. Central banks and banking regulators require transparent early-warning alerts linked to macroprudential rules. Financial institutions need integrated credit and liquidity stress testing across evolving exposures. Improved systemic stability protects credit supply, households, and the wider real economy.")
    add_p(doc, "This study introduces and evaluates CNS-MAFSI (Causal Neuro-Symbolic Multi-Agent Financial Stability Intelligence). The paper makes five contributions: (1) a dynamic directed knowledge graph separating domain-assumed contractual links from statistical correlations; (2) eight Basel III-aligned rules embedded into training penalties and explainable audit reports; (3) five autonomous agents coordinated through an auditable synchronous message bus; (4) a multi-task temporal GNN (CNS-TGNN) benchmarked against seven established models using scenario-disjoint splits and active-only early-warning tests; and (5) constrained SLSQP/MPC evaluation across three network topologies using 20 paired random seeds. All empirical findings derive from a hybrid real-macro and synthetic-network simulation; the framework has not yet been validated on confidential operational banking systems.")

    # Section 2
    doc.add_heading("2. Critical Literature Review", level=1)
    add_p(doc, "Research on systemic financial risk spans network clearing, liquidity–solvency contagion, causal and neuro-symbolic reasoning, temporal graph learning, and agent-based policy simulation.")
    doc.add_heading("2.1. Financial Contagion and Network Clearing", level=2)
    add_p(doc, "Eisenberg and Noe (2001) model interbank default clearing through a fixed-point payment vector. Their framework guarantees unique clearing prices under mild assumptions, yet it remains static and omits liquidity runs. Gai and Kapadia (2010) identify a robust-yet-fragile regime in which higher connectivity dampens small shocks but amplifies extreme ones. Acemoglu et al. (2015) formalize how network density shapes resilience thresholds. Battiston et al. (2012) introduce DebtRank to measure recursive pre-default distress across counterparties. Cifuentes et al. (2005) couple solvency losses with endogenous fire-sale pricing, and Glasserman and Young (2016) synthesize analytical contagion bounds. Recent studies extend fire-sale mitigation under partial information (Pang & Veraart, 2023) and examine how Basel III liquidity regulation affects bank lending and fire-sale risk (Roberts et al., 2023).")
    doc.add_heading("2.2. Econometric Connectedness and Systemic Risk Measurement", level=2)
    add_p(doc, "Empirical risk measures infer systemic exposure from market data. Billio et al. (2012) use Granger-causality networks to track connectedness across banks, insurers, and hedge funds. Adrian and Brunnermeier (2016) introduce CoVaR to quantify tail spillover using quantile regression. Acharya et al. (2017) define Systemic Expected Shortfall by combining marginal expected shortfall with leverage. These methods require no confidential bilateral data, but they measure statistical association rather than contractual causal exposure.")
    doc.add_heading("2.3. Causal Discovery, Neuro-Symbolic AI, and Temporal GNNs", level=2)
    add_p(doc, "Causal discovery methods seek directional dependencies from nonstationary time series (Sadeghi et al., 2025). In financial networks, domain-assumed contractual links must remain distinct from empirically identified causal effects. Neuro-symbolic architectures integrate neural representation learning with explicit logical constraints. Logic Tensor Networks (Badreddine et al., 2022) and third-wave neuro-symbolic AI (Garcez & Lamb, 2023) encode soft rules into gradient-based optimisation. On relational forecasting, GNN surveys document attention and message-passing advances (Wu et al., 2021). Recent financial applications deploy dynamic multilayer attention GNNs for loan default prediction (Zandi et al., 2025) and temporal networks for contagion analysis (Franch et al., 2024). However, these predictive models do not integrate symbolic regulatory constraints or closed-loop policy optimisation.")
    doc.add_heading("2.4. Agent-Based Simulation and Macroprudential Policy", level=2)
    add_p(doc, "Bookstaber et al. (2018) demonstrate that agent-based simulations capture nonlinear funding runs and heterogeneous institutional responses. Empirical studies evaluate macroprudential tools (Cerutti et al., 2017) and central-bank corporate bond purchases (Galema & Lugo, 2021). Table 1 summarizes how prior peer-reviewed studies relate to CNS-MAFSI.")

    add_tbl(doc, "Table 1. Comparative literature matrix relating verified peer-reviewed journal studies to CNS-MAFSI.",
            ["Study", "Objective", "Methodology", "Network / Data", "Limitation vs. CNS-MAFSI"],
            [
                ["Eisenberg & Noe (2001)", "Interbank clearing", "Fixed-point vector", "Static liabilities", "No macro shocks, fire sales, or MPC"],
                ["Cifuentes et al. (2005)", "Liquidity–solvency", "Clearing + fire sales", "Stylized banks", "No learned forecast or agents"],
                ["Gai & Kapadia (2010)", "Connectivity fragility", "Analytical percolation", "Random directed", "Static; no forecast or control"],
                ["Battiston et al. (2012)", "Recursive distress", "DebtRank centrality", "Fed / simulated", "No symbolic loss or MPC"],
                ["Billio et al. (2012)", "Sector connectedness", "Granger causality", "Public equity", "Statistical association only"],
                ["Acemoglu et al. (2015)", "Stability thresholds", "Equilibrium clearing", "Stylized networks", "Theoretical; no ML forecast"],
                ["Adrian & Brunnermeier (2016)", "Tail spillover risk", "Quantile regression", "Market equity", "Association, not bilateral exposure"],
                ["Glasserman & Young (2016)", "Contagion bounds", "Network analytics", "Interbank bounds", "Analytical bounds, no policy loop"],
                ["Acharya et al. (2017)", "Expected shortfall", "MES + leverage", "US financials", "Static ranking, no cascade control"],
                ["Cerutti et al. (2017)", "Macroprudential tools", "Cross-country panel", "Int'l banking", "Aggregate; no node-level cascades"],
                ["Bookstaber et al. (2018)", "Vulnerability ABM", "Agent-based sim.", "Multi-layer", "No differentiable GNN forecaster"],
                ["Galema & Lugo (2021)", "Central bank policy", "Bond purchases", "Eurozone data", "Single tool, no multi-agent loop"],
                ["Wu et al. (2021)", "GNN survey", "Taxonomy", "Multi-domain", "General survey; no systemic MPC"],
                ["Badreddine et al. (2022)", "Logical reasoning", "Logic Tensor Nets", "AI benchmarks", "Not adapted to Basel III risk"],
                ["Garcez & Lamb (2023)", "Neuro-symbolic AI", "Hybrid logic + DL", "Survey", "No financial contagion engine"],
                ["Pang & Veraart (2023)", "Fire-sale risk", "Partial-info model", "Interbank", "No learned temporal forecaster"],
                ["Roberts et al. (2023)", "Liquidity regulation", "Empirical lending", "US banks", "Empirical effect; no multi-agent MPC"],
                ["Zandi et al. (2025)", "Default prediction", "Multilayer GAT", "Credit networks", "Predictive only; no policy MPC"],
                ["Franch et al. (2024)", "Temporal contagion", "Dynamic networks", "Interbank", "No symbolic rules or control"],
                ["Sadeghi et al. (2025)", "Causal discovery", "Nonstationary TS", "Time series", "General discovery; no clearing"],
                ["CNS-MAFSI (Ours)", "Forecast & control", "KG+Rules+Agents+TGNN+MPC", "FRED + 172.8k sim.", "Synthetic exposures; assumed edges"],
            ], font_pt=7.8)

    # Section 3
    doc.add_heading("3. Research Gap, Questions, and Hypotheses", level=1)
    add_p(doc, "Three gaps remain unresolved across the literature reviewed in Section 2. First, most forecasting models do not separate contractual exposure pathways from statistical correlation links. Second, temporal GNNs rarely integrate explicit Basel III constraints with auditable rule-breach attribution. Third, constrained policy optimisation is seldom evaluated across heterogeneous network topologies under identical paired shock realizations.")
    add_p(doc, "Does temporal graph message passing (CNS-TGNN) outperform tabular and sequence baselines on system-wide instability forecasting versus single-institution default onset?", bold_prefix="RQ1: ")
    add_p(doc, "Do explicit neuro-symbolic constraints and causal edge separation measurably reduce simulated crisis losses and default rates?", bold_prefix="RQ2: ")
    add_p(doc, "How does per-channel inter-agent communication affect policy performance when exogenous liquidity-run physics are held constant?", bold_prefix="RQ3: ")
    add_p(doc, "How robustly does constrained SLSQP/MPC perform relative to static rules, centrality heuristics, and contextual RL across core–periphery, Erdős–Rényi, and scale-free topologies?", bold_prefix="RQ4: ")
    add_p(doc, "Four testable hypotheses correspond to these questions: (H1) CNS-TGNN achieves lower Brier score than LSTM and higher system-wide instability R² than non-graph baselines. (H2) Removing symbolic rules or causal contractual edges increases cumulative crisis losses. (H3) Blocking vulnerability alerts to the policy agent degrades stability under fixed liquidity-run shocks. (H4) Adaptive MPC lowers intervention expenditure across topologies while exhibiting topology-dependent default risk.")

    # Section 4
    doc.add_heading("4. Problem Formulation", level=1)
    add_p(doc, "We model a financial system over discrete monthly steps t ∈ {0, ..., T−1} as a directed weighted graph:")
    add_eq(doc, "G_t = (V, E_t, W_t)", "1")
    add_p(doc, "where V = {1, ..., N} (N = 60) represents institutions across eight entity types. The edge set partitions strictly into E_t = E_t^causal ∪ E_t^corr. Edges in E_t^causal encode domain-assumed contractual pathways: interbank lending, credit exposure, funding dependency, asset ownership, and liquidity dependency. Edges in E_t^corr encode statistical correlations: market correlation and common-asset exposure. Entry W_{ij,t} ≥ 0 specifies institution i's exposure to counterparty j.")
    add_p(doc, "Each institution i maintains balance-sheet state s_{i,t} = (A_{i,t}, RWA_{i,t}, K_{i,t}, S_{i,t}, H_{i,t}), denoting total assets, risk-weighted assets, Tier-1 equity, short-term runnable liabilities, and liquid assets. Macroeconomic stress enters via m_t = (π_t, r_t, u_t, g_t, VIX_t, OAS_t)^T.")

    doc.add_heading("4.1. Contagion and Liquidity–Solvency Feedback", level=2)
    add_p(doc, "Using effective exposure matrix W^eff = W^causal + 0.15 W^corr, iterative propagation across rounds k = 1, ..., K_max (K_max = 8) computes direct losses, second-order DebtRank distress losses, and fire-sale mark-to-market losses:")
    add_eq(doc, "L_{i,t}^dir = ξ_{i,t} + (1 − R) ∑_{j ∈ D_t} W_{ij,t}^eff", "2")
    add_eq(doc, "L_{i,t}^ind = ∑_{k=1}^{K_max} [η / (1 + 0.1k)] ∑_{j=1}^N W_{ij,t}^eff Δh_{j,t}^{(k−1)}", "3")
    add_eq(doc, "L_{i,t}^fs = ∑_{k=1}^{K_max} Δp_t^{(k)} A_{i,t} (0.20 + 0.45 c̃_{i,t})", "4")
    add_p(doc, "Here, ξ_{i,t} ≥ 0 is the exogenous macro-idiosyncratic shock, R = 0.40 is recovery rate, η = 0.35 is indirect transmission coefficient, Δh_{j,t}^{(k)} is incremental relative distress, c̃_{i,t} is normalized common-asset exposure, and Δp_t = 1 − exp(−8φ Q_t^sale / ∑_j A_{j,t}) with φ = 0.06. Total institutional loss equals L_{i,t}^tot = L_{i,t}^dir + L_{i,t}^ind + L_{i,t}^fs. Direct losses reflect unpaid defaulted notional only, while indirect losses transmit pre-default distress; contractual losses are not double-counted.")

    doc.add_heading("4.2. Systemic Instability Index and Formal Properties", level=2)
    add_p(doc, "System-wide financial instability aggregates mean institutional vulnerability v̄_t, mean liquidity stress l̄_t, aggregate equity depletion, and default fraction d_t:")
    add_eq(doc, "SI_t = clip(0.35 v̄_t + 0.30 l̄_t + 0.20 (∑_i L_{i,t}^tot / ∑_i K_{i,t}) + 0.45 d_t, 0, 1)", "5")
    add_p(doc, "If ξ_{i,t} ≥ 0, W_{ij,t}^eff ≥ 0, R ∈ [0,1], η ≥ 0, φ ≥ 0, and Q_t^sale ≥ 0, then all propagated loss components are non-negative (L_{i,t}^tot ≥ 0). Proof: every summand in Equations (2)–(4) is a product of non-negative terms.", bold_prefix="Proposition 1 (Non-Negativity of Propagated Losses). ")
    add_p(doc, "SI_t ∈ [0, 1] holds unconditionally, and SI_t strictly increases in v̄_t, l̄_t, d_t, and the aggregate equity loss ratio on the unsaturated interior (0, 1). Proof: follows directly from clipping and strictly positive linear weights.", bold_prefix="Proposition 2 (Boundedness and Monotonicity of SI_t). ")
    add_p(doc, "If B_max ≥ 0 and upper bounds are non-negative, the feasible control polytope F_t is non-empty, compact, and convex. Proof: the zero vector lies in F_t, and linear box/budget inequalities define a closed convex polytope.", bold_prefix="Proposition 3 (Feasibility of Constrained MPC). ")

    # Section 5
    doc.add_heading("5. Proposed CNS-MAFSI Framework", level=1)
    add_p(doc, "Figure 1 illustrates the three-layer closed-loop CNS-MAFSI architecture coupling five computational modules.")
    add_fig(doc, "fig01_architecture.png", "Figure 1. Overall CNS-MAFSI architecture integrating real FRED macro inputs, a calibrated synthetic financial network, Modules A–E, and closed-loop state feedback.", width_cm=15.5)

    doc.add_heading("5.1. Module A: Causal Financial Knowledge Graph", level=2)
    add_p(doc, "Module A constructs G_t using NetworkX across N = 60 synthetic institutions: 18 commercial banks, 10 investment institutions, 8 insurers, 1 central bank, 4 financial markets, 10 corporate borrowers, 3 sovereign entities, and 6 liquidity providers. Bilateral edges follow a heavy-tailed core–periphery Pareto structure with 787 base directed edges: 558 contractual (causal_structural) and 229 statistical (statistical_correlation). Figure 2 displays the 180 highest-weight directed edges in concentric core–mid–periphery rings.")
    add_fig(doc, "fig02_dependency_graph.png", "Figure 2. Concentric core–mid–periphery causal financial dependency graph displaying the 180 highest-weight directed edges. Solid navy edges represent domain-assumed contractual links (558 total); dashed slate edges denote statistical correlations (229 total).", width_cm=13.5)

    doc.add_heading("5.2. Module B: Neuro-Symbolic Reasoning Engine", level=2)
    add_p(doc, "Module B encodes eight explicit stability rules (Table 2). Rules R1–R4 correspond to official Basel III minimum standards issued by the Basel Committee on Banking Supervision (BCBS, primary regulatory document distinct from peer-reviewed journal references; see also Roberts et al., 2023; Cerutti et al., 2017). Rules R5–R8 represent internal structural and heuristic thresholds.")
    add_tbl(doc, "Table 2. Formal specification of the eight symbolic financial stability rules in Module B.",
            ["Rule", "Source Basis", "Metric", "Threshold", "Violation Interpretation"],
            [
                ["R1 Capital Adequacy", "Basel III (Official)", "CET1 / RWA", "<4.5% (<7.0% warn)", "Insolvency or buffer intrusion"],
                ["R2 Liquidity Coverage", "Basel III (Official)", "HQLA / ST Liab.", "<100% (<110% warn)", "30-day liquidity shortfall"],
                ["R3 Leverage Ratio", "Basel III (Official)", "Equity / Assets", "<3.0%", "Excessive leverage"],
                ["R4 Large Exposure", "Basel III (Official)", "Max W_ij / Equity", ">25%", "Counterparty concentration"],
                ["R5 Default Prop.", "Internal Structural", "L^tot / K", "≥1.0", "Capital exhaustion trigger"],
                ["R6 Liquidity Shortage", "Internal Heuristic", "Funding gap ratio", ">5%", "Acute unfunded run pressure"],
                ["R7 Market Stress", "Internal Heuristic", "Volatility z-score", ">2.0", "Elevated/crisis vol. regime"],
                ["R8 Concentration HHI", "Internal Heuristic", "HHI of W_i", ">0.25", "Concentrated portfolio"],
            ], font_pt=8.5)
    add_eq(doc, "L = L_task + λ L_sym,   L_sym = L_breach + 0.5 L_align + L_consist + L_nonneg", "6")
    add_p(doc, "with λ = 0.15 (Badreddine et al., 2022; Garcez & Lamb, 2023). At inference, Module B emits structured JSON breach reports attributing each vulnerability flag to specific violated thresholds (Figure 3).")
    add_fig(doc, "fig03_neuro_symbolic_workflow.png", "Figure 3. Neuro-symbolic reasoning workflow uniting GAT+GRU latent embeddings with explicit Basel III and structural rules (R1–R8).", width_cm=15.0)

    doc.add_heading("5.3. Module C: Five-Agent Financial Intelligence System", level=2)
    add_p(doc, "Five autonomous agents communicate exclusively through typed JSON envelopes over a synchronous MessageBus (Figure 4): Agent 1 (Macro-Financial Shock), Agent 2 (Institutional Vulnerability), Agent 3 (Contagion Propagation), Agent 4 (Market and Liquidity), and Agent 5 (Adaptive Policy). Across dataset generation, the bus logs 25,920 audited messages (nine messages per scenario-step).")
    add_fig(doc, "fig04_multi_agent_comm.png", "Figure 4. Structured five-agent communication protocol routed through the synchronous MessageBus spine with typed message tags.", width_cm=15.0)

    doc.add_heading("5.4. Module D: CNS-TGNN and Module E: Adaptive MPC", level=2)
    add_p(doc, "CNS-TGNN projects node features x_{i,t} ∈ R^37 to H = 64 dimensions, applies two residual 4-head Graph Attention layers (Wu et al., 2021; Zandi et al., 2025) weighted by W_t^eff, and feeds embeddings through a GRU temporal encoder. Five simultaneous prediction heads output next-step default logit, systemic vulnerability, contagion loss ratio, liquidity stress, and mean-pooled system-wide instability.")
    add_p(doc, "Module E complements central-bank liquidity intervention mechanisms (Galema & Lugo, 2021) by solving receding-horizon constrained optimisation over the top-K = 12 highest-priority active institutions using SLSQP:")
    add_eq(doc, "min J = α L_systemic + β L_contagion + γ C_intervention + δ L_liquidity   s.t. (u^K, u^H) ∈ F_t", "7")
    add_p(doc, "with (α, β, γ, δ) = (1.0, 1.5, 0.35, 0.80), budget cap B_max = 0.08 ∑_i A_{i,t}, per-institution caps u_{i,t}^K ≤ 0.06 A_{i,t} and u_{i,t}^H ≤ 0.15 S_{i,t}, and stopping tolerance 10⁻⁵ (maximum 60 iterations).")

    # Section 6
    doc.add_heading("6. Dataset and Simulation Environment", level=1)
    add_p(doc, "Public macroeconomic inputs come from seven FRED (St. Louis Fed) CSV series spanning 2000–2025: CPIAUCSL (312 rows, 311 valid), FEDFUNDS (312 valid), UNRATE (312 rows, 311 valid), GDPC1 (104 quarterly rows, linearly interpolated to monthly), VIXCLS (6,783 rows, 6,567 valid daily), TB3MS (312 valid), and BAMLH0A0HYM2 (535 rows, 529 valid daily starting 2023-12-26). Merging yields exactly 299 complete monthly US macroeconomic observations (2001-01-31 to 2025-12-31). Notably, 276 of 299 months (92.3%) of hy_spread are constant backfilled values because the free FRED endpoint exposes only a trailing two-year window. Sensitivity to this column is explicitly tested in Section 10.")
    add_p(doc, "Calibrated against these macro series and Basel III balance-sheet ratios, the synthetic network simulates 60 entities (is_synthetic=True) over 48 monthly steps across 60 independent scenarios spanning seven stress regimes. This yields exactly 60 × 48 × 60 = 172,800 institution-time observations with zero missing values. Splits are strictly scenario-disjoint and regime-stratified: Train contains 32 scenarios (92,160 rows), Validation contains 14 scenarios (40,320 rows), and Test contains 14 scenarios (40,320 rows). Feature scalers fit strictly on Train, and decision thresholds select strictly on Validation.")

    # Section 7
    doc.add_heading("7. Experimental Design and Baselines", level=1)
    add_p(doc, "All experiments run on CPU (Apple Silicon, 8 cores, 16 GB RAM, Python 3.14.7, PyTorch 2.14.0, PyTorch Geometric 2.8.0, XGBoost 3.4.1, LightGBM 4.7.0, OMP_NUM_THREADS=1). Eight predictive benchmark models share identical 37 non-leaking features, excluding all current-step default and loss outcome variables: Logistic Regression, Random Forest (Breiman, 2001), XGBoost, LightGBM, LSTM (Hochreiter & Schmidhuber, 1997), StaticGAT GNN, GraphSAGE TGNN, and CNS-TGNN.")
    add_p(doc, "Policy experiments compare five strategies under paired random seeds: no intervention (none), static Basel-threshold bailouts (static_rule), centrality-weighted allocation (heuristic_cent), contextual policy-gradient RL (rl_policy), and constrained SLSQP/MPC (adaptive_mpc). Initial comparisons use 10 independent seeds; expanded communication ablations and cross-topology robustness tests use 20 paired independent seeds.")

    # Section 8
    doc.add_heading("8. Results and Comparative Analysis", level=1)
    doc.add_heading("8.1. Full-Panel Predictive Benchmark (RQ1)", level=2)
    add_p(doc, "Table 3 and Figure 5 compare all eight models on held-out test scenarios (14 scenarios, 40,320 institution-time rows). CNS-TGNN achieves the highest system-wide instability R² (0.9965), outperforming StaticGAT (0.9961), GraphSAGE (0.9954), LightGBM (0.9897), XGBoost (0.9895), Random Forest (0.9866), LSTM (0.9642), and Logistic Regression (0.9369). Conversely, gradient-boosted trees achieve slightly higher single-institution default F1 (XGBoost 0.9938) and vulnerability R² (LightGBM 0.9918) with lower training time.")
    add_tbl(doc, "Table 3. Full-panel predictive benchmark across 14 held-out test scenarios (40,320 institution-time rows).",
            ["Model", "Acc.", "F1", "ROC-AUC", "PR-AUC", "Brier", "ECE", "Vuln. R²", "Sys. R²", "Train (s)", "Infer (ms)"],
            [
                ["Logistic Reg.", "0.9926", "0.9920", "0.9996", "0.9994", "0.0063", "0.0054", "0.9826", "0.9369", "0.10", "0.05"],
                ["Random Forest", "0.9921", "0.9915", "0.9997", "0.9995", "0.0062", "0.0084", "0.9902", "0.9866", "2.38", "2.56"],
                ["XGBoost", "0.9943", "0.9938", "0.9998", "0.9997", "0.0044", "0.0012", "0.9917", "0.9895", "1.37", "4.14"],
                ["LightGBM", "0.9941", "0.9937", "0.9998", "0.9997", "0.0044", "0.0021", "0.9918", "0.9897", "1.16", "4.41"],
                ["LSTM", "0.9904", "0.9896", "0.9994", "0.9990", "0.0086", "0.0060", "0.9765", "0.9642", "6.43", "5.41"],
                ["StaticGAT GNN", "0.9925", "0.9919", "0.9997", "0.9995", "0.0057", "0.0037", "0.9725", "0.9961", "30.67", "22.08"],
                ["GraphSAGE TGNN", "0.9926", "0.9920", "0.9997", "0.9995", "0.0058", "0.0032", "0.9754", "0.9954", "19.17", "10.75"],
                ["CNS-TGNN", "0.9924", "0.9918", "0.9997", "0.9995", "0.0059", "0.0034", "0.9764", "0.9965", "43.34", "24.29"],
            ], font_pt=7.6)
    add_fig(doc, "fig07_benchmark_comparison.png", "Figure 5. Benchmark comparison separating institution-level metrics (Panel A) and system-wide instability R² (Panel B, highlighting CNS-TGNN ranked #1 at 0.9965).", width_cm=15.0)

    doc.add_heading("8.2. Active-Only Pre-Default Early-Warning Evaluation", level=2)
    add_p(doc, "Because insolvency (K_{i,t} = 0) is near-absorbing, full-panel AUCs exceed 0.999 across all model families. Table 4, Figure 6, and Figure 7 isolate strictly active (non-defaulted) institutions predicting new default onset at t+1 (26,155 test rows, 1.854% onset rate). CNS-TGNN achieves PR-AUC 0.7592, Macro F1 0.8550, and Brier 0.0084, outperforming LSTM (0.6549), Random Forest (0.7378), and Logistic Regression (0.7450). LightGBM leads single-node onset prediction (PR-AUC 0.8656, F1 0.8860). Lead-time diagnostics show that CNS-TGNN detects 77.0% (372/483) of first-time defaults at t−1, 26.4% (127/482) at t−2, 5.9% (28/478) at t−3, and 0.9% (4/465) at t−6.")
    add_tbl(doc, "Table 4. Active-only early-warning default onset (26,155 held-out test rows, 1.854% onset rate).",
            ["Model", "ROC-AUC", "PR-AUC", "Macro F1", "Recall", "Brier"],
            [
                ["Logistic Reg.", "0.9914", "0.7450", "0.7864", "0.9134", "0.0408"],
                ["Random Forest", "0.9907", "0.7378", "0.8404", "0.7361", "0.0180"],
                ["XGBoost", "0.9946", "0.8505", "0.8829", "0.7670", "0.0094"],
                ["LightGBM", "0.9943", "0.8656", "0.8860", "0.7979", "0.0080"],
                ["LSTM", "0.9840", "0.6549", "0.8142", "0.7588", "0.0122"],
                ["StaticGAT GNN", "0.9931", "0.7925", "0.8567", "0.7464", "0.0081"],
                ["GraphSAGE TGNN", "0.9930", "0.8002", "0.8566", "0.7588", "0.0082"],
                ["CNS-MAFSI TGNN", "0.9931", "0.7592", "0.8550", "0.7711", "0.0084"],
            ], font_pt=8.5)
    add_fig(doc, "fig08_roc_curves.png", "Figure 6. Active-only early-warning ROC curves for next-step default onset (26,155 active test rows) with a zoomed low-FPR inset.", width_cm=12.5)
    add_fig(doc, "fig09_pr_curves.png", "Figure 7. Active-only early-warning Precision–Recall curves across all eight models benchmarked against the 0.019 no-skill baseline.", width_cm=12.5)

    # Section 9
    doc.add_heading("9. Statistical Validation", level=1)
    add_p(doc, "Correlated institution-time rows cannot serve as independent replicates. Statistical inference therefore treats the 14 held-out test scenarios as the independent statistical unit. The non-parametric Friedman test strongly rejects equal scenario-level Brier scores across the eight models (χ² = 40.48, p = 1.02 × 10⁻⁶).")
    add_p(doc, "Paired Wilcoxon signed-rank tests with Holm–Bonferroni multiplicity correction (Holm, 1979) confirm CNS-TGNN significantly outperforms LSTM (ΔBrier = −0.00276, 400-resample paired bootstrap 95% CI [−0.00323, −0.00235], Holm-adjusted p = 0.0367). Differences versus XGBoost (raw p = 0.0203, Holm p = 0.1013) and LightGBM (raw p = 0.0166, Holm p = 0.0996) are not statistically significant after correction. These tests partially confirm H1.")

    # Section 10
    doc.add_heading("10. Contagion Simulation, Ablation, and Robustness Analysis", level=1)
    doc.add_heading("10.1. Contagion Trajectories and Systemic Ablation (RQ2)", level=2)
    add_p(doc, "Figures 8 and 9 show aggregate loss propagation and systemic risk evolution across stress experiments (10 seeds). Figure 10 plots institutional vulnerability against Basel III CET1 and LCR thresholds across all 172,800 observations. Figure 11 reports systemic ablations: removing symbolic reasoning raises cumulative loss by +25.3% (3,280.1 to 4,108.9); removing causal edges (correlation only) raises loss by +54.9% and multiplies defaults by 6.4× (2.3% to 14.7%); removing adaptive optimisation causes collapse (100.0% defaults, +483.6% loss); and disabling liquidity feedback lowers loss to 1,438.9, confirming +128% endogenous fire-sale/withdrawal amplification. These results support H2.")
    add_fig(doc, "fig05_contagion_propagation.png", "Figure 8. Aggregate contagion loss propagation across stress experiments with zoomed inset for contained trajectories (10-seed mean ± 0.5σ).", width_cm=14.5)
    add_fig(doc, "fig06_systemic_risk_evolution.png", "Figure 9. Dynamic systemic risk index (Panel A) and cumulative default rate (Panel B) comparing crisis regimes against CNS-MAFSI adaptive control.", width_cm=15.0)
    add_fig(doc, "fig11_liquidity_capital_stress.png", "Figure 10. Systemic vulnerability versus Basel III CET1 and LCR thresholds (Panel A) and mean liquidity stress by regime (Panel B) across 172,800 rows.", width_cm=15.2)
    add_fig(doc, "fig10_ablation_study.png", "Figure 11. Systemic ablation study (10-seed mean ± 0.5σ) showing cumulative loss deltas (Panel A) and final default rates (Panel B).", width_cm=15.0)

    doc.add_heading("10.2. Controlled Multi-Agent Communication Ablation (RQ3)", level=2)
    add_p(doc, "Naive disabling of the MessageBus previously lowered loss (1,612.3 versus 3,280.1) because severing Macro → Liquidity silenced crisis-regime funding runs inside the simulator. Table 5 resolves this confound using 20 paired seeds while holding liquidity-run physics constant across all policy-channel ablations. Budget constraint violations equal zero in every run. Removing vulnerability alerts to Agent 5 raises loss by +109.7% (6,262.3 to 13,130.4), triples defaults (21.5% to 67.8%), and raises expenditure by +61.5%. Blocking all policy alerts increases loss by +134.0% (74.4% defaults). These outcomes strongly support H3.")
    add_tbl(doc, "Table 5. Controlled per-channel communication ablation (20 paired seeds, fixed crisis physics).",
            ["Communication Condition", "Total Loss (Mean ± SD)", "Default Rate", "Int. Cost", "Budget Viol."],
            [
                ["Full CNS-MAFSI", "6,262.3 ± 6,437.7", "0.215", "1,804.5", "0.0"],
                ["No Vuln → Policy", "13,130.4 ± 7,638.4", "0.678", "2,914.0", "0.0"],
                ["No Contagion → Policy", "6,556.6 ± 6,701.4", "0.227", "1,706.9", "0.0"],
                ["No Macro → Policy", "6,262.3 ± 6,437.7", "0.215", "1,804.5", "0.0"],
                ["No Policy Alerts (All Off)", "14,652.5 ± 7,518.2", "0.744", "2,367.2", "0.0"],
                ["Broken Macro → Liq. (Confound)", "1,680.0 ± 818.8", "0.027", "1,099.7", "0.0"],
            ], font_pt=8.4)

    doc.add_heading("10.3. Cross-Topology Robustness, Sensitivity, and Diagnostics (RQ4)", level=2)
    add_p(doc, "Figures 12 and 13 visualize the 10-seed Pareto frontier and recovery trajectories under combined crisis. Table 6 extends evaluation to 20 paired seeds across three distinct topologies: core–periphery, Erdős–Rényi, and Barabási–Albert scale-free networks. Adaptive MPC achieves the lowest fiscal expenditure on every topology while maintaining zero budget violations, but exhibits under-intervention variance on scale-free hub networks (51.9% default rate versus 2.3% under centrality-weighted bailouts). Figures 14 and 15 summarize six-parameter sensitivity and CPU runtime cost.")
    add_fig(doc, "fig12_adaptive_intervention.png", "Figure 12. Policy intervention comparison (Panel A) and cost–loss Pareto frontier (Panel B) under the 10-seed combined crisis benchmark.", width_cm=15.0)
    add_fig(doc, "fig15_recovery_dynamics.png", "Figure 13. Liquidity stress recovery trajectories (Panel A) and post-peak recovery times (Panel B) under combined crisis.", width_cm=14.8)
    add_tbl(doc, "Table 6. Cross-topology policy robustness (20 paired seeds per topology).",
            ["Topology", "Policy", "Loss (Mean ± SD)", "Default Rate", "Int. Cost"],
            [
                ["Core–Periphery", "None", "19,580.6 ± 2,687.3", "1.000", "0.0"],
                ["Core–Periphery", "Static Rule", "6,132.8 ± 5,566.7", "0.242", "2,784.9"],
                ["Core–Periphery", "Centrality Heuristic", "2,690.7 ± 1,372.3", "0.023", "6,064.4"],
                ["Core–Periphery", "RL Policy", "2,968.0 ± 1,825.7", "0.028", "7,267.7"],
                ["Core–Periphery", "Adaptive MPC", "6,262.3 ± 6,437.7", "0.215", "1,804.5"],
                ["Erdős–Rényi", "None", "16,792.9 ± 1,787.1", "1.000", "0.0"],
                ["Erdős–Rényi", "Static Rule", "4,240.1 ± 4,069.7", "0.155", "2,441.5"],
                ["Erdős–Rényi", "Centrality Heuristic", "2,118.7 ± 695.2", "0.019", "6,105.2"],
                ["Erdős–Rényi", "RL Policy", "2,382.3 ± 952.9", "0.023", "6,929.1"],
                ["Erdős–Rényi", "Adaptive MPC", "4,285.8 ± 4,307.4", "0.115", "1,364.6"],
                ["Scale-Free", "None", "18,633.6 ± 1,397.7", "1.000", "0.0"],
                ["Scale-Free", "Static Rule", "12,594.8 ± 5,165.0", "0.755", "3,125.5"],
                ["Scale-Free", "Centrality Heuristic", "2,573.5 ± 858.0", "0.023", "6,194.7"],
                ["Scale-Free", "RL Policy", "3,966.4 ± 2,088.2", "0.057", "7,201.2"],
                ["Scale-Free", "Adaptive MPC", "10,873.7 ± 6,620.9", "0.519", "2,329.0"],
            ], font_pt=8.2)
    add_p(doc, "Additional diagnostics: hy_spread backfill sensitivity (LightGBM PR-AUC) is 0.8683 with versus 0.8621 without the backfilled column. SI_t weight sensitivity yields Spearman ρ = 0.9956 (equal weights) and ρ = 0.9958 (solvency-heavy weights), with crisis saturation at 1.0 of 32.9% (original), 30.5% (equal), and 32.2% (solvency-heavy). Budget violations across all 20-seed MPC runs equal 0.0.")
    add_fig(doc, "fig13_sensitivity_analysis.png", "Figure 14. Multi-parameter sensitivity analysis across network density, rate shock, capital buffer, withdrawal intensity, shock severity, and Pareto concentration tail α.", width_cm=15.4)
    add_fig(doc, "fig14_computational_performance.png", "Figure 15. Wall-clock training time (Panel A) and per-scenario inference latency (Panel B) measured on CPU (16 GB RAM).", width_cm=14.8)

    # Section 11
    doc.add_heading("11. Economic Implications, Limitations, and Threats to Validity", level=1)
    add_p(doc, "These findings carry three forecasting and risk-management implications. First, combining temporal graph networks with Basel III rules yields accurate system-wide instability forecasts (R² = 0.9965) accompanied by auditable breach explanations. Second, vulnerability alerts from risk-assessment agents to policy controllers substantially reduce both systemic losses and intervention expenditure under constrained budgets. Third, macroprudential authorities must account for network topology: frugal MPC preserves public budgets in balanced structures, whereas hub-dominated networks require stronger centrality-aware backstops.")
    add_p(doc, "Several limitations restrict external validity. All 60 institutions and bilateral exposures are synthetic; results validate mechanisms under stated assumptions rather than real-world banking outcomes. Contractual edge directions represent domain assumptions, not empirically discovered causal links from confidential credit registries. In the public FRED panel, 92.3% of monthly hy_spread values are backfilled, although sensitivity testing confirms minimal predictive impact (ΔPR-AUC = 0.0062). Approximately one-third of crisis rows saturate SI_t at 1.0, and extreme tail shocks (severity 1.65, +450 bps) exhaust the 8% fiscal budget cap (100% defaults).")

    # Section 12
    doc.add_heading("12. Discussion and Conclusion", level=1)
    add_p(doc, "CNS-MAFSI demonstrates how causal graph separation, neuro-symbolic constraints, multi-agent coordination, temporal graph learning, and constrained MPC integrate into a reproducible systemic-risk laboratory. Empirical benchmarks confirm complementary strengths: CNS-TGNN leads system-wide instability forecasting (R² = 0.9965) and beats LSTM in calibration (Holm p = 0.0367), whereas LightGBM leads single-institution active-only onset prediction (PR-AUC = 0.8656). Controlled 20-seed ablations confirm the critical role of vulnerability-to-policy signaling (+109.7% loss penalty when removed), while cross-topology tests expose MPC under-intervention variance on scale-free hubs.")
    add_p(doc, "Future research should calibrate bilateral exposure graphs on anonymized central-bank credit registries, extend CNS-TGNN to multi-horizon targets (t+3, t+6) to lengthen early-warning lead times, replace fixed γ with risk-averse state-dependent cost weights, and incorporate non-saturating tail instability indicators.")

    # Declarations
    doc.add_heading("Declarations", level=1)
    add_p(doc, "Public FRED source CSVs, provenance metadata, synthetic institution and edge tables, and generation scripts are archived at https://github.com/kohlirupesh19/neuro-symbolic-financial-stability.", bold_prefix="Data Availability: ")
    add_p(doc, "Complete Python code, YAML configurations, unit tests, figure generators, and trained model checkpoint are available under the MIT License in the same repository.", bold_prefix="Code Availability: ")
    add_p(doc, "This research received no external grant funding.", bold_prefix="Funding: ")
    add_p(doc, "The author declares no competing financial or non-financial interests.", bold_prefix="Conflict of Interest: ")
    add_p(doc, "R.K. designed the study, implemented the software and simulations, executed all experiments and statistical tests, generated all figures, and wrote and revised the manuscript.", bold_prefix="Author Contributions: ")

    # References (journal-only, Crossref-verified)
    doc.add_heading("References", level=1)
    for ref in format_bib_entries(PAPER / "references.bib"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.1
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10)
        r.font.color.rgb = BLACK

    out = PAPER / "CNS_MAFSI_Revised_Manuscript.docx"
    doc.save(out)
    print(f"[OK] Saved {out} ({out.stat().st_size // 1024} KB)")


def build_audit_docx() -> None:
    doc = configure_doc()
    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pt.paragraph_format.space_after = Pt(10)
    r = pt.add_run("CNS-MAFSI Editing, Verification & Standardisation Audit Report")
    r.font.name = "Times New Roman"; r.font.size = Pt(15); r.font.bold = True; r.font.color.rgb = BLACK

    add_p(doc, "This audit records every editorial, structural, formatting, figure, table, and citation correction applied when producing the standardised single-column Word (CNS_MAFSI_Revised_Manuscript.docx) and LaTeX (CNS_MAFSI_Single_Column.tex) deliverables.")

    add_tbl(doc, "Table A1. Itemized Editing and Verification Audit Log",
            ["#", "Location", "Original Problem", "Correction Made", "Meaning Changed?", "Approval Req.?", "Status"],
            [
                ["1", "Section 8.1 (old draft)", "'Figures 6–6' duplicate figure ref due to dual label in one float", "Separated ROC and PR into distinct sequential Figures 6 and 7", "No", "No", "Verified"],
                ["2", "Section 6 (old draft)", "Incomplete / displaced phrase 'to this column in Section 10'", "Fixed exact cross-reference pointing cleanly to Section 10", "No", "No", "Verified"],
                ["3", "Tables 1–6 placement", "Floats drifted to end of PDF / after References", "Used float [H] in LaTeX and inline placement in Word right after first citation", "No", "No", "Verified"],
                ["4", "Section hierarchy", "Merged sections and inconsistent numbering", "Standardised exact 12 numbered main sections + 5.1–5.4 subsections", "No", "No", "Verified"],
                ["5", "Figure 1 (architecture)", "Arrows crossed LAYER 2/3 labels & cramped feedback loop", "Added dedicated left feedback corridor, shortened band headers, routed arrows cleanly", "No", "No", "Verified (pixel QA)"],
                ["6", "Figures 2–15", "Overlaps (fig11 colorbar, fig12 Pareto), sort-order bug in early-warning fig08/fig09", "Redesigned all 15 figures in unified Nature/IEEE palette (SVG+PDF+600 DPI PNG)", "No", "No", "Verified (pixel QA)"],
                ["7", "FRED raw data counts", "Header lines counted (313/105/6784/536 instead of 312/104/6783/535)", "Corrected exact valid row counts from raw CSV audit", "Precision fix", "No", "Verified"],
                ["8", "hy_spread backfill", "276/299 months (92.3%) constant backfilled", "Disclosed explicitly + ran backfill sensitivity (LightGBM PR-AUC 0.8683 vs 0.8621)", "No", "No", "Verified"],
                ["9", "References (.bib)", "Contained 4 conf papers, 1 workshop, 1 book, 1 BIS doc", "Removed all 7 non-journal entries; kept 24 peer-reviewed journal articles (23 Crossref DOIs)", "No", "No", "Verified (Crossref)"],
                ["10", "Scopus verification", "scopus.com/sources gated in headless environment", "Flagged honestly for manual Scopus portal check before final upload", "No", "Yes (manual)", "Flagged"],
                ["11", "Markdown artifacts", "Stray '**scale-free**' and backticks in LaTeX draft", "Replaced with proper \\textbf{} and clean academic typesetting", "No", "No", "Verified"],
                ["12", "Cross-format parity", "Conference 2-col vs journal draft drift", "Unified Word (.docx) & single-column LaTeX (.tex/.pdf) with identical content & numbers", "No", "No", "Verified"],
                ["13", "All numerical results", "Ensure zero silent edits to metrics/seeds/splits", "Preserved verbatim: 299 FRED, 172,800 rows, 32/14/14, 0.9965 R², 0.8656 PR-AUC, 20 seeds", "No", "No", "Verified"],
                ["14", "Folder cleanup", "Old drafts & logs cluttered paper/", "Removed old paper files; retained only final deliverables + figures/", "No", "No", "Verified"],
            ], font_pt=7.5)

    out = PAPER / "CNS_MAFSI_Editing_Audit.docx"
    doc.save(out)
    print(f"[OK] Saved {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    build_manuscript_docx()
    build_audit_docx()
