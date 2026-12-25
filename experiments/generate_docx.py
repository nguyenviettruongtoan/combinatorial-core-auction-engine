from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
OUT_DIR = Path(r"C:\DS\HK8\RepoGithub\combinatorial-core-auction-engine")
REPO_URL = "https://github.com/nvttlearncode/combinatorial-core-auction-engine"


def _set_cell_bg(cell, hex_color: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Segoe UI"
    run.font.size = Pt(13.5 if level == 1 else 11)
    run.font.color.rgb = RGBColor(15, 23, 42) if level == 1 else RGBColor(30, 64, 175)


def _add_bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2.5)
    run = p.add_run(text)
    run.font.name = "Segoe UI"
    run.font.size = Pt(10)


def _add_kv_table(doc: Document, rows: list[tuple[str, str]]) -> None:
    tbl = doc.add_table(rows=len(rows), cols=2)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (k, v) in enumerate(rows):
        c0, c1 = tbl.rows[idx].cells
        c0.width = Inches(2.2)
        c1.width = Inches(4.5)
        _set_cell_bg(c0, "F1F5F9")
        r0 = c0.paragraphs[0].add_run(k)
        r0.bold = True
        r0.font.name = "Segoe UI"
        r0.font.size = Pt(9.5)
        r1 = c1.paragraphs[0].add_run(v)
        r1.font.name = "Segoe UI"
        r1.font.size = Pt(9.5)


def _add_data_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        _set_cell_bg(cell, "0F172A")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Segoe UI"
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(255, 255, 255)
    for i, row in enumerate(rows):
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = tbl.rows[i + 1].cells[j]
            _set_cell_bg(cell, bg)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(val)
            r.font.name = "Segoe UI"
            r.font.size = Pt(8.3)


def build_docx(ci_status: str = "Cục bộ pytest 100% pass (xem mục 7 để xuất bản/CI)") -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wdp_json = json.loads((REPORTS / "wdp_benchmark.json").read_text(encoding="utf-8"))
    mech_df = pd.read_csv(REPORTS / "mechanism_comparison.csv")
    shill_df = pd.read_csv(REPORTS / "stress_shill_bidding.csv")
    ood_df = pd.read_csv(REPORTS / "stress_ood_shift.csv")
    abl_df = pd.read_csv(REPORTS / "ablation_summary.csv")

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    # Title banner
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rt = title.add_run("BÁO CÁO TÓM TẮT DỰ ÁN FLAGSHIP\ncombinatorial-core-auction-engine")
    rt.bold = True
    rt.font.name = "Segoe UI"
    rt.font.size = Pt(17)
    rt.font.color.rgb = RGBColor(15, 23, 42)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = sub.add_run(
        "C++17 Branch-and-Bound WDP · Core-Selecting Constraint Generation (Day–Cramton) · "
        "Learned Roberts AMA · Kiểm toán Hối tiếc Chiến lược"
    )
    rs.italic = True
    rs.font.name = "Segoe UI"
    rs.font.size = Pt(9.8)
    rs.font.color.rgb = RGBColor(71, 85, 105)

    _add_heading(doc, "1. Thông tin tổng quan")
    sc_rows = wdp_json["scaling"]
    max_py_sp = max(
        (r["speedup_cpp_vs_python"] for r in sc_rows if r.get("speedup_cpp_vs_python") == r.get("speedup_cpp_vs_python")),
        default=0.0,
    )
    _add_kv_table(
        doc,
        [
            ("Tác giả", "Nguyễn Viết Trường Toàn (Data Science Engineer @ HUIT)"),
            ("Tên repository", "combinatorial-core-auction-engine (Public, kebab-case)"),
            ("Link GitHub", REPO_URL),
            ("Trạng thái kiểm thử / CI", ci_status),
            ("Lõi kỹ thuật", "C++17 + pybind11 (Exact BnB WDP, Bitset Conflict Pruning, Sinha–Zoltners MCKP LP Bound), SciPy HiGHS LP/SLSQP QP, Scikit-learn Contextual ML"),
            ("Số lượng thực nghiệm", f"Kiểm chứng parity {wdp_json['parity_instances_checked']} bài toán (max gap={wdp_json['parity_max_rel_gap']:.2e}); 5 regime × 20 test auctions × 9 cơ chế; stress-test complementarity, shill-bidding & OOD shift"),
            ("Tăng tốc C++17 vs Python", f"Tối đa {max_py_sp:,.1f}× (giữ nguyên nghiệm tối ưu toàn cục 0% gap)"),
        ],
    )

    _add_heading(doc, "2. Bài toán & Ý nghĩa thực tiễn")
    p = doc.add_paragraph(
        "Trong thị trường phân bổ tài nguyên đám mây GPU đa chiều (GPU slices, HBM RAM, NVLink, CPU) và đấu giá băng tần "
        "(FCC/Ofcom), người tham gia đặt giá cho các gói tổ hợp (bundles) có tính bổ trợ mạnh (complementarity). "
        "Cơ chế chuẩn VCG tuy trung thực tuyệt đối (DSIC) và tối đa hóa phúc lợi xã hội (W*), nhưng sụp đổ doanh thu về gần 0 "
        "và rất dễ bị tấn công bằng danh tính giả (shill-bidding / false-name attacks) khi xuất hiện hiệu ứng cộng hưởng cục bộ–toàn cục "
        "(nghịch lý Ausubel–Milgrom, 2006). Dự án xây dựng một hệ thống đấu giá tổ hợp đầy đủ, giải chính xác bài toán Winner Determination "
        "Problem (NP-hard) bằng lõi C++17, tạo điểm giá ổn định lõi (Core-Selecting) bằng mặt phẳng cắt Day–Raghavan, học cơ chế "
        "Roberts Affine Maximizer (AMA) bảo toàn tính trung thực DSIC từ đặc trưng quan sát trước phiên đấu giá, và kiểm toán toàn diện "
        "cả mặt lợi lẫn mặt trái (hối tiếc chiến lược, suy giảm do đặt giá thấp hơn thực tế, và sụp đổ OOD khi cầu giảm sâu)."
    )
    p.runs[0].font.name = "Segoe UI"
    p.runs[0].font.size = Pt(10)

    _add_heading(doc, "3. Kiến trúc hệ thống & Phương pháp kỹ thuật")
    _add_bullet(doc, "Lõi C++17 + pybind11 (src/comb_auction/cpp/wdp_core.cpp): Giải WDP đa tài nguyên với ràng buộc XOR trên bitset uint64_t đa từ, sắp xếp tỷ số hiệu suất kép, chặn trên Sinha–Zoltners (1979) cho Multiple-Choice Knapsack (MCKP) LP theo cả từng tài nguyên lẫn surrogate động 1/rem_r, tích hợp trực tiếp solve_vcg, solve_ama và oracle tách liên minh find_blocking_coalition.")
    _add_bullet(doc, "Cơ chế Core-Selecting (src/comb_auction/mechanisms.py): Cài đặt Exact Minimum-Revenue Core (MRC) bằng HiGHS LP và Day–Cramton (2012) Nearest-VCG Core bằng SLSQP QP có Jacobian giải tích, lặp sinh ràng buộc cắt từ oracle C++17 tới khi không còn liên minh chặn (max violation <= 1e-6).")
    _add_bullet(doc, "Machine Learning không rò rỉ dữ liệu (src/comb_auction/learning.py): Chia tách tuyệt đối Train / Val / Held-out Test; huấn luyện Contextual Myerson Reserve (Ridge & HistGradientBoosting) và L2-regularized Roberts Affine Maximizer (AMA) dựa hoàn toàn vào đặc trưng công khai trước phiên, bảo toàn chính xác DSIC & IR.")
    _add_bullet(doc, "Kiểm toán học thuyết trò chơi (src/comb_auction/auditing.py): Kiểm chứng khả thi, IR, oracle vi phạm lõi, hối tiếc lệch chiến lược đơn phương (epsilon-IC / ex-post regret), động học cân bằng phản ứng tốt nhất (Best-Response Shading), tấn công shill-bidding 2/3 nhánh và chỉ số công bằng (Small-bidder Win Rate, Payoff Gini).")

    _add_heading(doc, "4. Kết quả thực nghiệm chính (100% số liệu chạy thật)")
    # Table A: Mean across 5 regimes
    agg = (
        mech_df.groupby("mechanism", as_index=False)
        .agg(
            wel=("welfare_pct_mean", "mean"),
            rev=("revenue_pct_mean", "mean"),
            cv=("core_viol_pct_mean", "mean"),
            reg=("total_regret_pct_mean", "mean"),
            swr=("small_win_rate_pct", "mean"),
            gini=("winner_payoff_gini", "mean"),
            ms=("solver_ms_mean", "mean"),
        )
        .sort_values("rev", ascending=False)
    )
    rows_mech = [
        [
            r["mechanism"],
            f"{r['wel']:.1f}%",
            f"{r['rev']:.1f}%",
            f"{r['cv']:.3f}%",
            f"{r['reg']:.2f}%",
            f"{r['swr']:.1f}%",
            f"{r['gini']:.3f}",
            f"{r['ms']:.2f}",
        ]
        for _, r in agg.iterrows()
    ]
    _add_data_table(
        doc,
        ["Cơ chế", "Phúc lợi W*", "Doanh thu W*", "Vi phạm lõi", "Hối tiếc IC", "Small Win%", "Gini", "Độ trễ (ms)"],
        rows_mech,
    )

    _add_heading(doc, "4.2 Kết quả Stress-Test & Phân tích cắt bỏ (Ablation)", level=2)
    ab_wdp = wdp_json["ablation"]
    _add_data_table(
        doc,
        ["Cấu hình WDP (C++17, N=9, R=4)", "Nút DFS TB", "Giảm nút vs Naive", "Thời gian (ms)", "Tăng tốc vs Naive"],
        [
            [
                r["config"],
                f"{r['cpp_nodes_mean']:,.1f}",
                f"{r['node_reduction_vs_naive']:,.1f}×",
                f"{r['cpp_ms_mean']:.3f}",
                f"{r['speedup_vs_naive']:,.1f}×",
            ]
            for r in ab_wdp
        ],
    )

    # Shill & OOD brief table
    sh_2 = shill_df[shill_df["shill_splits"] == 2]
    ood_crash = ood_df[ood_df["scenario"] == "demand_crash_0.5x"]
    p2 = doc.add_paragraph()
    p2.paragraph_format.space_before = Pt(6)
    lines = ["Tấn công Shill-bidding (2-way split, thay đổi doanh thu vs bản sạch): "]
    lines.append(", ".join([f"{r['mechanism']}: {r['revenue_delta_vs_clean_pct']:+.1f}%" for _, r in sh_2.iterrows()]) + ".")
    lines.append(" | Sốc giảm cầu OOD 0.5× (Phúc lợi / Tỷ lệ phiên trống): ")
    lines.append(", ".join([f"{r['mechanism']}: {r['welfare_pct_mean']:.1f}% ({r['zero_trade_pct']:.0f}% trống)" for _, r in ood_crash.iterrows()]) + ".")
    rr = p2.add_run("".join(lines))
    rr.font.name = "Segoe UI"
    rr.font.size = Pt(9.2)

    _add_heading(doc, "5. Phát hiện nổi bật, Giới hạn & Kết quả âm trung thực")
    _add_bullet(doc, "Parity toán học tuyệt đối & tăng tốc hệ thống: C++17 đạt max gap = 2.54e-16 so với SciPy HiGHS MILP trên 50/50 bài toán; nhanh hơn Pure-Python BnB tới 629.6× (N=12) và nhanh hơn HiGHS từ 13.8× (N=28, R=7, 111 bids) tới 639.9× (N=6). Cắt bỏ thành phần xác nhận kết hợp bitset xung đột + MCKP LP giảm 122.2× số nút DFS (tăng tốc 37.3×).")
    _add_bullet(doc, "Nghịch lý Ausubel–Milgrom & bảo toàn DSIC: Ở α=0.4 (cạnh tranh cục bộ–toàn cục), VCG sụp đổ về 30.7% W* (vi phạm lõi 33.3%) trong khi NearestVCG_Core đạt 64.0% W*. Trên 5 regime held-out, NearestVCG_Core tăng doanh thu có ý nghĩa thống kê ở cả 5/5 regime (+1.47 đến +7.55 pp, p <= 0.0026). VCG, VCG_Reserve và LearnedAMA đạt hối tiếc chiến lược = 0.000%, riêng LearnedAMA tăng doanh thu +4.40 pp (p = 0.0031) ở heavy_tail_enterprise.")
    _add_bullet(doc, "Giới hạn 1 — Core-Selecting KHÔNG trung thực: Dưới động học phản ứng tốt nhất (3 vòng Best-Response shading), NearestVCG_Core mất lợi thế; đặc biệt ở α=1.2, NearestVCG_BR_Eq tụt xuống 54.6% so với VCG trung thực 93.6%.")
    _add_bullet(doc, "Giới hạn 2 — Giá sàn học máy nhạy cảm khi cầu sụp đổ (OOD): Khi cầu giảm đột ngột 0.5× so với dữ liệu huấn luyện, phúc lợi LearnedAMA giảm xuống 84.6% và VCG_Reserve_HGB xuống 91.2% (so với 100.0% của VCG). Ngoài ra ở complementarity, LearnedAMA thấp hơn VCG (-1.03 pp, p = 0.59).")
    _add_bullet(doc, "Giới hạn 3 — Biên pha NP-hard & shill-bidding: Tốc độ vượt HiGHS giảm đơn điệu theo quy mô (136.3× → 117.2× → 94.9× → 32.3× → 13.8×), tiệm cận vùng MIP nhánh-cắt vượt BnB thuần. Thí nghiệm shill-bidding hiện mô phỏng chia nhỏ có cộng phí +8% (làm tăng cạnh tranh biểu kiến thay vì tấn công tối ưu hóa lợi nhuận kiểu Yokoo).")
    _add_bullet(doc, "Minh bạch dữ liệu: Toàn bộ thí nghiệm dùng bộ sinh CATS-inspired được đặc tả toán học đầy đủ (ground-truth giá trị riêng biết chính xác để kiểm chứng DSIC/regret), không phải nhật ký đấu giá thương mại đóng.")

    _add_heading(doc, "6. Biểu đồ kết quả thực nghiệm")
    fig_specs = [
        ("fig1_wdp_scaling_ablation.png", "Hình 1: Mở rộng quy mô giải WDP (C++17 vs Python vs HiGHS), cắt bỏ thành phần cắt tỉa và biên pha NP-hard."),
        ("fig2_revenue_welfare_frontier.png", "Hình 2: So sánh doanh thu theo 5 regime (95% CI) và biên Pareto Doanh thu – Phúc lợi."),
        ("fig3_complementarity_shill_stress.png", "Hình 3: Sụp đổ doanh thu VCG dưới hiệu ứng bổ trợ Ausubel–Milgrom, xói mòn do BR shading và tấn công Shill-bidding."),
        ("fig4_ood_shift_regret_fairness.png", "Hình 4: Độ bền OOD (sốc giảm cầu 0.5×), hối tiếc lệch chiến lược DSIC và công bằng Small vs Enterprise."),
        ("fig5_core_convergence_ama.png", "Hình 5: Cắt bỏ quy tắc chọn lõi, hội tụ tối ưu hóa AMA và ảnh hưởng điều chuẩn L2 theo kích thước mẫu."),
    ]
    for fname, cap in fig_specs:
        fpath = FIGURES / fname
        if fpath.exists():
            doc.add_picture(str(fpath), width=Inches(6.75))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp = doc.add_paragraph()
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.space_after = Pt(6)
            rc = cp.add_run(cap)
            rc.italic = True
            rc.font.name = "Segoe UI"
            rc.font.size = Pt(8.5)
            rc.font.color.rgb = RGBColor(71, 85, 105)

    _add_heading(doc, "7. Danh mục tài liệu đi kèm")
    _add_bullet(doc, "PAPER.md: Toàn văn báo cáo kỹ thuật chuẩn học thuật (công thức LaTeX, chứng minh DSIC/Core/Sinha–Zoltners, bảng kết quả 95% CI và phân tích kết quả âm).")
    _add_bullet(doc, "README.md: Hướng dẫn kiến trúc, biên dịch lõi C++17, chạy pytest, Docker và tái lập toàn bộ thực nghiệm.")
    _add_bullet(doc, "dashboard/index.html: Dashboard tương tác Plotly CDN (<300 KB) lọc động theo 5 chế độ thị trường.")
    _add_bullet(doc, "figures/: 5 biểu đồ PNG độ phân giải cao (200 DPI).")
    _add_bullet(doc, "reports/: Toàn bộ file CSV và JSON kết quả gốc (wdp_benchmark, mechanism_comparison, stress_*, ablation_summary).")

    # Also inspect AMA ablation quick summary for completeness
    _ = abl_df

    out_path = OUT_DIR / "BaoCao_TomTat_combinatorial-core-auction-engine.docx"
    doc.save(str(out_path))
    print(f"[DOCX] Saved: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    import sys
    status_arg = sys.argv[1] if len(sys.argv) > 1 else "Cục bộ pytest 100% pass"
    build_docx(ci_status=status_arg)
