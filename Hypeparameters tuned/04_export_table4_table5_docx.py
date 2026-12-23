"""
04_export_table4_table5_docx.py
===============================
Exports Table 4 - Regenerated.docx and Table 5 - Regenerated.docx from
table4_10pct_results.csv and table5_10pct_results.csv.

If your original Table 4.docx / Table 5.docx templates exist in the same folder,
their exact XML formatting is preserved; otherwise, clean A4 Times New Roman
academic Word tables matching your template layout are generated automatically.
"""

import os
import pandas as pd
import docx
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls


def replace_cell_text_preserve_format(cell, new_text: str):
    p = cell.paragraphs[0]
    if p.runs:
        p.runs[0].text = str(new_text)
        for r in p.runs[1:]:
            r.text = ""
    else:
        r = p.add_run(str(new_text))
        r.font.name = "Times New Roman"


def set_cell_shading(cell, hex_color: str):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def export_table4_docx(csv_path="table4_10pct_results.csv", template_path="Table 4.docx", out_path="Table 4 - Regenerated.docx"):
    df = pd.read_csv(csv_path)
    ov = (
        df.groupby("Algorithm")[["Test_R2", "Test_MSE", "Test_RMSE", "Test_MAE", "Test_Acc"]]
        .mean()
        .sort_values("Test_R2", ascending=False)
        .reset_index()
    )

    if os.path.exists(template_path):
        doc = docx.Document(template_path)
        tbl = doc.tables[0]
        for idx, (_, row_data) in enumerate(ov.iterrows()):
            vals = [
                row_data["Algorithm"],
                f"{row_data['Test_R2']:.4f}",
                f"{row_data['Test_MSE']:.6f}",
                f"{row_data['Test_RMSE']:.4f}",
                f"{row_data['Test_MAE']:.4f}",
                f"{row_data['Test_Acc']:.3f}%",
            ]
            for j, v in enumerate(vals):
                replace_cell_text_preserve_format(tbl.rows[idx + 1].cells[j], v)
    else:
        doc = docx.Document()
        for sec in doc.sections:
            sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
            sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1.0)
        p = doc.add_paragraph()
        r = p.add_run("Table 4: Comparison of prediction errors and accuracy for different machine learning algorithms")
        r.bold, r.font.name, r.font.size = True, "Times New Roman", Pt(10)

        headers = ["Algorithm", "R² Score", "MSE", "RMSE", "MAE", "Accuracy (%)"]
        tbl = doc.add_table(rows=1 + len(ov), cols=6)
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(headers):
            c = tbl.rows[0].cells[j]
            set_cell_shading(c, "D1D1D1")
            p0 = c.paragraphs[0]
            p0.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            rn = p0.add_run(h)
            rn.bold, rn.font.name, rn.font.size = True, "Times New Roman", Pt(10)

        for idx, (_, row_data) in enumerate(ov.iterrows()):
            vals = [
                row_data["Algorithm"],
                f"{row_data['Test_R2']:.4f}",
                f"{row_data['Test_MSE']:.6f}",
                f"{row_data['Test_RMSE']:.4f}",
                f"{row_data['Test_MAE']:.4f}",
                f"{row_data['Test_Acc']:.3f}%",
            ]
            for j, v in enumerate(vals):
                p0 = tbl.rows[idx + 1].cells[j].paragraphs[0]
                p0.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                rn = p0.add_run(v)
                rn.font.name, rn.font.size = "Times New Roman", Pt(10)

    doc.save(out_path)
    print(f"Saved {out_path} ({os.path.getsize(out_path):,} bytes)")


def export_table5_docx(csv_path="table5_10pct_results.csv", template_path="Table 5.docx", out_path="Table 5 - Regenerated.docx"):
    df = pd.read_csv(csv_path)
    ov = (
        df.groupby(["Train", "Test"])[["MAE", "R2", "MSE", "RMSE", "Accuracy"]]
        .mean()
        .reset_index()
        .sort_values("Train")
    )

    if os.path.exists(template_path):
        doc = docx.Document(template_path)
        tbl = doc.tables[0]
        for idx, (_, row_data) in enumerate(ov.iterrows()):
            vals = [
                f"{int(row_data['Train'])}",
                f"{int(row_data['Test'])}",
                f"{row_data['MAE']:.4f}",
                f"{row_data['R2']:.4f}",
                f"{row_data['MSE']:.6f}",
                f"{row_data['RMSE']:.4f}",
                f"{row_data['Accuracy']:.3f}%",
            ]
            for j, v in enumerate(vals):
                replace_cell_text_preserve_format(tbl.rows[idx + 2].cells[j], v)
    else:
        doc = docx.Document()
        for sec in doc.sections:
            sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
            sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1.0)
        p = doc.add_paragraph()
        r = p.add_run("Table 5: Comparison of prediction errors and accuracy for different ratios of training and testing data on the Random forest regressor algorithm")
        r.bold, r.font.name, r.font.size = True, "Times New Roman", Pt(10)

        tbl = doc.add_table(rows=2 + len(ov), cols=7)
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.rows[0].cells[0].merge(tbl.rows[0].cells[1])
        tbl.rows[0].cells[2].merge(tbl.rows[0].cells[6])
        for c_idx, txt in [(0, "RATIO"), (2, "RANDOM FOREST REGRESSOR")]:
            c = tbl.rows[0].cells[c_idx]
            set_cell_shading(c, "D1D1D1")
            p0 = c.paragraphs[0]
            p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rn = p0.add_run(txt)
            rn.bold, rn.font.name, rn.font.size = True, "Times New Roman", Pt(10)
        for j, h in enumerate(["TRAIN", "TEST", "MAE", "R2 SCORE", "MSE", "RMSE", "ACCURACY"]):
            c = tbl.rows[1].cells[j]
            set_cell_shading(c, "D1D1D1")
            p0 = c.paragraphs[0]
            p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rn = p0.add_run(h)
            rn.bold, rn.font.name, rn.font.size = True, "Times New Roman", Pt(10)

        for idx, (_, row_data) in enumerate(ov.iterrows()):
            vals = [
                f"{int(row_data['Train'])}",
                f"{int(row_data['Test'])}",
                f"{row_data['MAE']:.4f}",
                f"{row_data['R2']:.4f}",
                f"{row_data['MSE']:.6f}",
                f"{row_data['RMSE']:.4f}",
                f"{row_data['Accuracy']:.3f}%",
            ]
            for j, v in enumerate(vals):
                p0 = tbl.rows[idx + 2].cells[j].paragraphs[0]
                p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
                rn = p0.add_run(v)
                rn.bold = True if j < 2 else False
                rn.font.name, rn.font.size = "Times New Roman", Pt(10)

    doc.save(out_path)
    print(f"Saved {out_path} ({os.path.getsize(out_path):,} bytes)")


if __name__ == "__main__":
    export_table4_docx()
    export_table5_docx()
