import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd


class StatsManager:
    def __init__(self, stats_file: str = "data/history.json"):
        self.stats_file = Path(stats_file)
        self.stats_file.parent.mkdir(parents=True, exist_ok=True)

        if not self.stats_file.exists():
            self._save_data({"history": []})

    def _load_data(self) -> Dict[str, Any]:
        try:
            with open(self.stats_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {"history": []}

    def _save_data(self, data: Dict[str, Any]) -> None:
        with open(self.stats_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    def add_record(self,
                   source_name: str,
                   total_images: int,
                   processed_images: int,
                   max_pizzas: int,
                   total_detections: int,
                   avg_confidence: float,
                   model_name: str = "yolov8n.pt",
                   images_details: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        data = self._load_data()

        record = {
            "id": len(data["history"]) + 1,
            "timestamp": datetime.now().isoformat(),
            "source_name": source_name,
            "total_images": total_images,
            "processed_images": processed_images,
            "max_pizzas_in_image": max_pizzas,
            "total_detections": total_detections,
            "avg_confidence": round(avg_confidence, 4),
            "model_name": model_name,
            "images": images_details or []
        }

        data["history"].append(record)
        self._save_data(data)

        return record

    def get_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        data = self._load_data()
        history = data.get("history", [])

        history = sorted(history, key=lambda x: x.get("timestamp", ""), reverse=True)

        if limit:
            history = history[:limit]

        return history

    def get_statistics_summary(self) -> Dict[str, Any]:
        history = self.get_history()

        if not history:
            return {
                "total_batches_processed": 0,
                "total_images_processed": 0,
                "total_pizzas_detected": 0,
                "avg_pizzas_per_batch": 0,
                "max_pizzas_ever": 0,
                "avg_confidence": 0
            }

        return {
            "total_batches_processed": len(history),
            "total_images_processed": sum(r.get("processed_images", 0) for r in history),
            "total_pizzas_detected": sum(r.get("total_detections", 0) for r in history),
            "avg_pizzas_per_batch": round(
                sum(r.get("max_pizzas_in_image", 0) for r in history) / len(history), 2
            ),
            "max_pizzas_ever": max(r.get("max_pizzas_in_image", 0) for r in history),
            "avg_confidence": round(
                sum(r.get("avg_confidence", 0) for r in history) / len(history), 4
            ) if history else 0
        }

    def to_dataframe(self, limit: Optional[int] = None) -> pd.DataFrame:
        history = self.get_history(limit)

        if not history:
            return pd.DataFrame(columns=[
                "ID", "Дата/Время", "Источник", "Изображений",
                "Макс. пицц", "Всего детекций", "Ср. уверенность"
            ])

        df = pd.DataFrame(history)

        column_mapping = {
            "id": "ID",
            "timestamp": "Дата/Время",
            "source_name": "Источник",
            "processed_images": "Изображений",
            "max_pizzas_in_image": "Макс. пицц",
            "total_detections": "Всего детекций",
            "avg_confidence": "Ср. уверенность"
        }

        display_columns = list(column_mapping.keys())
        df = df[[col for col in display_columns if col in df.columns]]
        df = df.rename(columns=column_mapping)

        if "Дата/Время" in df.columns:
            df["Дата/Время"] = pd.to_datetime(df["Дата/Время"]).dt.strftime("%Y-%m-%d %H:%M:%S")

        if "Ср. уверенность" in df.columns:
            df["Ср. уверенность"] = df["Ср. уверенность"].apply(lambda x: f"{x:.1%}")

        return df

    def clear_history(self) -> None:
        self._save_data({"history": []})

    def export_to_excel(self, output_path: str = "data/report.xlsx") -> str:
        from openpyxl import Workbook
        from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
        from openpyxl.utils.dataframe import dataframe_to_rows

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        wb = Workbook()

        ws_summary = wb.active
        ws_summary.title = "Сводка"

        summary = self.get_statistics_summary()

        header_font = Font(bold=True, size=14, color="FFFFFF")
        header_fill = PatternFill(start_color="FF6B35", end_color="FF6B35", fill_type="solid")

        ws_summary["A1"] = "Отчёт Pizza Detection System"
        ws_summary["A1"].font = Font(bold=True, size=16)
        ws_summary.merge_cells("A1:B1")

        ws_summary["A2"] = f"Дата генерации: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        ws_summary.merge_cells("A2:B2")

        summary_data = [
            ("", ""),
            ("Показатель", "Значение"),
            ("Всего обработок", summary["total_batches_processed"]),
            ("Обработано изображений", summary["total_images_processed"]),
            ("Всего обнаружено пицц", summary["total_pizzas_detected"]),
            ("Максимум пицц за раз", summary["max_pizzas_ever"]),
            ("Средняя уверенность", f"{summary['avg_confidence']:.1%}"),
        ]

        for row_idx, (label, value) in enumerate(summary_data, start=3):
            ws_summary[f"A{row_idx}"] = label
            ws_summary[f"B{row_idx}"] = value
            if row_idx == 4:
                ws_summary[f"A{row_idx}"].font = header_font
                ws_summary[f"A{row_idx}"].fill = header_fill
                ws_summary[f"B{row_idx}"].font = header_font
                ws_summary[f"B{row_idx}"].fill = header_fill

        ws_summary.column_dimensions["A"].width = 30
        ws_summary.column_dimensions["B"].width = 20

        ws_history = wb.create_sheet("История")

        df = self.to_dataframe()
        if not df.empty:
            for col_idx, column in enumerate(df.columns, start=1):
                cell = ws_history.cell(row=1, column=col_idx, value=column)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal="center")

            for row_idx, row in enumerate(df.values, start=2):
                for col_idx, value in enumerate(row, start=1):
                    ws_history.cell(row=row_idx, column=col_idx, value=value)

            for col_idx, column in enumerate(df.columns, start=1):
                max_length = max(len(str(column)), df.iloc[:, col_idx-1].astype(str).str.len().max())
                ws_history.column_dimensions[chr(64 + col_idx)].width = min(max_length + 2, 40)

        ws_images = wb.create_sheet("Детали по изображениям")

        all_images = []
        history = self.get_history()
        for record in history:
            batch_id = record.get("id", "")
            batch_time = record.get("timestamp", "")[:16].replace("T", " ")
            for img in record.get("images", []):
                all_images.append({
                    "Пачка": batch_id,
                    "Дата/Время": batch_time,
                    "Файл": img.get("filename", ""),
                    "Пицц": img.get("pizzas", 0),
                    "Уверенность": f"{img.get('avg_confidence', 0):.1%}"
                })

        if all_images:
            img_df = pd.DataFrame(all_images)

            for col_idx, column in enumerate(img_df.columns, start=1):
                cell = ws_images.cell(row=1, column=col_idx, value=column)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal="center")

            for row_idx, row in enumerate(img_df.values, start=2):
                for col_idx, value in enumerate(row, start=1):
                    ws_images.cell(row=row_idx, column=col_idx, value=value)

            ws_images.column_dimensions["A"].width = 10
            ws_images.column_dimensions["B"].width = 18
            ws_images.column_dimensions["C"].width = 50
            ws_images.column_dimensions["D"].width = 10
            ws_images.column_dimensions["E"].width = 15

        wb.save(output_path)
        return str(output_path)

    def export_to_pdf(self, output_path: str = "data/report.pdf") -> str:
        from fpdf import FPDF
        import urllib.request
        import os

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fonts_dir = Path("data/fonts")
        fonts_dir.mkdir(parents=True, exist_ok=True)
        font_path = fonts_dir / "DejaVuSans.ttf"
        font_bold_path = fonts_dir / "DejaVuSans-Bold.ttf"

        if not font_path.exists():
            try:
                urllib.request.urlretrieve(
                    "https://github.com/dejavu-fonts/dejavu-fonts/raw/master/ttf/DejaVuSans.ttf",
                    font_path
                )
            except:
                pass

        if not font_bold_path.exists():
            try:
                urllib.request.urlretrieve(
                    "https://github.com/dejavu-fonts/dejavu-fonts/raw/master/ttf/DejaVuSans-Bold.ttf",
                    font_bold_path
                )
            except:
                pass

        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        if font_path.exists():
            pdf.add_font("DejaVu", "", str(font_path))
            if font_bold_path.exists():
                pdf.add_font("DejaVu", "B", str(font_bold_path))
            font_name = "DejaVu"
        else:
            font_name = "Helvetica"

        pdf.set_font(font_name, 'B', 16)
        pdf.cell(0, 10, 'Pizza Detection System - Otchet', align='C', new_x='LMARGIN', new_y='NEXT')
        pdf.ln(5)

        summary = self.get_statistics_summary()

        pdf.set_font(font_name, 'B', 14)
        pdf.cell(0, 10, 'Svodka', new_x='LMARGIN', new_y='NEXT')
        pdf.ln(2)

        pdf.set_font(font_name, '', 11)
        pdf.cell(0, 8, f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", new_x='LMARGIN', new_y='NEXT')
        pdf.cell(0, 8, f"Vsego obrabotok: {summary['total_batches_processed']}", new_x='LMARGIN', new_y='NEXT')
        pdf.cell(0, 8, f"Obrabotano izobrazhenij: {summary['total_images_processed']}", new_x='LMARGIN', new_y='NEXT')
        pdf.cell(0, 8, f"Vsego picc: {summary['total_pizzas_detected']}", new_x='LMARGIN', new_y='NEXT')
        pdf.cell(0, 8, f"Max picc na foto: {summary['max_pizzas_ever']}", new_x='LMARGIN', new_y='NEXT')
        pdf.cell(0, 8, f"Sr. uverennost: {summary['avg_confidence']:.1%}", new_x='LMARGIN', new_y='NEXT')
        pdf.ln(10)

        history = self.get_history(limit=50)

        if history:
            pdf.set_font(font_name, 'B', 14)
            pdf.cell(0, 10, 'Istoriya (poslednie 50)', new_x='LMARGIN', new_y='NEXT')
            pdf.ln(2)

            pdf.set_font(font_name, 'B', 9)
            pdf.set_fill_color(255, 107, 53)
            pdf.set_text_color(255, 255, 255)

            col_widths = [15, 35, 50, 25, 25, 25]
            headers = ['ID', 'Data/Vremya', 'Istochnik', 'Foto', 'Picc', 'Uverennost']

            for i, header in enumerate(headers):
                pdf.cell(col_widths[i], 8, header, border=1, align='C', fill=True)
            pdf.ln()

            pdf.set_font(font_name, '', 8)
            pdf.set_text_color(0, 0, 0)

            for record in history:
                timestamp = record.get('timestamp', '')[:16].replace('T', ' ')
                source = record.get('source_name', '')[:25]
                source = source.replace('Пачка из', 'Pachka').replace('изображений', 'img')

                pdf.cell(col_widths[0], 7, str(record.get('id', '')), border=1, align='C')
                pdf.cell(col_widths[1], 7, timestamp, border=1, align='C')
                pdf.cell(col_widths[2], 7, source, border=1)
                pdf.cell(col_widths[3], 7, str(record.get('processed_images', '')), border=1, align='C')
                pdf.cell(col_widths[4], 7, str(record.get('total_detections', '')), border=1, align='C')
                pdf.cell(col_widths[5], 7, f"{record.get('avg_confidence', 0):.1%}", border=1, align='C')
                pdf.ln()

        pdf.output(output_path)
        return str(output_path)
