import os
import sys
import threading
import subprocess
from datetime import datetime

import pandas as pd
import customtkinter as ctk


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PREDICTIONS_PATH = os.path.join(DATA_DIR, "predictions.csv")

FULL_PIPELINE = [
    "1_clean_data.py",
    "2_prepare_data.py",
    "3_scale_split.py",
    "4_train_linear_regression.py",
    "5_train_random_forest.py",
    "6_compare_models.py",
    "7_fetch_live_data.py",
    "8_clean_scale_live.py",
    "9_predict.py",
]

FAST_PIPELINE = [
    "7_fetch_live_data.py",
    "8_clean_scale_live.py",
    "9_predict.py",
]


class WeatherApp(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Weather Prediction Dashboard")
        self.geometry("1080x700")
        self.minsize(980, 620)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.is_running = False
        self._build_ui()

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(self, corner_radius=18)
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 10))
        top.grid_columnconfigure(0, weight=1)
        top.grid_columnconfigure(1, weight=1)

        title = ctk.CTkLabel(
            top,
            text="Lahore Weather Forecast",
            font=ctk.CTkFont(size=28, weight="bold"),
        )
        title.grid(row=0, column=0, sticky="w", padx=16, pady=(12, 2))

        self.clock_label = ctk.CTkLabel(
            top,
            text="",
            text_color="#b9c3d3",
            font=ctk.CTkFont(size=14),
        )
        self.clock_label.grid(row=1, column=0, sticky="w", padx=16, pady=(0, 12))
        self._tick_clock()

        controls = ctk.CTkFrame(top, fg_color="transparent")
        controls.grid(row=0, column=1, rowspan=2, sticky="e", padx=12, pady=12)

        self.mode_select = ctk.CTkSegmentedButton(
            controls,
            values=["Full Pipeline", "Fast Predict"],
            width=230,
        )
        self.mode_select.grid(row=0, column=0, padx=8, pady=(0, 10))
        self.mode_select.set("Full Pipeline")

        self.run_button = ctk.CTkButton(
            controls,
            text="Run Forecast",
            width=230,
            height=38,
            command=self.run_pipeline,
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        self.run_button.grid(row=1, column=0, padx=8)

        content = ctk.CTkFrame(self, corner_radius=18)
        content.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 12))
        content.grid_columnconfigure((0, 1), weight=1)
        content.grid_rowconfigure(0, weight=1)

        weather_card = ctk.CTkFrame(content, corner_radius=16, fg_color="#1f2937")
        weather_card.grid(row=0, column=0, sticky="nsew", padx=(12, 8), pady=12)
        weather_card.grid_columnconfigure(0, weight=1)

        self.condition_label = ctk.CTkLabel(
            weather_card,
            text="No forecast yet",
            font=ctk.CTkFont(size=24, weight="bold"),
        )
        self.condition_label.grid(row=0, column=0, sticky="w", padx=20, pady=(20, 8))

        self.temp_label = ctk.CTkLabel(
            weather_card,
            text="--.-°C",
            font=ctk.CTkFont(size=58, weight="bold"),
            text_color="#8ec5ff",
        )
        self.temp_label.grid(row=1, column=0, sticky="w", padx=20, pady=(0, 6))

        self.time_label = ctk.CTkLabel(
            weather_card,
            text="Forecast time: --",
            font=ctk.CTkFont(size=14),
            text_color="#b9c3d3",
        )
        self.time_label.grid(row=2, column=0, sticky="w", padx=20, pady=(0, 18))

        metrics = ctk.CTkFrame(weather_card, fg_color="#27364a", corner_radius=12)
        metrics.grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 20))
        metrics.grid_columnconfigure((0, 1, 2), weight=1)

        self.humidity_label = ctk.CTkLabel(
            metrics, text="Humidity\n-- %", justify="center", font=ctk.CTkFont(size=18)
        )
        self.humidity_label.grid(row=0, column=0, padx=10, pady=12)
        self.rain_label = ctk.CTkLabel(
            metrics, text="Rain\n-- mm", justify="center", font=ctk.CTkFont(size=18)
        )
        self.rain_label.grid(row=0, column=1, padx=10, pady=12)
        self.wind_label = ctk.CTkLabel(
            metrics, text="Wind\n-- km/h", justify="center", font=ctk.CTkFont(size=18)
        )
        self.wind_label.grid(row=0, column=2, padx=10, pady=12)

        timeline_title = ctk.CTkLabel(
            weather_card,
            text="72-Hour Forecast (scroll left/right)",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#b9c3d3",
        )
        timeline_title.grid(row=4, column=0, sticky="w", padx=20, pady=(0, 8))

        self.timeline_strip = ctk.CTkScrollableFrame(
            weather_card,
            orientation="horizontal",
            height=160,
            fg_color="#162131",
            corner_radius=12,
        )
        self.timeline_strip.grid(row=5, column=0, sticky="ew", padx=20, pady=(0, 20))
        self.timeline_strip.grid_rowconfigure(0, weight=1)

        side_panel = ctk.CTkFrame(content, corner_radius=16, fg_color="#111827")
        side_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 12), pady=12)
        side_panel.grid_columnconfigure(0, weight=1)
        side_panel.grid_rowconfigure(2, weight=1)

        status_title = ctk.CTkLabel(
            side_panel,
            text="Pipeline Status",
            font=ctk.CTkFont(size=22, weight="bold"),
        )
        status_title.grid(row=0, column=0, sticky="w", padx=16, pady=(16, 8))

        self.status_label = ctk.CTkLabel(
            side_panel,
            text="Ready",
            font=ctk.CTkFont(size=14),
            text_color="#9dc3ff",
            anchor="w",
            justify="left",
        )
        self.status_label.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 8))

        self.progress = ctk.CTkProgressBar(side_panel)
        self.progress.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 8))
        self.progress.set(0)

        self.log_box = ctk.CTkTextbox(side_panel, font=ctk.CTkFont(size=12))
        self.log_box.grid(row=3, column=0, sticky="nsew", padx=16, pady=(0, 16))
        self.log_box.insert("end", "Logs will appear here.\n")
        self.log_box.configure(state="disabled")

    def _tick_clock(self) -> None:
        now = datetime.now().strftime("%A, %d %b %Y | %I:%M %p")
        self.clock_label.configure(text=now)
        self.after(1000, self._tick_clock)

    def append_log(self, text: str) -> None:
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def set_status(self, text: str) -> None:
        self.status_label.configure(text=text)

    def run_pipeline(self) -> None:
        if self.is_running:
            return
        self.is_running = True
        self.run_button.configure(state="disabled", text="Running...")
        self.progress.set(0)
        self.set_status("Starting...")
        self.append_log("=" * 55)
        self.append_log(f"[{datetime.now().strftime('%H:%M:%S')}] Forecast started")

        mode = self.mode_select.get()
        scripts = FULL_PIPELINE if mode == "Full Pipeline" else FAST_PIPELINE
        thread = threading.Thread(target=self._run_pipeline_worker, args=(scripts,), daemon=True)
        thread.start()

    def _run_pipeline_worker(self, scripts: list[str]) -> None:
        try:
            total = len(scripts)
            for idx, script in enumerate(scripts, start=1):
                self.after(0, self.set_status, f"Running ({idx}/{total}): {script}")
                script_path = os.path.join(SCRIPT_DIR, script)
                result = subprocess.run(
                    [sys.executable, "-X", "utf8", script_path],
                    cwd=PROJECT_ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )

                self.after(0, self.append_log, f"\n[{idx}/{total}] {script}")
                if result.returncode != 0:
                    std_out = (result.stdout or "").strip()
                    std_err = (result.stderr or "").strip()
                    merged = (
                        f"Return code: {result.returncode}\n\n"
                        f"STDOUT:\n{std_out if std_out else '(empty)'}\n\n"
                        f"STDERR:\n{std_err if std_err else '(empty)'}"
                    )
                    err_tail = merged[-1800:]
                    self.after(0, self.append_log, "FAILED")
                    self.after(0, self.append_log, err_tail)
                    raise RuntimeError(f"{script} failed. See logs panel.")

                self.after(0, self.append_log, "OK")
                self.after(0, self.progress.set, idx / total)

            self.after(0, self.set_status, "Reading final prediction...")
            self.after(0, self._show_prediction)
            self.after(0, self.append_log, "\nForecast completed successfully.")
        except Exception as exc:
            self.after(0, self.set_status, f"Error: {exc}")
            self.after(0, self.append_log, f"\nError: {exc}")
        finally:
            self.is_running = False
            self.after(0, self.run_button.configure, {"state": "normal", "text": "Run Forecast"})

    def _show_prediction(self) -> None:
        if not os.path.exists(PREDICTIONS_PATH):
            raise FileNotFoundError("predictions.csv not found after run.")

        df = pd.read_csv(PREDICTIONS_PATH)
        if df.empty:
            raise ValueError("predictions.csv is empty.")

        first = df.iloc[0]
        forecast_time = pd.to_datetime(first["time"]).strftime("%d %b %Y, %I:%M %p")

        condition = str(first.get("condition", "Unknown")).strip()
        temperature = float(first.get("temperature_AVG", 0.0))
        humidity = float(first.get("humidity", 0.0))
        rain = float(first.get("precipitation", 0.0))
        wind = float(first.get("wind_speed", 0.0))

        self.condition_label.configure(text=f"{condition}  |  Next Hour")
        self.temp_label.configure(text=f"{temperature:.1f}°C")
        self.time_label.configure(text=f"Forecast time: {forecast_time}")
        self.humidity_label.configure(text=f"Humidity\n{humidity:.1f} %")
        self.rain_label.configure(text=f"Rain\n{rain:.2f} mm")
        self.wind_label.configure(text=f"Wind\n{wind:.1f} km/h")
        self._populate_timeline(df)
        self.set_status("Done. Showing next-hour prediction.")

    def _clear_timeline(self) -> None:
        for widget in self.timeline_strip.winfo_children():
            widget.destroy()

    def _populate_timeline(self, df: pd.DataFrame) -> None:
        self._clear_timeline()

        for idx, row in df.iterrows():
            card = ctk.CTkFrame(self.timeline_strip, width=138, height=136, corner_radius=12)
            card.grid(row=0, column=idx, padx=(0 if idx == 0 else 8, 0), pady=8, sticky="ns")
            card.grid_propagate(False)

            dt = pd.to_datetime(row["time"])
            day_text = dt.strftime("%a")
            hour_text = dt.strftime("%I:%M %p")
            temp = float(row.get("temperature_AVG", 0.0))
            cond = str(row.get("condition", "❓")).strip()

            ctk.CTkLabel(
                card,
                text=day_text,
                font=ctk.CTkFont(size=14, weight="bold"),
                text_color="#a7c6f5",
            ).pack(pady=(10, 1))
            ctk.CTkLabel(
                card,
                text=hour_text,
                font=ctk.CTkFont(size=13),
                text_color="#d4deed",
            ).pack(pady=(0, 6))
            ctk.CTkLabel(card, text=cond, font=ctk.CTkFont(size=22)).pack(pady=(0, 6))
            ctk.CTkLabel(
                card,
                text=f"{temp:.1f}°C",
                font=ctk.CTkFont(size=24, weight="bold"),
                text_color="#8ec5ff",
            ).pack(pady=(0, 0))


if __name__ == "__main__":
    app = WeatherApp()
    app.mainloop()
