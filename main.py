import streamlit as st
import cv2
import os
from pathlib import Path
import numpy as np
from PIL import Image
import glob
from datetime import datetime

from utils.detector import PizzaDetector
from utils.stats import StatsManager

SAMPLES_DIR = Path("samples")
SAMPLES_IMAGES_DIR = SAMPLES_DIR / "roboflow_dataset"

st.set_page_config(
    page_title="🍕 Pizza Counter",
    page_icon="🍕",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #FF6B35;
        margin-bottom: 1rem;
    }
    .stats-card {
        background-color: #000000;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        color: #ffffff;
    }
    .stats-card p {
        color: #ffffff;
    }
    .pizza-count {
        font-size: 4rem;
        font-weight: bold;
        color: #ffffff;
    }
    .stProgress .st-bo {
        background-color: #FF6B35;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_detector(confidence: float = 0.25) -> PizzaDetector:
    return PizzaDetector(confidence_threshold=confidence)


@st.cache_resource
def load_stats_manager() -> StatsManager:
    return StatsManager()


def get_sample_images() -> list:
    samples = []

    for split in ["test", "valid", "train"]:
        images_dir = SAMPLES_IMAGES_DIR / split / "images"
        if images_dir.exists():
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                samples.extend(glob.glob(str(images_dir / ext)))

    return sorted(samples)


def process_images_batch(detector, image_paths: list, stats_manager):
    total_images = len(image_paths)

    st.markdown(f"### 📊 Обработка {total_images} изображений")

    progress_bar = st.progress(0, text="Инициализация...")

    col1, col2 = st.columns([2, 1])

    with col1:
        image_placeholder = st.empty()

    with col2:
        pizza_count_placeholder = st.empty()
        current_file_placeholder = st.empty()
        detections_placeholder = st.empty()

    max_pizzas = 0
    total_detections = 0
    all_confidences = []
    results_data = []

    for image_path, annotated_frame, detections, idx, total in detector.process_images(image_paths):
        progress = idx / total
        progress_bar.progress(progress, text=f"Обработка: {idx}/{total} изображений")

        num_pizzas = len(detections)
        max_pizzas = max(max_pizzas, num_pizzas)
        total_detections += num_pizzas
        all_confidences.extend([d["confidence"] for d in detections])

        results_data.append({
            "filename": Path(image_path).name,
            "pizzas": num_pizzas,
            "avg_confidence": np.mean([d["confidence"] for d in detections]) if detections else 0
        })

        frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        image_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

        pizza_count_placeholder.markdown(
            f'<div class="stats-card"><p>🍕 Пицц на изображении</p>'
            f'<p class="pizza-count">{num_pizzas}</p></div>',
            unsafe_allow_html=True
        )

        current_file_placeholder.info(f"📁 {Path(image_path).name}")

        if detections:
            avg_conf = np.mean([d["confidence"] for d in detections])
            detections_placeholder.metric("Средняя уверенность", f"{avg_conf:.1%}")

    progress_bar.progress(1.0, text="✅ Обработка завершена!")

    avg_confidence = np.mean(all_confidences) if all_confidences else 0

    stats_manager.add_record(
        source_name=f"Пачка из {total_images} изображений",
        total_images=total_images,
        processed_images=total_images,
        max_pizzas=max_pizzas,
        total_detections=total_detections,
        avg_confidence=avg_confidence,
        model_name=detector.model_name,
        images_details=results_data
    )

    st.success("🎉 Обработка завершена! Результаты сохранены в историю.")

    st.markdown("### 📊 Итоговые результаты")

    res_col1, res_col2, res_col3, res_col4 = st.columns(4)
    with res_col1:
        st.metric("🖼️ Обработано изображений", total_images)
    with res_col2:
        st.metric("🍕 Макс. пицц на фото", max_pizzas)
    with res_col3:
        st.metric("📊 Всего детекций", total_detections)
    with res_col4:
        st.metric("🎯 Средняя уверенность", f"{avg_confidence:.1%}")

    if results_data:
        st.markdown("### 📋 Детальные результаты")
        import pandas as pd
        df = pd.DataFrame(results_data)
        df.columns = ["Файл", "Пицц", "Ср. уверенность"]
        df["Ср. уверенность"] = df["Ср. уверенность"].apply(lambda x: f"{x:.1%}")
        st.dataframe(df, use_container_width=True, hide_index=True)


def process_single_image(detector, image, image_name: str, stats_manager):
    image_np = np.array(image)
    if len(image_np.shape) == 2:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
    elif image_np.shape[2] == 4:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
    else:
        image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    annotated_frame, detections = detector.detect_frame(image_np)

    col1, col2 = st.columns([2, 1])

    with col1:
        frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        st.image(frame_rgb, channels="RGB", use_container_width=True)

    with col2:
        num_pizzas = len(detections)
        st.markdown(
            f'<div class="stats-card"><p>🍕 Обнаружено пицц</p>'
            f'<p class="pizza-count">{num_pizzas}</p></div>',
            unsafe_allow_html=True
        )

        if detections:
            avg_conf = np.mean([d["confidence"] for d in detections])
            st.metric("Средняя уверенность", f"{avg_conf:.1%}")

            st.markdown("**Детекции:**")
            for i, det in enumerate(detections, 1):
                st.write(f"  {i}. {det['class']}: {det['confidence']:.1%}")

    avg_confidence = np.mean([d["confidence"] for d in detections]) if detections else 0
    stats_manager.add_record(
        source_name=image_name,
        total_images=1,
        processed_images=1,
        max_pizzas=num_pizzas,
        total_detections=num_pizzas,
        avg_confidence=avg_confidence,
        model_name=detector.model_name
    )

    st.success("✅ Результат сохранён в историю!")


def main():
    st.markdown('<h1 class="main-header">🍕 Система подсчёта пицц</h1>', unsafe_allow_html=True)
    st.markdown("---")

    with st.sidebar:
        st.header("⚙️ Настройки")

        model_info_placeholder = st.empty()

        confidence = st.slider(
            "Порог уверенности",
            min_value=0.1,
            max_value=1.0,
            value=0.25,
            step=0.05,
            help="Минимальная уверенность для детекции"
        )

        st.markdown("---")
        st.header("📊 Общая статистика")

        stats_manager = load_stats_manager()
        summary = stats_manager.get_statistics_summary()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Обработок", summary["total_batches_processed"])
            st.metric("Макс. пицц", summary["max_pizzas_ever"])
        with col2:
            st.metric("Всего детекций", summary["total_pizzas_detected"])
            st.metric("Ср. уверенность", f"{summary.get('avg_confidence', 0):.1%}")

    detector = load_detector(confidence=confidence)

    model_info = detector.get_model_info()
    model_info_placeholder.info(f"🤖 Модель: {model_info['model_name']}\n\nКлассы: {', '.join(model_info['classes'])}")

    tab1, tab2 = st.tabs(["🖼️ Обработка изображений", "📈 История обработок"])

    with tab1:
        st.header("🖼️ Загрузка и обработка изображений")

        image_source = st.radio(
            "Выберите источник изображений:",
            ["📁 Загрузить файл(ы)", "🎬 Тестовые данные (датасет)"],
            horizontal=True
        )

        if image_source == "📁 Загрузить файл(ы)":
            uploaded_files = st.file_uploader(
                "Выберите изображение(я)",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                help="Поддерживаемые форматы: JPG, JPEG, PNG, WEBP"
            )

            if uploaded_files:
                st.info(f"📁 Загружено файлов: {len(uploaded_files)}")

                if st.button("▶️ Запустить обработку", type="primary", use_container_width=True):
                    if len(uploaded_files) == 1:
                        image = Image.open(uploaded_files[0])
                        process_single_image(detector, image, uploaded_files[0].name, stats_manager)
                    else:
                        import tempfile
                        temp_paths = []
                        for uploaded_file in uploaded_files:
                            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
                                image = Image.open(uploaded_file)
                                image.save(tmp.name)
                                temp_paths.append(tmp.name)

                        process_images_batch(detector, temp_paths, stats_manager)

                        for path in temp_paths:
                            try:
                                os.unlink(path)
                            except:
                                pass

        else:
            sample_images = get_sample_images()

            if sample_images:
                st.success(f"✅ Найдено {len(sample_images)} тестовых изображений")

                num_images = st.slider(
                    "Количество изображений для обработки:",
                    min_value=1,
                    max_value=min(50, len(sample_images)),
                    value=min(10, len(sample_images)),
                    help="Выберите количество изображений из датасета"
                )

                selected_images = sample_images[:num_images]

                st.markdown("**Превью выбранных изображений:**")
                preview_cols = st.columns(min(5, num_images))
                for i, img_path in enumerate(selected_images[:5]):
                    with preview_cols[i]:
                        img = Image.open(img_path)
                        st.image(img, width=100)

                if num_images > 5:
                    st.caption(f"... и ещё {num_images - 5} изображений")

                if st.button("▶️ Запустить обработку", type="primary", use_container_width=True):
                    process_images_batch(detector, selected_images, stats_manager)

            else:
                st.warning("⚠️ Тестовые изображения не найдены!")
                st.info("""
                **Для загрузки тестовых данных выполните:**
                ```bash
                uv run python download_samples.py
                ```
                Это скачает датасет пицц из Roboflow.
                """)

    with tab2:
        st.header("📈 История обработок")

        history_df = stats_manager.to_dataframe()

        if not history_df.empty:
            st.dataframe(history_df, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.subheader("📥 Экспорт отчёта")

            export_col1, export_col2, export_col3 = st.columns([1, 1, 2])

            with export_col1:
                if st.button("📊 Скачать Excel", type="primary", use_container_width=True):
                    try:
                        excel_path = stats_manager.export_to_excel()
                        with open(excel_path, "rb") as f:
                            st.download_button(
                                label="💾 Сохранить Excel",
                                data=f.read(),
                                file_name="pizza_report.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                use_container_width=True
                            )
                        st.success("✅ Excel отчёт готов!")
                    except Exception as e:
                        st.error(f"Ошибка: {e}")

            with export_col2:
                if st.button("📄 Скачать PDF", type="primary", use_container_width=True):
                    try:
                        pdf_path = stats_manager.export_to_pdf()
                        with open(pdf_path, "rb") as f:
                            st.download_button(
                                label="💾 Сохранить PDF",
                                data=f.read(),
                                file_name="pizza_report.pdf",
                                mime="application/pdf",
                                use_container_width=True
                            )
                        st.success("✅ PDF отчёт готов!")
                    except Exception as e:
                        st.error(f"Ошибка: {e}")

            st.markdown("---")

            if st.button("🗑️ Очистить историю", type="secondary"):
                stats_manager.clear_history()
                st.success("История очищена!")
                st.rerun()
        else:
            st.info("📭 История пуста. Обработайте изображения, чтобы увидеть записи здесь.")


if __name__ == "__main__":
    main()
