import hashlib
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import date

import pandas as pd
import streamlit as st

from planner import extract
from planner.config import settings
from planner.coverage import check_coverage
from planner.dates import resolve_tasks
from planner.guide import generate_guide
from planner.llm import LLMError, LLMOutputError, LLMTooLongError
from planner.memory import MemoryStore, MemoryUnavailable
from planner.ollama_server import OllamaUnavailable, ensure_ollama
from planner.ranking import rank_tasks
from planner.saved_list import ListUnavailable, SavedList
from planner.schemas import MemoryRecord
from planner.ui_rows import (
    append_tasks,
    assign_ids,
    missing_dates,
    missing_refs,
    remove_task,
    rows_to_tasks,
    tasks_to_rows,
)

MODEL_SPINNER = "Model çalışıyor… ilk çağrıda yükleme 1-2 dakika sürebilir"
RATINGS = {"👍 Evet": True, "👎 Hayır": False}
COLUMNS = {
    "id": st.column_config.NumberColumn("id", disabled=True),
    "title": st.column_config.TextColumn("Görev"),
    "deadline_text": st.column_config.TextColumn("Son tarih"),
    "importance": st.column_config.SelectboxColumn("Önem", options=[1, 2, 3]),
    "effort": st.column_config.SelectboxColumn("Efor", options=["S", "M", "L"]),
    "depends_on": st.column_config.TextColumn("Bağımlılık (örn. 1, 3)"),
    "source_text": st.column_config.TextColumn("Kaynak", disabled=True),
}


@st.cache_resource
def start_ollama() -> bool:
    return ensure_ollama(settings.llm.base_url, settings.ollama.ready_timeout_s)


@st.cache_resource
def open_memory() -> MemoryStore:
    return MemoryStore(settings.memory.path)


def record_count() -> int | None:
    try:
        return len(open_memory().records)
    except MemoryUnavailable:
        return None


def guide_with_memory(task, today):
    try:
        known, past = record_count(), open_memory().similar(task.title)
    except MemoryUnavailable as exc:
        st.warning(f"Rehber geçmiş işlere bakılmadan yazıldı. {exc}")
        known, past = None, []
    return generate_guide(task, today, past), known


def show_error(exc: BaseException) -> None:
    if isinstance(exc, OllamaUnavailable):
        st.error(str(exc))
    elif isinstance(exc, LLMError):
        st.error(f"Model hatası: {exc}")
    else:
        st.exception(exc)
    if isinstance(exc, LLMOutputError) and not isinstance(exc, LLMTooLongError):
        with st.expander("Modelin ham çıktısı"):
            st.code(exc.raw)


def with_ollama(fn, *args):
    ensure_ollama(settings.llm.base_url, settings.ollama.ready_timeout_s)
    return fn(*args)


def call_model(fn, *args):
    try:
        with st.spinner(MODEL_SPINNER):
            return with_ollama(fn, *args)
    except (OllamaUnavailable, LLMError) as exc:
        show_error(exc)
    return None


def show_coverage(no_task: list[str], one_of_two: list[str]) -> None:
    for message, sentences in (
        ("Bu cümlelerden iş çıkmadı. Eksik varsa tabloya ekle:", no_task),
        ("Bu cümlelerde iki iş olabilir, bir iş çıktı:", one_of_two),
    ):
        if sentences:
            st.info("\n".join([message, "", *(f"- {s}" for s in sentences)]))


def show_result(dump: str, error: BaseException | None, tasks: list) -> None:
    if error:
        show_error(error)
    else:
        show_coverage(*check_coverage(dump, tasks))
    title = "Listeye eklenemeyen metin" if error else f"Son metinden {len(tasks)} iş eklendi"
    with st.expander(title, expanded=error is not None):
        st.code(dump, language=None, wrap_lines=True)


def queue_dump() -> None:
    dump, jobs, results = (st.session_state[k] for k in ("dump", "jobs", "results"))
    if dump.strip() and dump not in [text for text, _ in jobs]:
        if not jobs:
            results.clear()
        jobs.append((dump, ThreadPoolExecutor(1).submit(with_ollama, extract.extract_tasks, dump)))
    st.session_state["dump"] = ""


def finish_job(rows: list[dict], jobs: list[tuple[str, Future]], results: list[tuple]) -> None:
    dump, job = jobs[0]
    with st.spinner(MODEL_SPINNER):
        wait([job])
    error = job.exception()
    tasks = [] if error else job.result().tasks
    if not error:
        st.session_state["rows"] = append_tasks(rows, tasks)
    jobs.pop(0)
    results.append((dump, error, tasks))
    if not error:
        st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
    st.rerun()


def task_key(task) -> str:
    payload = task.model_dump_json(
        include={"id", "title", "deadline_text", "importance", "effort", "source_text", "deadline"}
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def show_guide(guide) -> None:
    st.success(f"İlk adım: {guide.first_step}")
    for n, step in enumerate(guide.steps, 1):
        st.markdown(f"{n}. {step}")
    if guide.missing_info:
        st.info("Eksik bilgi: " + "; ".join(guide.missing_info))
    st.caption("Bu rehberi model yazdı, yanlış olabilir. Uygulamadan önce kontrol et.")


def save_finished(task, key: str) -> bool:
    with st.popover("Tamamlandı", key=f"finish_{key}"), st.form(f"done_{key}", border=False):
        how_started = st.text_area("Nasıl başladın?", max_chars=500, key=f"how_{key}").strip()
        rating = st.radio("Bu başlangıç işe yaradı mı?", list(RATINGS), index=None, horizontal=True, key=f"rating_{key}")
        if not st.form_submit_button("Kaydet"):
            return False
        if not how_started or rating is None:
            st.warning("Nasıl başladığını yaz, sonra 👍 ya da 👎 seç.")
            return False
        try:
            store = open_memory()
            store.add(
                MemoryRecord(id=store.next_id, title=task.title, how_started=how_started, helpful=RATINGS[rating])
            )
        except (MemoryUnavailable, OSError) as exc:
            st.error(f"Kaydedilemedi, tekrar dene: {exc}")
            return False
    return True


def load_list(today: date) -> None:
    saved = st.session_state.setdefault("saved_list", SavedList(settings.memory.path / "list.json"))
    if st.session_state.get("loaded_on") == today:
        return
    try:
        tasks = saved.load()
    except ListUnavailable as exc:
        if "rows" not in st.session_state:
            st.error(f"Kayıtlı liste açılamadı. {exc}")
        return
    if tasks:
        st.session_state["rows"] = tasks_to_rows(tasks)
        st.session_state["editor_version"] = st.session_state.get("editor_version", 0) + 1
    elif "loaded_on" in st.session_state:
        st.session_state.pop("rows", None)
    st.session_state["loaded_on"] = today


def save_list(tasks: list, today: date) -> bool:
    try:
        st.session_state["saved_list"].save(tasks, today)
    except ListUnavailable as exc:
        st.error(f"Bu sayfadaki değişiklikler kaydedilmiyor. {exc}")
        return False
    return True


def show_list(today: date) -> list[dict]:
    if "saved" in st.session_state:
        st.toast(f"Kaydedildi: {st.session_state.pop('saved')}")
    st.subheader("Görevler")
    edited = st.data_editor(
        st.session_state["rows"] or pd.DataFrame(columns=list(COLUMNS)),
        key=f"editor_{st.session_state.get('editor_version', 0)}",
        num_rows="dynamic",
        width="stretch",
        column_config=COLUMNS,
    )
    rows = edited.to_dict("records") if hasattr(edited, "to_dict") else list(edited)

    rows, unnumbered = assign_ids(rows)
    if unnumbered and st.button("Yeni işlere numara ver", help="Başka bir işi yeni işe bağlamak için numarası gerekir."):
        st.session_state["rows"] = rows
        st.session_state["editor_version"] += 1
        st.rerun()

    if rows:
        with st.popover("Listeyi temizle"):
            if st.button("Bütün işleri sil") and save_list([], today):
                del st.session_state["rows"]
                st.session_state["results"].clear()
                st.rerun()

    try:
        tasks = rows_to_tasks(rows)
    except ValueError as exc:
        st.error(f"Tablo geçersiz: {exc}")
        return rows
    save_list(tasks, today)

    missing = missing_refs(tasks)
    if missing:
        edges = ", ".join(f"{title} → {d}" for title, d in missing)
        st.warning(f"Tabloda olmayan işe bağımlılık yok sayıldı: {edges}")

    undated = missing_dates(tasks, today)
    if undated:
        lines = (f"- {title}: “{sentence}”" for title, sentence in undated)
        st.warning("\n".join(["Bu cümlelerde tarih var ama işin tarihi boş. Gerekirse tabloya yaz:", "", *lines]))

    ranking = rank_tasks(resolve_tasks(tasks, today), today, settings.scoring)
    if ranking.dropped_edges:
        edges = ", ".join(f"{a} → {b}" for a, b in ranking.dropped_edges)
        st.warning(f"Döngüsel bağımlılık bulundu, şu bağlar yok sayıldı: {edges}")

    st.subheader("Sıralı liste")
    guides = st.session_state.setdefault("guides", {})
    for t in ranking.tasks:
        mark = " ⚠" if t.deadline_status == "unresolved" else ""
        with st.container(border=True):
            st.markdown(f"**{t.label}** · {t.title}")
            shown = t.deadline.strftime("%d.%m.%Y") if t.deadline else (t.deadline_text or "yok")
            st.caption(f"Son tarih: {shown}{mark} · {t.reason}")
            key = task_key(t)
            if st.button("Rehber", key=f"guide_{key}"):
                if key not in guides or guides[key][1] != record_count():
                    made = call_model(guide_with_memory, t, today)
                    if made is not None:
                        guides[key] = made
            if key in guides:
                show_guide(guides[key][0])
            if save_finished(t, key):
                st.session_state["rows"] = remove_task(rows, t.id)
                st.session_state["editor_version"] += 1
                st.session_state["saved"] = t.title
                st.rerun()
    return rows


def main() -> None:
    st.set_page_config(page_title="Beyin Boşaltma Planlayıcı")
    st.title("Beyin Boşaltma Planlayıcı")
    today = date.today()

    try:
        with st.spinner("Ollama hazırlanıyor…"):
            start_ollama()
    except OllamaUnavailable as exc:
        st.error(str(exc))
        st.stop()

    jobs = st.session_state.setdefault("jobs", [])
    results = st.session_state.setdefault("results", [])
    with st.form("dump_form", border=False):
        st.text_area("Aklındaki her şeyi yaz", height=200, key="dump")
        if st.form_submit_button("Ayrıştır", on_click=queue_dump) and not jobs:
            st.warning("Önce aklındakileri yaz.")

    status = st.container()
    for result in results:
        show_result(*result)
    load_list(today)
    rows = show_list(today) if "rows" in st.session_state else []
    if jobs:
        with status:
            finish_job(rows, jobs, results)


main()
