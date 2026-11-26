const MAX_BATCH_FILES = 25;
const fileInput = document.getElementById("fileInput");
const chooseButton = document.getElementById("chooseButton");
const analyzeButton = document.getElementById("analyzeButton");
const uploadCard = document.getElementById("uploadCard");
const selectionSummary = document.getElementById("selectionSummary");
const batchCard = document.getElementById("batchCard");
const batchProgress = document.getElementById("batchProgress");
const batchList = document.getElementById("batchList");
const errorBox = document.getElementById("errorBox");
const results = document.getElementById("results");
const textResults = document.getElementById("textResults");
const textUnavailable = document.getElementById("textUnavailable");
const thresholdSlider = document.getElementById("thresholdSlider");
const thresholdValue = document.getElementById("thresholdValue");
const annotatedText = document.getElementById("annotatedText");
const fragmentsList = document.getElementById("fragmentsList");
const jsonCard = document.getElementById("jsonCard");
const jsonOutput = document.getElementById("jsonOutput");
const toggleJson = document.getElementById("toggleJson");
const copyJsonButton = document.getElementById("copyJson");

let batch = [];
let analyzing = false;
let activeEntry = null;
let displayedResponse = null;

document.getElementById("batchLimit").textContent = MAX_BATCH_FILES;
chooseButton.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
    selectFiles(Array.from(fileInput.files));
    fileInput.value = "";
});
analyzeButton.addEventListener("click", analyzeBatch);
thresholdSlider.addEventListener("input", () => {
    activeEntry.threshold = Number(thresholdSlider.value);
    updateThresholdView();
});
toggleJson.addEventListener("click", () => {
    jsonCard.classList.toggle("hidden");
    toggleJson.textContent = jsonCard.classList.contains("hidden") ? "Показать JSON" : "Скрыть JSON";
});
document.getElementById("downloadJson").addEventListener("click", downloadJson);
copyJsonButton.addEventListener("click", copyJson);

for (const eventName of ["dragenter", "dragover"]) {
    uploadCard.addEventListener(eventName, (event) => {
        event.preventDefault();
        if (!analyzing) uploadCard.classList.add("dragover");
    });
}
for (const eventName of ["dragleave", "drop"]) {
    uploadCard.addEventListener(eventName, (event) => {
        event.preventDefault();
        uploadCard.classList.remove("dragover");
    });
}
uploadCard.addEventListener("drop", (event) => {
    if (event.dataTransfer) selectFiles(Array.from(event.dataTransfer.files));
});

function selectFiles(files) {
    if (analyzing || !files.length) return;
    if (files.length > MAX_BATCH_FILES) {
        showError(`За один раз можно выбрать до ${MAX_BATCH_FILES} файлов .eml. Уменьшите количество файлов и повторите выбор.`);
        return;
    }
    if (files.some((file) => !/\.eml$/i.test(file.name))) {
        showError("Поддерживаются файлы .eml. Выберите письма в этом формате.");
        return;
    }
    hideError();
    resetReport();
    batch = files.map(createBatchEntry);
    batchList.replaceChildren(...batch.map((entry) => entry.row));
    batchProgress.textContent = "";
    batchCard.classList.remove("hidden");
    selectionSummary.textContent = `Выбрано файлов: ${batch.length} из ${MAX_BATCH_FILES}`;
    analyzeButton.disabled = false;
}

function createBatchEntry(file) {
    const row = document.createElement("li");
    row.className = "batch-row";
    const info = document.createElement("div");
    const name = document.createElement("strong");
    name.className = "batch-file";
    name.textContent = file.name;
    const status = document.createElement("span");
    status.className = "batch-status";
    status.textContent = formatBytes(file.size);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "button button-secondary hidden";
    button.textContent = "Открыть отчёт";
    button.setAttribute("aria-label", `Открыть отчёт по письму ${file.name}`);
    button.setAttribute("aria-controls", "results");
    button.setAttribute("aria-pressed", "false");
    info.append(name, status);
    row.append(info, button);

    const entry = {file, row, status, button, response: null, threshold: null};
    button.addEventListener("click", () => {
        openReport(entry);
        document.getElementById("reportHeading").focus();
    });
    return entry;
}

async function analyzeBatch() {
    if (analyzing || !batch.length) return;
    analyzing = true;
    hideError();
    resetReport();
    chooseButton.disabled = true;
    fileInput.disabled = true;
    analyzeButton.disabled = true;

    for (const entry of batch) {
        entry.response = null;
        entry.threshold = null;
        entry.button.classList.add("hidden");
        entry.row.dataset.state = "waiting";
        entry.status.textContent = "В очереди";
    }

    let processed = 0;
    let failed = 0;
    try {
        for (const entry of batch) {
            batchProgress.textContent = `Обработано: ${processed} из ${batch.length}`;
            entry.row.dataset.state = "running";
            entry.status.textContent = "Анализируем…";
            try {
                entry.response = await requestAnalysis(entry.file);
                if (!activeEntry) openReport(entry);
                entry.button.classList.remove("hidden");
                entry.row.dataset.state = "done";
                entry.status.textContent = "Готово";
            } catch (error) {
                if (activeEntry === entry) resetReport();
                entry.response = null;
                entry.row.dataset.state = "error";
                entry.status.textContent = `Ошибка: ${error.message || "Не удалось выполнить анализ."}`;
                failed += 1;
            }
            processed += 1;
        }
        batchProgress.textContent = `Обработано: ${processed} из ${batch.length}${failed ? ` · с ошибкой: ${failed}` : ""}`;
    } finally {
        analyzing = false;
        chooseButton.disabled = false;
        fileInput.disabled = false;
        analyzeButton.disabled = false;
    }
}

async function requestAnalysis(file) {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch("/analyze", {method: "POST", body: formData});
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
        throw new Error(typeof payload?.detail === "string" ? payload.detail : `Сервер вернул код ${response.status}.`);
    }
    if (!payload?.email) throw new Error("Не удалось прочитать отчёт от сервера.");
    return payload;
}

function resetReport() {
    activeEntry?.row.classList.remove("active");
    activeEntry?.button.setAttribute("aria-pressed", "false");
    activeEntry = null;
    displayedResponse = null;
    results.classList.add("hidden");
    jsonCard.classList.add("hidden");
    jsonOutput.textContent = "";
    toggleJson.textContent = "Показать JSON";
    copyJsonButton.textContent = "Копировать";
}

function openReport(entry) {
    if (entry === activeEntry) return;
    resetReport();
    activeEntry = entry;
    const payload = entry.response;
    renderMetadata(payload.email || {}, payload.file || "", payload.text || {});
    renderOtherDetectors(payload);

    const analysis = payload.text;
    if (analysis?.available) {
        textUnavailable.classList.add("hidden");
        textResults.classList.remove("hidden");
        thresholdSlider.value = Number(entry.threshold ?? analysis.threshold ?? 0.85).toFixed(2);
        updateThresholdView();
    } else {
        textResults.classList.add("hidden");
        textUnavailable.classList.remove("hidden");
        textUnavailable.textContent = analysis?.reason || "Текстовая модель пока недоступна.";
        displayedResponse = payload;
        renderJson();
    }

    entry.row.classList.add("active");
    entry.button.setAttribute("aria-pressed", "true");
    results.classList.remove("hidden");
}

function renderMetadata(email, filename, textAnalysis) {
    const rows = [
        ["Файл", filename || "—"],
        ["Тема", email.subject || "Без темы"],
        ["Отправитель", email.from || "Не указан"],
        ["Дата", email.date ? new Date(email.date).toLocaleString() : "Не указана"],
        ["Ссылки", String(email.links ?? 0)],
        ["Изображения", String(email.images ?? 0)],
        ["Источник текста", textAnalysis.source === "html_text" ? "Текст извлечён из HTML" : (textAnalysis.source === "text/plain" ? "Текстовая часть письма" : "Не определён")],
    ];
    document.getElementById("metadataCard").replaceChildren(...rows.map(([label, value]) => {
        const item = document.createElement("div");
        item.className = "meta-item";
        const small = document.createElement("small");
        small.textContent = label;
        const strong = document.createElement("strong");
        strong.textContent = value;
        item.append(small, strong);
        return item;
    }));
}

function renderOtherDetectors(payload) {
    const host = document.getElementById("otherDetectors");
    host.replaceChildren();
    const html = payload.html;
    if (html) {
        host.append(makeDetectorCard(
            "HTML-детектор",
            `${(Number(html.ai_probability) * 100).toFixed(1)}%`,
            `${html.is_ai ? "Модель считает HTML сгенерированным ИИ" : "Модель не отнесла HTML к AI"} · порог ${(Number(html.threshold) * 100).toFixed(0)}%`
        ));
    } else {
        host.append(makeDetectorCard("HTML-детектор", "—", "В письме нет HTML для анализа"));
    }
    const images = payload.images;
    if (images?.available) {
        host.append(makeDetectorCard(
            "AI-детектор изображений",
            `${(Number(images.ai_probability) * 100).toFixed(1)}%`,
            `Проанализировано ${images.images_analyzed} из ${images.images_total} · порог ${(Number(images.threshold) * 100).toFixed(0)}%`
        ));
        for (const item of (images.items || [])) {
            host.append(makeDetectorCard(
                `Изображение: ${item.name}`,
                `${(Number(item.ai_probability) * 100).toFixed(1)}%`,
                `${item.kind} · ${item.is_ai ? "модель отнесла к AI" : "модель отнесла к real"}`
            ));
        }
    } else {
        host.append(makeDetectorCard(
            "AI-детектор изображений",
            "—",
            images?.reason || "В письме нет изображений для анализа"
        ));
    }

    const overall = payload.result;
    if (overall) {
        host.append(makeDetectorCard(
            "Общий результат классификаторов",
            `${(Number(overall.ai_probability) * 100).toFixed(1)}%`,
            `Основан на: ${(overall.based_on || []).join(", ") || "—"}`
        ));
    }
}

function makeDetectorCard(title, value, description) {
    const card = document.createElement("div");
    card.className = "detector-card";
    const small = document.createElement("small");
    small.textContent = title;
    const strong = document.createElement("strong");
    strong.textContent = value;
    const p = document.createElement("p");
    p.textContent = description;
    card.append(small, strong, p);
    return card;
}

function updateThresholdView() {
    const payload = activeEntry.response;
    const threshold = Number(thresholdSlider.value);
    thresholdValue.textContent = threshold.toFixed(2);
    const base = payload.text;
    const fragments = buildFragments(base.tokens, threshold, base.merge_gap_chars, base.min_span_length_chars);
    const textLength = Array.from(base.content).length;
    const aiCharacters = fragments.reduce((sum, item) => sum + item.end - item.start, 0);
    const meanProbability = base.tokens.length
        ? base.tokens.reduce((sum, token) => sum + Number(token.probability), 0) / base.tokens.length
        : 0;

    renderMetrics({
        meanProbability,
        documentAiProbability: base.document_classification?.ai_probability ?? null,
        aiCharacters,
        aiFraction: aiCharacters / Math.max(textLength, 1),
        fragmentCount: fragments.length,
        tokenCount: base.token_count,
        windowCount: base.window_count,
    });
    renderAnnotatedText(base.content, base.tokens, threshold);
    renderFragments(base.content, fragments);

    displayedResponse = {...payload, text: {...base}};
    displayedResponse.text.threshold = threshold;
    displayedResponse.text.mean_token_ai_probability = Number(meanProbability.toFixed(5));
    displayedResponse.text.predicted_ai_characters = aiCharacters;
    displayedResponse.text.predicted_ai_character_fraction = Number((aiCharacters / Math.max(textLength, 1)).toFixed(5));
    displayedResponse.text.has_ai_fragments = fragments.length > 0;
    displayedResponse.text.fragment_count = fragments.length;
    displayedResponse.text.fragments = fragments.map((fragment) => ({
        ...fragment,
        text: codePointSlice(base.content, fragment.start, fragment.end),
    }));
    displayedResponse.text.tokens = base.tokens.map((token) => ({
        ...token,
        label: labelFor(Number(token.probability), threshold),
    }));
    renderJson();
}

function labelFor(probability, threshold) {
    if (probability >= threshold) return "ai";
    if (probability >= Math.max(0, threshold - 0.15)) return "uncertain";
    return "human";
}

function buildFragments(tokens, threshold, mergeGap, minLength) {
    const raw = [];
    let activeStart = null;
    let activeEnd = null;
    for (const token of tokens) {
        const start = Number(token.start);
        const end = Number(token.end);
        const positive = Number(token.probability) >= threshold;
        if (end <= start) continue;
        if (positive) {
            if (activeStart === null) {
                activeStart = start;
                activeEnd = end;
            } else {
                activeEnd = Math.max(activeEnd, end);
            }
        } else if (activeStart !== null) {
            raw.push({start: activeStart, end: activeEnd});
            activeStart = null;
            activeEnd = null;
        }
    }
    if (activeStart !== null) raw.push({start: activeStart, end: activeEnd});

    const merged = [];
    for (const span of raw) {
        const previous = merged[merged.length - 1];
        if (previous && span.start - previous.end <= Number(mergeGap)) {
            previous.end = Math.max(previous.end, span.end);
        } else {
            merged.push({...span});
        }
    }

    return merged
        .filter((span) => span.end - span.start >= Number(minLength))
        .map((span) => {
            const selected = tokens.filter((token) => Number(token.end) > span.start && Number(token.start) < span.end);
            const weights = selected.map((token) => {
                const overlap = Math.max(0, Math.min(Number(token.end), span.end) - Math.max(Number(token.start), span.start));
                return {p: Number(token.probability), weight: overlap};
            });
            const totalWeight = weights.reduce((sum, item) => sum + item.weight, 0);
            const mean = totalWeight
                ? weights.reduce((sum, item) => sum + item.p * item.weight, 0) / totalWeight
                : 0;
            const max = weights.length ? Math.max(...weights.map((item) => item.p)) : 0;
            return {
                start: span.start,
                end: span.end,
                mean_ai_probability: Number(mean.toFixed(5)),
                max_ai_probability: Number(max.toFixed(5)),
            };
        });
}

function renderMetrics(values) {
    const documentProbability = Number.isFinite(Number(values.documentAiProbability))
        ? `${(Number(values.documentAiProbability) * 100).toFixed(1)}%`
        : "—";
    const items = [
        ["P(AI) всего письма", documentProbability, "Вспомогательная document head · Human vs полностью AI"],
        ["Средняя P(AI) по токенам", `${(values.meanProbability * 100).toFixed(1)}%`, "Среднее локальных вероятностей токенов"],
        ["AI-символы", `${(values.aiFraction * 100).toFixed(1)}%`, `${values.aiCharacters.toLocaleString()} символов`],
        ["AI-фрагменты", String(values.fragmentCount), "После объединения и фильтрации"],
        ["Токены / окна", `${values.tokenCount} / ${values.windowCount}`, "С учётом перекрывающихся окон"],
    ];
    document.getElementById("metricsGrid").replaceChildren(...items.map(([label, value, sub]) => {
        const card = document.createElement("div");
        card.className = "metric";
        const a = document.createElement("div");
        a.className = "metric-label";
        a.textContent = label;
        const b = document.createElement("div");
        b.className = "metric-value";
        b.textContent = value;
        const c = document.createElement("div");
        c.className = "metric-sub";
        c.textContent = sub;
        card.append(a, b, c);
        return card;
    }));
}

function renderAnnotatedText(text, tokens, threshold) {
    const characters = Array.from(text);
    const parts = [];
    let cursor = 0;
    for (const token of tokens) {
        const originalStart = Number(token.start);
        const end = Number(token.end);
        if (end <= originalStart || end <= cursor) continue;
        if (originalStart > cursor) parts.push(document.createTextNode(characters.slice(cursor, originalStart).join("")));
        const start = Math.max(cursor, originalStart);
        const span = document.createElement("span");
        const probability = Number(token.probability);
        span.className = labelFor(probability, threshold);
        span.title = `P(AI): ${(probability * 100).toFixed(1)}% · символы ${start}:${end}`;
        span.textContent = characters.slice(start, end).join("");
        parts.push(span);
        cursor = end;
    }
    if (cursor < characters.length) parts.push(document.createTextNode(characters.slice(cursor).join("")));
    annotatedText.replaceChildren(...parts);
}

function codePointSlice(text, start, end) {
    return Array.from(text).slice(start, end).join("");
}

function renderFragments(text, fragments) {
    document.getElementById("fragmentCount").textContent = `${fragments.length} фрагментов`;
    fragmentsList.replaceChildren();
    if (!fragments.length) {
        const empty = document.createElement("div");
        empty.className = "empty-fragments";
        empty.textContent = "При выбранном пороге фрагменты AI не обнаружены.";
        fragmentsList.append(empty);
        return;
    }
    fragments.forEach((fragment, index) => {
        const item = document.createElement("div");
        item.className = "fragment-item";
        const meta = document.createElement("div");
        meta.className = "fragment-meta";
        const left = document.createElement("span");
        left.textContent = `ФРАГМЕНТ ${index + 1} · ${fragment.start}–${fragment.end}`;
        const right = document.createElement("span");
        right.className = "fragment-prob";
        right.textContent = `Средняя P(AI): ${(fragment.mean_ai_probability * 100).toFixed(1)}%`;
        const body = document.createElement("div");
        body.className = "fragment-text";
        body.textContent = codePointSlice(text, fragment.start, fragment.end);
        meta.append(left, right);
        item.append(meta, body);
        fragmentsList.append(item);
    });
}

function renderJson() {
    if (displayedResponse) jsonOutput.textContent = JSON.stringify(displayedResponse, null, 2);
}

function downloadJson() {
    if (!displayedResponse) return;
    const blob = new Blob([JSON.stringify(displayedResponse, null, 2)], {type: "application/json;charset=utf-8"});
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${activeEntry.file.name.replace(/\.eml$/i, "")}-analysis.json`;
    link.click();
    URL.revokeObjectURL(url);
}

async function copyJson() {
    if (!displayedResponse) return;
    const entry = activeEntry;
    try {
        await navigator.clipboard.writeText(JSON.stringify(displayedResponse, null, 2));
        if (activeEntry !== entry) return;
        copyJsonButton.textContent = "Скопировано";
        setTimeout(() => {
            if (activeEntry === entry) copyJsonButton.textContent = "Копировать";
        }, 1300);
    } catch {
        if (activeEntry === entry) copyJsonButton.textContent = "Не удалось";
    }
}

function showError(message) {
    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
}

function hideError() {
    errorBox.classList.add("hidden");
}

function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} Б`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} МБ`;
}
